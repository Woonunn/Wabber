"""Capture the retained 213 tasks using subscribed GPT-6.1 Sol with high reasoning."""

import argparse
import asyncio
import json
import os
import shutil
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3 import bailian_probe, capture_codex_deepseek as capture, codex_api_timing, codex_capture
from experiments.e3 import export_codex_deepseek as exporter
from experiments.e3.capture_model import write
from experiments.e3.codex_subscription_timing import SubscriptionTimingCollector, native_decisions, response_calls
from experiments.e3.manifest import digest
from experiments.e3.plot_codex_bailian import events

ROOT = Path(__file__).resolve().parents[2]
MODEL, EFFORT = "gpt-6.1-sol", "high"
OUTPUT = ROOT / "traces/codex" / MODEL / "three-workloads-213/2026-11-08-high"
AUTH_HOME = Path.home() / ".codex"
REFERENCE = ROOT / "traces/codex/deepseek-v4.1-flash/three-workloads-213/2026-11-08"


@contextmanager
def sol_capture(decisions=native_decisions, graph_builder=exporter.error_aware_atg):
    """Use the Sol settings for one capture operation in its worker process."""
    previous = capture.MODEL, capture.OUTPUT, capture.native_decisions, capture.build_atg
    previous_raw = capture.codex_gpt_oss.OUTPUT
    try:
        capture.MODEL, capture.OUTPUT = MODEL, OUTPUT
        capture.native_decisions, capture.build_atg = decisions, graph_builder
        yield capture
    finally:
        capture.MODEL, capture.OUTPUT, capture.native_decisions, capture.build_atg = previous
        capture.codex_gpt_oss.OUTPUT = previous_raw


def prepare() -> None:
    """Freeze the same inputs; subscription authentication stays outside trace artifacts."""
    assert not (OUTPUT / "raw").exists(), "Preserve existing capture"
    auth = json.loads((AUTH_HOME / "auth.json").read_text())
    assert auth.get("auth_mode") == "chatgpt" and auth.get("tokens") and not auth.get("OPENAI_API_KEY")
    assert digest(REFERENCE / "raw/plan.json") == json.loads((REFERENCE / "raw/seal.json").read_text())["plan_sha256"]
    parent = json.loads((REFERENCE / "raw/plan.json").read_text())
    for name, checksum in parent["files"].items():
        assert digest(Path(name)) == checksum, name
    plan = {key: parent[key] for key in ("tasks", "files", "retail_user_model", "codex_version", "measurement",
                                       "dataset_revision", "dataset_plan_sha256", "runtime", "grading", "numerical_threads")}
    plan.update(model=MODEL, reasoning_effort=EFFORT, authentication="Native Codex ChatGPT subscription; no OpenAI API key.",
        concurrency=8, scientific_concurrency=2, attempts_per_task=1, preflight=[],
        model_settings={"model_reasoning_effort": EFFORT, "provider": "openai", "transport": "native WebSocket",
                        "model_context_window": 131072, "model_auto_compact_token_limit": 110000},
        attempt_policy="One original attempt per task; no validator feedback or business retries. Stop dispatch on authentication, quota, native transport or observation failure.")
    plan["measurement"] = {**plan["measurement"], "D": "Native Codex WebSocket request spans through response stream completion, warmup excluded; validated against per-turn response receipts. Excludes tools and customer calls; includes client/network/service time, not pure GPU thinking time."}
    sources = [Path(__file__), ROOT / "experiments/e3/codex_subscription_timing.py",
               ROOT / "experiments/e3/export_codex_deepseek.py", ROOT / "experiments/e3/compare_codex_llm_times.py",
               ROOT / "experiments/e3/plot_trace_state_vs_llm.py"]
    plan["files"].update({str(path): digest(path) for path in sources})
    staged = OUTPUT / "raw/scientific/inputs"
    staged.mkdir(parents=True)
    for path in (ROOT / "traces/datasets/scientific-71/inputs").iterdir():
        capture.codex_gpt_oss.stage_input(path, staged)
    write(OUTPUT / "raw/plan.json", plan)
    write(OUTPUT / "raw/seal.json", {"plan_sha256": digest(OUTPUT / "raw/plan.json")})
    for path in sources:
        target = OUTPUT / "producer-source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    write(OUTPUT / "manifest.json", {"schema_version": 1, "harness": "codex", "model": MODEL,
        "reasoning_effort": EFFORT, "authentication": "chatgpt_subscription", "dataset": plan["dataset_revision"],
        "workloads": dict(Counter(t["workload"] for t in plan["tasks"])), "capture_status": "prepared",
        "raw_directory": "raw", "captures_directory": "captures", "attempt_index": "attempts.jsonl",
        "contains_retries": False, "concurrency": 8, "scientific_concurrency": 2,
        "tool_environment": plan["runtime"], "format": "atsuite-atg-v1-with-native-evidence"})
    (OUTPUT / "attempts.jsonl").write_text("")
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    catalog["runs"].append({"harness": "codex", "model": MODEL, "reasoning_effort": EFFORT,
        "dataset": plan["dataset_revision"], "manifest": str((OUTPUT / "manifest.json").relative_to(ROOT / "traces")),
        "capture_status": "prepared", "tasks": 213})
    write(catalog_path, catalog)
    print(json.dumps({"tasks": 213, "model": MODEL, "effort": EFFORT, "authentication": "chatgpt_subscription", "output": str(OUTPUT)}), flush=True)


async def native_codex(folder, identity, definitions, prompt, system, tools, endpoint, plan) -> dict:
    """Use Codex's built-in OpenAI subscription provider and actual native request spans."""
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
        os.environ.pop(key, None)
    os.environ["CODEX_HOME"] = str(AUTH_HOME)
    codex_api_timing.TimingCollector = SubscriptionTimingCollector
    config = {"model": {"name": MODEL, "codex_overrides": {
        "model_provider": '"openai"', "model_reasoning_effort": '"high"', "forced_login_method": '"chatgpt"',
        "model_context_window": "131072", "model_auto_compact_token_limit": "110000"}},
        "tool": {"endpoint": endpoint}, "session_timeout_s": 900}
    manifest = folder / "public-task.json"
    write(manifest, {"tasks": [{"task_id": identity, "prompt": prompt, "tool_definitions": definitions}]})
    workload = next(t["workload"] for t in plan["tasks"] if t["id"] == identity)
    resume, clean, rounds = None, False, []
    try:
        for number in range(10):
            directory = folder / "codex/rounds" / f"{number:02d}"
            result = await codex_capture.run(identity, config, directory, manifest=manifest, workload=workload,
                uid=identity, resume_id=resume, prompt=system + "\n\n" + prompt if number == 0 else prompt)
            rounds.append(directory)
            resume = result["request_id"]
            answer = (directory / "answer.txt").read_text() if (directory / "answer.txt").exists() else ""
            (folder / "answer.txt").write_text(answer)
            if result["task_status"] != "agent_completed":
                raise RuntimeError("Subscribed native Codex failed: " + str(result.get("error")))
            if tools.user_model is None or tools.user_stopped:
                break
            reply = await tools.speak(answer)
            if tools.user_stopped:
                break
            prompt = reply["message"]
        else:
            raise RuntimeError("Customer dialogue turn budget exhausted")
        clean = True
        return {"text": answer}
    finally:
        write(folder / "dialogue.json", {"messages": tools.user_messages if tools.user_model else []})
        api = folder / "api"
        api.mkdir()
        calls, normalization_error = [], None
        for directory in rounds:
            try:
                calls.extend(response_calls(directory, MODEL, EFFORT, len(calls)))
            except (AssertionError, KeyError, IndexError, ValueError) as exc:
                normalization_error = type(exc).__name__ + ": " + str(exc)
                break
        (api / "llm-api-calls.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
        boundaries = [{"event": kind, **call} for call in calls for kind in ("start", "end")]
        (api / "llm-api-events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in boundaries))
        write(api / "llm-api-summary.json", {"complete": bool(clean and calls and not normalization_error),
            "generation_api_calls": len(calls), "attempt_duration_sum_s": sum(c["duration_s"] for c in calls),
            "attempt_timing_complete": bool(calls) and not normalization_error,
            "incomplete_response_streams": int(bool(normalization_error)), "normalization_error": normalization_error,
            "boundary": plan["measurement"]["D"], "authentication": "chatgpt_subscription"})
        if normalization_error:
            raise RuntimeError("Native timing validation failed: " + normalization_error)


async def worker(identity: str) -> None:
    bailian_probe.native_codex = native_codex
    with sol_capture() as configured:
        await configured.worker(identity)


def collect() -> dict:
    with sol_capture():
        summary = exporter.collect()
    summary.update(reasoning_effort=EFFORT, authentication="chatgpt_subscription", concurrency=8, scientific_concurrency=2)
    write(OUTPUT / "summary.json", summary)
    write(OUTPUT / "raw/summary.json", summary)
    seal_path = OUTPUT / "conversion-seal.json"
    seal = json.loads(seal_path.read_text())
    for name in ("summary.json", "raw/summary.json"):
        seal["files"][name] = digest(OUTPUT / name)
    write(seal_path, seal)
    return summary


async def run(limit: int | None) -> None:
    with sol_capture() as configured:
        plan = configured.verify_plan()
    pending = [t for t in plan["tasks"] if not (OUTPUT / "raw/formal" / t["id"] / "probe-result.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    else:
        pending.sort(key=lambda task: task["workload"] != "ScientificComputation")
    small_slots, science_slots, stop = asyncio.Semaphore(6), asyncio.Semaphore(2), asyncio.Event()

    def status(errors):
        receipts = []
        for path in (OUTPUT / "raw/formal").glob("*/probe-result.json"):
            try:
                receipts.append(json.loads(path.read_text()))
            except json.JSONDecodeError:
                continue  # Another worker may still be writing; final collection reads strictly after all workers exit.
        write(OUTPUT / "status.json", {"updated_utc": datetime.now(UTC).isoformat(), "planned": 213,
            "completed": len(receipts), "passed": sum(r["success"] for r in receipts), "gate_errors": errors,
            "model": MODEL, "reasoning_effort": EFFORT, "authentication": "chatgpt_subscription",
            "concurrency": 8, "scientific_concurrency": 2})

    async def launch(task):
        async with science_slots if task["workload"] == "ScientificComputation" else small_slots:
            if stop.is_set():
                return
            folder = OUTPUT / "raw/formal" / task["id"]
            try:
                assert not (folder / "started.json").exists(), "Preserve interrupted attempt: " + str(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.capture_codex_sol",
                        "worker", "--identity", task["id"], cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "CODEX_HOME": str(AUTH_HOME),
                             "ATSUITE_SESSION_ROOT": str(folder / "session"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                assert child.returncode == 0 and (folder / "probe-result.json").exists(), str(folder)
                receipt = json.loads((folder / "probe-result.json").read_text())
                assert receipt["D_complete"], "Native timing/authentication gate failed: " + str(folder)
                assert "Incomplete logical state observation" not in str(receipt["error"])
                print(json.dumps({"task": task["id"], "workload": task["workload"], "passed": receipt["success"],
                    "llm_calls": receipt["api_calls"], "D_s": receipt["D_api_s"], "error": receipt["error"]}), flush=True)
                status([])
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(task) for task in pending), return_exceptions=True)
    errors = [str(result) for result in results if isinstance(result, BaseException)]
    status(errors)
    summary = collect()
    write(OUTPUT / "pipeline-status.json", {"status": "complete" if summary["completed"] == 213 and summary["capture_complete"] == 213 else "in_progress" if not errors else "needs_review",
        "updated_utc": datetime.now(UTC).isoformat(), "completed": summary["completed"], "passed": summary["passed"],
        "atg_exported": summary["atg_exported"], "gate_errors": errors})
    if errors:
        raise RuntimeError("; ".join(errors))
    from experiments.e3.compare_codex_llm_times import run as compare
    compare()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "run", "collect"))
    parser.add_argument("--identity")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.identity))
    elif args.action == "run":
        asyncio.run(run(args.limit))
    else:
        collect()
