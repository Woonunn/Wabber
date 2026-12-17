"""Capture the61 official Retail scenarios with native Codex/Qwen; discard failures."""

import argparse
import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from experiments.e3.bailian_probe import bailian_request, success
from experiments.e3.capture_model import write
from experiments.e3.capture_official_142_v2 import OfficialTimedTools
from experiments.e3.manifest import digest

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "traces/datasets/combined-203-v1"
OUTPUT = ROOT / "traces/codex/qwen3.5-27b/retail-official61/2026-11-09"
RAW = OUTPUT / "raw"
MODEL = "qwen3.5-27b"


def prepare() -> None:
    """Pin the exact source scenarios, user simulator and candidate deployment."""
    if OUTPUT.exists():
        raise FileExistsError("Preserve the existing capture")
    source = json.loads((DATASET / "plan.json").read_text())
    assert digest(DATASET / "plan.json") == json.loads((DATASET / "seal.json").read_text())["plan_sha256"]
    tasks = [copy.deepcopy(t) for t in source["tasks"] if t["workload"] == "Retail"]
    assert len(tasks) == len({t["id"] for t in tasks}) == 61
    reference = ROOT / "traces/codex/deepseek-v4.1-flash/official-first-142-v1/2026-11-09/raw/plan.json"
    controls = json.loads(reference.read_text())
    baseline = ROOT / "results/e3-codex-qwen35-27b-easy-142/plan.json"
    previous = json.loads(baseline.read_text())
    source_retail = {t["id"]: t for t in controls["tasks"] if t["workload"] == "Retail"}
    assert all(t == source_retail[t["id"]] for t in tasks)
    sources = [Path(__file__), DATASET / "plan.json", DATASET / "seal.json", reference, baseline]
    sources += [ROOT / "experiments/e3" / (n + ".py") for n in (
        "codex_gpt_oss", "codex_capture", "codex_bailian_capture", "capture_official_142_v2",
        "workload_pilot", "pilot_tools", "factorial_selection", "bailian_probe", "omp_api_timing", "responses_tools")]
    sources += [ROOT / "atsuite_sdk" / n for n in ("state.py", "abstract.py")]
    sources += [Path(name) for name in controls["files"] if "/tau2-bench/" in name]
    sources += [ROOT / "benchmarks/DataSciBench/langgraph_agent/model_client.py"]
    settings = {**previous["model_settings"], "max_output_tokens": 16384}
    plan = {"tasks": tasks, "preflight": [], "dataset_revision": "retail-official61-v1", "model": MODEL,
        "provider": "aliyun-bailian", "api_base_url": previous["api_base_url"], "api_key_env": previous["api_key_env"],
        "model_settings": settings, "retail_user_model": controls["retail_user_model"],
        "measurement": controls["measurement"], "grading": controls["grading"],
        "codex_version": subprocess.check_output(["codex", "--version"], text=True).strip(),
        "concurrency": 4, "counts": {"Retail": 61}, "attempts_per_task": 1,
        "source_dataset_plan_sha256": digest(DATASET / "plan.json"),
        "reference_capture_plan_sha256": digest(reference),
        "protocol": "Fresh resident MCP session per task; preserve DB state between calls. Same scenarios, tools, user simulator and validation as DeepSeek. Candidate Qwen thinking enabled;16k output cap;131072 configured context;20 outer dialogue turns;1800s per native turn. No score retries.",
        "retention": "Immediately delete unsuccessful attempt directories. Retain only successful task definitions, traces and measurements after completion. Existing source datasets are unchanged.",
        "files": {str(p.resolve()): digest(p) for p in sources}}
    RAW.mkdir(parents=True)
    write(RAW / "plan.json", plan)
    write(RAW / "seal.json", {"plan_sha256": digest(RAW / "plan.json")})
    write(RAW / "progress.json", {"processed": [], "passed": [], "discarded": 0})
    print(json.dumps({"tasks": 61, "model": MODEL, "concurrency": 4, "output": str(OUTPUT)}), flush=True)


async def native_codex(folder, identity, definitions, prompt, system, tools, endpoint, plan):
    """Reuse the validated Bailian protocol with complete stream timing."""
    from experiments.e3.codex_capture import run
    from experiments.e3.omp_api_timing import TimingProxy

    api = folder / "api"
    api.mkdir()
    proxy = TimingProxy(api, plan["api_base_url"], MODEL, api_path="responses",
        request_overrides=plan["model_settings"], flat_tool_namespaces=True, request_transform=bailian_request)
    prefix = "model_providers.bailian."
    overrides = {"model_provider": '"bailian"', prefix + "name": '"Alibaba Bailian"',
        prefix + "base_url": json.dumps(proxy.base_url), prefix + "env_key": json.dumps(plan["api_key_env"]),
        prefix + "wire_api": '"responses"', prefix + "requires_openai_auth": "false",
        prefix + "supports_websockets": "false", prefix + "request_max_retries": "0",
        prefix + "stream_max_retries": "0", "model_reasoning_effort": '"high"',
        "model_context_window": "131072", "model_auto_compact_token_limit": "110000"}
    config = {"model": {"name": MODEL, "codex_overrides": overrides},
              "tool": {"endpoint": endpoint}, "session_timeout_s": 1800}
    manifest = folder / "public-task.json"
    write(manifest, {"tasks": [{"task_id": identity, "prompt": prompt, "tool_definitions": definitions}]})
    resume, clean = None, False
    try:
        for number in range(20):
            directory = folder / "codex/rounds" / f"{number:02d}"
            result = await run(identity, config, directory, manifest=manifest, workload="Retail", uid=identity,
                resume_id=resume, prompt=system + "\n\n" + prompt if number == 0 else prompt)
            resume = result["request_id"]
            answer = (directory / "answer.txt").read_text() if (directory / "answer.txt").exists() else ""
            (folder / "answer.txt").write_text(answer)
            if result["task_status"] != "agent_completed":
                raise RuntimeError("Native Codex failed: " + str(result.get("error")))
            if tools.user_stopped:
                break
            response = await tools.speak(answer)
            if tools.user_stopped:
                break
            prompt = response["message"]
        else:
            raise RuntimeError("Customer dialogue turn budget exhausted")
        clean = True
        return {"text": answer}
    finally:
        write(folder / "dialogue.json", {"messages": tools.user_messages})
        expected = sum(c.get("response_metadata", {}).get("status") == "completed" for c in proxy.calls)
        await asyncio.to_thread(proxy.finish, clean, expected)


async def worker(identity: str) -> None:
    from experiments.e3 import codex_gpt_oss as base

    base.OUTPUT, base.MODEL = RAW, MODEL
    base.PilotTools, base.native_codex = OfficialTimedTools, native_codex
    plan = base.load_plan(identity)
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    await base.worker(identity, "formal")
    folder = RAW / "formal" / identity
    row = json.loads((folder / "result.json").read_text())
    dialogue = json.loads((folder / "dialogue.json").read_text())["messages"] if (folder / "dialogue.json").exists() else []
    write(folder / "probe-result.json", {**row, **success(row, task, dialogue), "provider": "aliyun-bailian",
        "derived": False, "source_task_id": task["source_task_id"]})


async def batch(limit: int | None) -> None:
    plan = json.loads((RAW / "plan.json").read_text())
    progress = json.loads((RAW / "progress.json").read_text())
    pending = [t for t in plan["tasks"] if t["id"] not in progress["processed"]]
    if limit is not None:
        pending = pending[:limit]
    semaphore, stop = asyncio.Semaphore(plan["concurrency"]), asyncio.Event()

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            identity = task["id"]
            folder = RAW / "formal" / identity
            try:
                assert not (folder / "started.json").exists(), "Interrupted attempt: " + str(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    process = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.capture_qwen_retail61",
                        "worker", "--identity", identity, cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "CODEX_HOME": str(folder / "codex-home"),
                            "ATSUITE_SESSION_ROOT": str(folder / "session"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await process.wait()
                receipt = folder / "probe-result.json"
                if process.returncode or not receipt.exists():
                    raise RuntimeError("Capture worker failed before receipt: " + identity)
                row = json.loads(receipt.read_text())
                path = folder / "api/llm-api-calls.jsonl"
                calls = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
                gate = (any(c.get("http_status") in (400, 401, 403, 404) for c in calls)
                        or "Incomplete logical state observation" in str(row["error"]))
                progress["processed"].append(identity)
                if row["success"]:
                    progress["passed"].append(identity)
                    temporary = folder / "codex-home/.tmp"
                    if temporary.exists():
                        shutil.rmtree(temporary)
                else:
                    progress["discarded"] += 1
                    shutil.rmtree(folder)
                write(RAW / "progress.json", progress)
                write(OUTPUT / "status.json", {"planned": 61, "attempted": len(progress["processed"]),
                    "passed": len(progress["passed"]), "discarded": progress["discarded"],
                    "failed_traces_retained": 0, "complete": len(progress["processed"]) == 61})
                print(json.dumps({"id": identity, "passed": row["success"], "attempted": len(progress["processed"]),
                    "passed_total": len(progress["passed"]), "discarded_total": progress["discarded"]}), flush=True)
                if gate:
                    raise RuntimeError("API configuration/state observation gate failed; failed trace deleted: " + identity)
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    errors = [str(r) for r in results if isinstance(r, BaseException)]
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "run"))
    parser.add_argument("--identity")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.identity))
    else:
        asyncio.run(batch(args.limit))
