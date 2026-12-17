"""Capture official-first142 using native Codex and DeepSeek's official Responses API."""

import argparse
import asyncio
import json
import os
import subprocess
import sys

from experiments.e3.capture_model import write
from experiments.e3.codex_bailian_capture import TimedTools
from experiments.e3.manifest import digest
from experiments.e3.prepare_official_142 import OUTPUT as DATASET, ROOT

OUTPUT = ROOT / "results/e3-codex-deepseek-official142-20261109"


def validate_filesystem(task, workspace):
    """Run the unchanged upstream grader; original tasks may legitimately move/edit inputs."""
    result = subprocess.run([sys.executable, task["verify"]], cwd=workspace,
        env={**os.environ, "FILESYSTEM_TEST_DIR": str(workspace)},
        capture_output=True, text=True, timeout=90)
    return {"ok": result.returncode == 0, "returncode": result.returncode,
            "basis": "Unmodified pinned upstream MCPMark verifier", "log": result.stdout + result.stderr}


async def native_codex(folder, identity, definitions, prompt, system, tools, endpoint, plan):
    from experiments.e3.codex_capture import run
    from experiments.e3.omp_api_timing import TimingProxy

    api = folder / "api"
    api.mkdir()
    proxy = TimingProxy(api, plan["api_base_url"], plan["model"], api_path="responses",
                        request_overrides=plan["model_settings"], flat_tool_namespaces=True)
    prefix = "model_providers.deepseek_direct."
    overrides = {"model_provider": '"deepseek_direct"', prefix + "name": '"DeepSeek Official"',
        prefix + "base_url": json.dumps(proxy.base_url), prefix + "env_key": '"DEEPSEEK_API_KEY"',
        prefix + "wire_api": '"responses"', prefix + "requires_openai_auth": "false",
        prefix + "supports_websockets": "false", prefix + "request_max_retries": "0",
        prefix + "stream_max_retries": "0", "model_reasoning_effort": '"high"',
        "model_context_window": "1048576", "model_auto_compact_token_limit": "900000"}
    config = {"model": {"name": plan["model"], "codex_overrides": overrides},
              "tool": {"endpoint": endpoint}, "session_timeout_s": 1800}
    manifest = folder / "public-task.json"
    write(manifest, {"tasks": [{"task_id": identity, "prompt": prompt, "tool_definitions": definitions}]})
    workload = next((t["workload"] for t in plan["tasks"] if t["id"] == identity), "Filesystem")
    resume, clean = None, False
    try:
        for number in range(20):
            directory = folder / "codex/rounds" / f"{number:02d}"
            result = await run(identity, config, directory, manifest=manifest, workload=workload,
                uid=identity, resume_id=resume, prompt=system + "\n\n" + prompt if number == 0 else prompt)
            resume = result["request_id"]
            answer = (directory / "answer.txt").read_text() if (directory / "answer.txt").exists() else ""
            (folder / "answer.txt").write_text(answer)
            if result["task_status"] != "agent_completed":
                raise RuntimeError("Native Codex failed: " + str(result.get("error")))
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
        expected = sum(c.get("response_metadata", {}).get("status") == "completed" for c in proxy.calls)
        await asyncio.to_thread(proxy.finish, clean, expected)


def prepare():
    if OUTPUT.exists():
        raise FileExistsError("Preserve the existing capture")
    plan = json.loads((DATASET / "plan.json").read_text())
    assert digest(DATASET / "plan.json") == json.loads((DATASET / "seal.json").read_text())["plan_sha256"]
    first = [next(t for t in plan["tasks"] if t["workload"] == workload)
             for workload in ("Filesystem", "Retail")]
    plan["tasks"] = first + [t for t in plan["tasks"] if t not in first]
    plan["dataset_plan"] = str(DATASET / "plan.json")
    plan["dataset_plan_sha256"] = digest(DATASET / "plan.json")
    plan["attempt_policy"] = "One formal attempt per task; preserve failures, no score-driven repairs. Technical warmups isolated. Stop dispatch on authentication/configuration/state-observation failure."
    OUTPUT.mkdir(parents=True)
    write(OUTPUT / "plan.json", plan)
    write(OUTPUT / "seal.json", {"plan_sha256": digest(OUTPUT / "plan.json")})


async def worker(identity, phase="formal"):
    from experiments.e3 import codex_gpt_oss as base
    from experiments.e3.bailian_probe import success

    base.OUTPUT = OUTPUT
    base.PilotTools = TimedTools
    base.native_codex = native_codex
    base.validate_filesystem = validate_filesystem
    plan = base.load_plan(identity)
    base.MODEL = plan["model"]
    await base.worker(identity, phase)
    folder = OUTPUT / phase / identity
    row = json.loads((folder / "result.json").read_text())
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    dialogue = json.loads((folder / "dialogue.json").read_text())["messages"] if (folder / "dialogue.json").exists() else []
    write(folder / "probe-result.json", {**row, **success(row, task, dialogue),
        "provider": plan["provider"], "derived": task["derived"], "source_task_id": task["source_task_id"]})


async def batch(limit):
    plan = json.loads((OUTPUT / "plan.json").read_text())
    pending = [t for t in plan["tasks"] if not (OUTPUT / "formal" / t["id"] / "probe-result.json").exists()]
    if limit:
        pending = pending[:limit]
    semaphore, stop = asyncio.Semaphore(plan["concurrency"]), asyncio.Event()

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            folder = OUTPUT / "formal" / task["id"]
            try:
                assert not (folder / "started.json").exists(), str(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    process = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.capture_official_142",
                        "worker", "--identity", task["id"], cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(folder / "session"),
                            "CODEX_HOME": str(folder / "codex-home"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await process.wait()
                assert process.returncode == 0, str(folder)
                row = json.loads((folder / "probe-result.json").read_text())
                calls_path = folder / "api/llm-api-calls.jsonl"
                calls = [json.loads(s) for s in calls_path.read_text().splitlines()] if calls_path.exists() else []
                if (any(c.get("http_status") in (400, 401, 403, 404) for c in calls)
                        or "Incomplete logical state observation" in str(row["error"])):
                    raise RuntimeError("Configuration/state observation gate failed: " + str(folder))
                print(json.dumps({k: row[k] for k in ("id", "success", "D_api_s", "S_total_MiB", "error")}), flush=True)
            except Exception:
                stop.set()
                raise

    outcomes = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    errors = [str(r) for r in outcomes if isinstance(r, BaseException)]
    rows = [json.loads(p.read_text()) for p in (OUTPUT / "formal").glob("*/probe-result.json")]
    write(OUTPUT / "status.json", {"planned": 142, "completed": len(rows), "successes": sum(r["success"] for r in rows), "gate_errors": errors})
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker"))
    parser.add_argument("--identity")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.identity))
    else:
        asyncio.run(batch(args.limit))
