"""Increase dispatch concurrency while preserving the frozen original capture producer."""

import argparse
import asyncio
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3 import capture_codex_deepseek as capture
from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.plot_codex_bailian import events


async def run(concurrency: int, scientific_concurrency: int) -> None:
    """Give small tasks more slots, with a separate bound for numerical memory use."""
    plan = capture.verify_plan()
    output = capture.OUTPUT
    existing = [output / "raw/formal" / task["id"] for task in plan["tasks"]]
    unfinished = [str(p) for p in existing if (p / "started.json").exists() and not (p / "probe-result.json").exists()]
    if unfinished:
        raise RuntimeError("Wait for or inspect the existing in-flight attempts: " + ", ".join(unfinished))
    settings = {"started_utc": datetime.now(UTC).isoformat(), "concurrency": concurrency,
        "scientific_concurrency": scientific_concurrency, "numerical_threads": plan["numerical_threads"],
        "small_task_concurrency": concurrency - scientific_concurrency,
        "original_plan_concurrency": plan["concurrency"], "original_plan_sha256": digest(output / "raw/plan.json"),
        "reason": "User requested higher dispatch concurrency; task/model/tool settings and original attempts retained.",
        "dispatcher_sha256": digest(Path(__file__))}
    directory = output / "dispatches" / datetime.now(UTC).strftime("%H%M%S%f")
    directory.mkdir(parents=True)
    write(directory / "settings.json", settings)
    shutil.copyfile(__file__, directory / "dispatcher.py")
    manifest = json.loads((output / "manifest.json").read_text())
    manifest.update(concurrency=concurrency, scientific_concurrency=scientific_concurrency,
                    effective_dispatch=str((directory / "settings.json").relative_to(output)))
    write(output / "manifest.json", manifest)
    global_slots, scientific_slots = asyncio.Semaphore(concurrency), asyncio.Semaphore(scientific_concurrency)
    small_slots = asyncio.Semaphore(concurrency - scientific_concurrency)
    stop = asyncio.Event()

    def status(errors):
        rows = [json.loads(p.read_text()) for p in (output / "raw/formal").glob("*/probe-result.json")]
        write(output / "status.json", {"updated_utc": datetime.now(UTC).isoformat(), "planned": 213,
            "completed": len(rows), "passed": sum(r["success"] for r in rows), "gate_errors": errors, **settings})

    async def launch(task):
        # Acquire the scientific limit first so queued large tasks cannot occupy all slots.
        group = scientific_slots if task["workload"] == "ScientificComputation" else small_slots
        async with group, global_slots:
            if stop.is_set():
                return
            folder = output / "raw/formal" / task["id"]
            try:
                if (folder / "started.json").exists():
                    raise RuntimeError("Preserve existing attempt: " + str(folder))
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.capture_codex_deepseek",
                        "worker", "--identity", task["id"], cwd=capture.ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "CODEX_HOME": str(folder / "codex-home"),
                            "ATSUITE_SESSION_ROOT": str(folder / "session"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                if child.returncode or not (folder / "probe-result.json").exists():
                    raise RuntimeError("Worker missing final receipt: " + str(folder))
                row = json.loads((folder / "probe-result.json").read_text())
                api = events(folder / "api/llm-api-calls.jsonl")
                if any(c.get("http_status") in (400, 401, 403, 404) for c in api):
                    raise RuntimeError("API configuration gate failed: " + str(folder))
                if not row["D_complete"] or "Incomplete logical state observation" in str(row["error"]):
                    raise RuntimeError("Measurement gate failed: " + str(folder))
                print(json.dumps({"task": row["id"], "workload": row["workload"], "passed": row["success"],
                    "api_calls": row["api_calls"], "D_s": row["D_api_s"], "S_MiB": row["S_total_MiB"], "error": row["error"]}), flush=True)
                status([])
            except Exception:
                stop.set()
                raise

    pending = [task for task in plan["tasks"] if not (output / "raw/formal" / task["id"] / "probe-result.json").exists()]
    pending.sort(key=lambda task: task["workload"] != "ScientificComputation")
    results = await asyncio.gather(*(launch(task) for task in pending), return_exceptions=True)
    errors = [str(result) for result in results if isinstance(result, BaseException)]
    status(errors)
    summary = capture.collect()
    summary.update(concurrency=concurrency, scientific_concurrency=scientific_concurrency,
                   effective_dispatch=manifest["effective_dispatch"])
    write(output / "summary.json", summary)
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--scientific-concurrency", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.scientific_concurrency < args.concurrency:
        parser.error("Require 1 <= scientific concurrency < total concurrency")
    asyncio.run(run(args.concurrency, args.scientific_concurrency))
