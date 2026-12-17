"""Resume unstarted Sol-high tasks with an independent native timing receiver."""

import argparse
import asyncio
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3 import capture_codex_sol as sol
from experiments.e3.codex_subscription_collector import ProcessTimingCollector
from experiments.e3.export_codex_sol import collect
from experiments.e3.capture_model import write
from experiments.e3.manifest import digest

REVISION = sol.OUTPUT / "runtime-revisions/separate-otel-v1"


def revision() -> None:
    """Record the observer change separately from the immutable input/model plan."""
    sources = [Path(__file__), Path(__file__).with_name("codex_subscription_collector.py"),
               Path(__file__).with_name("export_codex_sol.py")]
    path = REVISION / "revision.json"
    if path.exists():
        document = json.loads(path.read_text())
        assert all(digest(Path(name)) == checksum for name, checksum in document["sources"].items())
        return
    REVISION.mkdir(parents=True)
    for source in sources:
        shutil.copyfile(source, REVISION / source.name)
    write(path, {"created_utc": datetime.now(UTC).isoformat(),
        "reason": "Tensor-state serialization blocked the threaded OTLP receiver. Run it in a separate process; retain the original incomplete capture and never retry it.",
        "sources": {str(source): digest(source) for source in sources},
        "raw_plan_sha256": digest(sol.OUTPUT / "raw/plan.json"),
        "model": sol.MODEL, "reasoning_effort": sol.EFFORT, "authentication": "chatgpt_subscription"})


async def worker(identity: str) -> None:
    revision()
    sol.SubscriptionTimingCollector = ProcessTimingCollector
    folder = sol.OUTPUT / "raw/formal" / identity
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "runtime-observer.json", {"revision": "runtime-revisions/separate-otel-v1/revision.json",
        "collector": "separate_process", "revision_sha256": digest(REVISION / "revision.json")})
    await sol.worker(identity)


async def run(limit: int | None) -> None:
    revision()
    with sol.sol_capture() as capture:
        plan = capture.verify_plan()
    pending = [task for task in plan["tasks"] if not (sol.OUTPUT / "raw/formal" / task["id"] / "probe-result.json").exists()]
    pending.sort(key=lambda task: task["workload"] != "ScientificComputation")
    if limit is not None:
        pending = pending[:limit]
    small, science, stop = asyncio.Semaphore(6), asyncio.Semaphore(2), asyncio.Event()

    def status(errors):
        rows = []
        for path in (sol.OUTPUT / "raw/formal").glob("*/probe-result.json"):
            try:
                rows.append(json.loads(path.read_text()))
            except json.JSONDecodeError:
                continue
        write(sol.OUTPUT / "status.json", {"updated_utc": datetime.now(UTC).isoformat(), "planned": 213,
            "completed": len(rows), "passed": sum(row["success"] for row in rows),
            "complete_native_timing": sum(row["D_complete"] for row in rows), "gate_errors": errors,
            "model": sol.MODEL, "reasoning_effort": sol.EFFORT, "authentication": "chatgpt_subscription",
            "concurrency": 8, "scientific_concurrency": 2, "collector": "separate_process"})

    async def launch(task):
        async with science if task["workload"] == "ScientificComputation" else small:
            if stop.is_set():
                return
            folder = sol.OUTPUT / "raw/formal" / task["id"]
            try:
                assert not (folder / "started.json").exists(), "Preserve interrupted attempt: " + str(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.run_codex_sol",
                        "worker", "--identity", task["id"], cwd=sol.ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "CODEX_HOME": str(sol.AUTH_HOME),
                             "ATSUITE_SESSION_ROOT": str(folder / "session"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                assert child.returncode == 0 and (folder / "probe-result.json").exists(), str(folder)
                row = json.loads((folder / "probe-result.json").read_text())
                assert row["D_complete"], "Incomplete native timing: " + str(folder)
                assert "Incomplete logical state observation" not in str(row["error"])
                print(json.dumps({"task": row["id"], "workload": row["workload"], "passed": row["success"],
                    "llm_calls": row["api_calls"], "D_s": row["D_api_s"], "error": row["error"]}), flush=True)
                status([])
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(task) for task in pending), return_exceptions=True)
    errors = [str(result) for result in results if isinstance(result, BaseException)]
    status(errors)
    summary = collect()
    write(sol.OUTPUT / "pipeline-status.json", {"status": "needs_review" if errors else
        "complete_with_incomplete_measurements" if summary["completed"] == 213 and summary["capture_complete"] < 213 else
        "complete" if summary["completed"] == 213 else "in_progress",
        "updated_utc": datetime.now(UTC).isoformat(), "completed": summary["completed"], "passed": summary["passed"],
        "complete_traces": summary["capture_complete"], "atg_exported": summary["atg_exported"], "gate_errors": errors})
    from experiments.e3.compare_codex_llm_times import run as compare
    compare()
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker"))
    parser.add_argument("--identity")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "worker":
        asyncio.run(worker(args.identity))
    else:
        asyncio.run(run(args.limit))
