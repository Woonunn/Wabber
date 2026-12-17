"""Capture the sealed easy-142 collection with native Codex and Qwen3.5-27B."""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3 import bailian_probe
from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.workload_pilot import PilotTools

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "results/e3-workload-easy-142"
OUTPUT = ROOT / "results/e3-codex-qwen35-27b-easy-142"


class TimedTools(PilotTools):
    """Keep original validation/state observation and add call-boundary clocks."""

    async def call(self, name, args, key, wave=None):
        started, monotonic, error = time.time_ns(), time.perf_counter(), None
        try:
            return await super().call(name, args, key, wave)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            self.recorder.emit("tool_timing", key=key, tool_name=name,
                category="customer_simulation" if name == "speak_to_user" else "backend_tool",
                started_ns=started, ended_ns=time.time_ns(), duration_s=time.perf_counter() - monotonic,
                error_type=error)

    async def speak(self, message):
        started, monotonic, error = time.time_ns(), time.perf_counter(), None
        invoked = not self.user_stopped
        try:
            return await super().speak(message)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            self.recorder.emit("customer_timing", started_ns=started, ended_ns=time.time_ns(),
                duration_s=time.perf_counter() - monotonic, model_invoked=invoked, error_type=error)


def load_plan(output: Path) -> dict:
    """Verify both experiment identity and every sealed producer/input asset."""
    assert digest(output / "plan.json") == json.loads((output / "seal.json").read_text())["plan_sha256"]
    plan = json.loads((output / "plan.json").read_text())
    assert plan["model"] == "qwen3.5-27b"
    assert Counter(t["workload"] for t in plan["tasks"]) == {"Filesystem": 71, "Retail": 71}
    assert len({t["id"] for t in plan["tasks"]}) == 142
    for name, expected in plan["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Sealed asset changed: " + name)
    return plan


def prepare(output: Path, concurrency: int) -> None:
    """Seal a separate capture, retaining the original dataset and its exact settings."""
    if output.exists():
        raise FileExistsError("Preserve the existing capture")
    plan = load_plan(DATASET)
    first = [next(t for t in plan["tasks"] if t["workload"] == w) for w in ("Filesystem", "Retail")]
    plan["tasks"] = first + [t for t in plan["tasks"] if t not in first]
    plan.update(dataset_plan_sha256=digest(DATASET / "plan.json"), dataset_plan=str(DATASET / "plan.json"),
        concurrency=concurrency, attempts_per_task=1,
        measurement={"D": "Every candidate HTTP attempt through full response EOF; exclude tools, customer simulation and scheduler waits. Not pure GPU thinking time.",
            "S": "Cumulative SDK logical state reads plus writes, including repeated accesses; not peak RAM or physical storage traffic.",
            "tool": "SDK/MCP bridge operation wall time, including observation overhead, after the per-session serialization lock; native MCP roundtrip latency is retained separately.",
            "customer": "Separate customer-call wall times and native customer-model API records; excluded from candidate D and backend tool time."},
        attempt_policy="No task retries or validator feedback. Keep business failures and candidate/provider errors. Stop dispatch on missing receipts, authentication/configuration errors or incomplete SDK observations.")
    output.mkdir(parents=True)
    source = Path(__file__).resolve()
    snapshot = output / "producer-source" / source.relative_to(ROOT)
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(source.read_bytes())
    plan["files"].update({str(source): digest(source), str(snapshot): digest(snapshot)})
    write(output / "plan.json", plan)
    write(output / "seal.json", {"plan_sha256": digest(output / "plan.json")})
    print(json.dumps({"tasks": 142, "concurrency": concurrency, "output": str(output)}))


async def worker(output: Path, identity: str) -> None:
    """Run the already validated Bailian adapter with the timed resident backend."""
    from experiments.e3 import codex_gpt_oss as capture

    plan = load_plan(output)
    if identity not in {t["id"] for t in plan["tasks"]}:
        raise ValueError("Unknown sealed task")
    capture.PilotTools = TimedTools
    await bailian_probe.worker(output, identity)


async def run(output: Path, limit: int | None) -> None:
    """Dispatch bounded fresh processes; finish in-flight work before reporting a gate error."""
    plan = load_plan(output)
    pending = [t for t in plan["tasks"] if not (output / "formal" / t["id"] / "probe-result.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    semaphore, stop = asyncio.Semaphore(plan["concurrency"]), asyncio.Event()

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            folder = output / "formal" / task["id"]
            try:
                if (folder / "started.json").exists():
                    raise RuntimeError("Inspect interrupted attempt: " + str(folder))
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.codex_bailian_capture",
                        "worker", "--output", str(output), "--identity", task["id"], cwd=ROOT,
                        stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "CODEX_HOME": str(folder / "codex-home"),
                             "ATSUITE_SESSION_ROOT": str(folder / "session"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                if child.returncode or not (folder / "probe-result.json").exists():
                    raise RuntimeError("Worker missing final receipt: " + str(folder))
                row = json.loads((folder / "probe-result.json").read_text())
                path = folder / "api/llm-api-calls.jsonl"
                calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
                if (any(c.get("http_status") in (401, 403, 404) for c in calls)
                        or "Incomplete logical state observation" in str(row["error"])):
                    raise RuntimeError("Capture/configuration gate failed: " + str(folder))
                print(json.dumps({"id": row["id"], "workload": row["workload"], "passed": row["success"],
                    "D_api_s": row["D_api_s"], "S_MiB": row["S_total_MiB"], "tool_calls": row["tool_calls"],
                    "api_calls": row["api_calls"], "error": row["error"]}), flush=True)
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    failures = [str(result) for result in results if isinstance(result, BaseException)]
    receipts = [json.loads(p.read_text()) for p in (output / "formal").glob("*/probe-result.json")]
    write(output / "status.json", {"updated_utc": datetime.now(UTC).isoformat(), "planned": 142,
        "completed": len(receipts), "passed": sum(r["success"] for r in receipts), "gate_errors": failures})
    if failures:
        raise RuntimeError("; ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--identity")
    args = parser.parse_args()
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Concurrency and limit must be positive")
    if args.action == "prepare":
        prepare(args.output.resolve(), args.concurrency)
    elif args.action == "worker":
        asyncio.run(worker(args.output.resolve(), args.identity))
    else:
        asyncio.run(run(args.output.resolve(), args.limit))
