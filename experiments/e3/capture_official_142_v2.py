"""Use tau2's official substring termination semantics for the official-first cohort."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from experiments.e3 import capture_official_142 as original
from experiments.e3.capture_model import write
from experiments.e3.manifest import digest

TOKENS = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
PATCH = original.OUTPUT / "termination-patch.json"


def is_stop(message):
    """Match pinned tau2 user_simulator.UserSimulator.is_stop for text messages."""
    return any(token in message for token in TOKENS)


class OfficialTimedTools(original.TimedTools):
    async def speak(self, message):
        response = await super().speak(message)
        self.user_stopped = self.user_stopped or is_stop(response["message"])
        return response


async def worker(identity):
    patch = json.loads(PATCH.read_text())
    assert digest(Path(__file__)) == patch["source_sha256"]
    original.TimedTools = OfficialTimedTools
    await original.worker(identity)
    receipt = original.OUTPUT / "formal" / identity / "probe-result.json"
    write(receipt, {**json.loads(receipt.read_text()), "runtime_patch": "retail-termination-v2",
                    "runtime_patch_sha256": digest(PATCH)})


async def batch():
    plan = json.loads((original.OUTPUT / "plan.json").read_text())
    pending = [t for t in plan["tasks"] if not (original.OUTPUT / "formal" / t["id"] / "probe-result.json").exists()]
    semaphore, stop = asyncio.Semaphore(plan["concurrency"]), asyncio.Event()

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            folder = original.OUTPUT / "formal" / task["id"]
            try:
                assert not (folder / "started.json").exists(), str(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    process = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.capture_official_142_v2",
                        "worker", "--identity", task["id"], cwd=original.ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(folder / "session"),
                            "CODEX_HOME": str(folder / "codex-home"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await process.wait()
                assert process.returncode == 0, str(folder)
                row = json.loads((folder / "probe-result.json").read_text())
                path = folder / "api/llm-api-calls.jsonl"
                calls = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
                if (any(c.get("http_status") in (400, 401, 403, 404) for c in calls)
                        or "Incomplete logical state observation" in str(row["error"])):
                    raise RuntimeError("Configuration/state observation gate failed: " + str(folder))
                print(json.dumps({k: row[k] for k in ("id", "success", "D_api_s", "S_total_MiB", "error")}), flush=True)
                rows = [json.loads(p.read_text()) for p in (original.OUTPUT / "formal").glob("*/probe-result.json")]
                write(original.OUTPUT / "status.json", {"planned": 142, "completed": len(rows),
                    "successes": sum(r["success"] for r in rows), "gate_errors": [], "runtime_patch": "retail-termination-v2"})
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    errors = [str(r) for r in results if isinstance(r, BaseException)]
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("worker", "run"))
    parser.add_argument("--identity")
    args = parser.parse_args()
    asyncio.run(worker(args.identity) if args.action == "worker" else batch())
