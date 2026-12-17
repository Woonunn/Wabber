"""Validate converted ATGs with the real tools and the existing ATSuite executor."""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

from atsuite.invoker import run_node
from atsuite.runtime import RuntimeSession, RuntimeTarget
from atsuite.scheduler import ToolAccess
from atsuite.tracing.core import json_value
from atsuite_sdk.response import ToolResponse
from atsuite_sdk.workflow import Trace
from experiments.e3.convert_codex_traces import bind_trace, write
from experiments.e3.manifest import digest

ROOT = Path(__file__).resolve().parents[2]


async def worker(source: Path, output: Path) -> None:
    """Run one fresh resident session with zero model/network inference calls."""
    from atsuite_sdk.abstract import registry
    from atsuite_sdk.state import get_state_runtime
    from experiments.e3.factorial_selection import PILOT, filesystem_tools
    from experiments.e3.pilot_tools import register_tools

    spec = json.loads((source / "replay.json").read_text())
    identity = spec["task"]
    state_runtime = get_state_runtime()
    assert state_runtime.runtime == "mcp" and state_runtime.root == output / "session"
    workspace = state_runtime.session_dir(identity)
    workspace.mkdir(parents=True)
    state = None
    async with AsyncExitStack() as stack:
        if spec["workload"] == "Filesystem":
            shutil.copytree(source / "inputs", workspace, dirs_exist_ok=True)
            await filesystem_tools(stack, workspace)
        else:
            shared = source / spec["initial_state"]["file"]
            original_db = PILOT / "sources/tau2-bench/data/tau2/domains/retail/db.json"
            assert digest(shared) == digest(original_db)
            _, _, state = register_tools(PILOT, "Retail")
        payload = bind_trace(json.loads((source / spec["trace"]).read_text()), workspace)
        trace = Trace.from_dict(payload)
        tool_nodes = {n["id"]: n for n in payload["nodes"] if n["type"] == "tool_use"}
        actual, sessions, sleeps = [], [], []

        def normalize(value):
            if isinstance(value, str) and spec["workspace_source"]:
                return value.replace(spec["workspace_source"], str(workspace))
            if isinstance(value, list):
                return [normalize(v) for v in value]
            if isinstance(value, dict):
                return {k: normalize(v) for k, v in value.items()}
            return value

        class Runtime:
            def open_session(self, target, uid):
                sessions.append(uid)
                return RuntimeSession(uid, target.target_id)

            def invoke(self, request):
                node_id = int(request.call_id.split('_')[-2])
                node = tool_nodes[node_id]
                assert request.tool_name == node["name"] and request.uid == identity
                result = json_value(registry.functions[request.tool_name].execute_from_dict(request.args))
                assert result == normalize(node["output"]), f"Tool output changed: {node['name']}"
                actual.append(node_id)
                return ToolResponse(result=result)

        runtime_config = SimpleNamespace(to_dict=lambda: {}, timeout=240)
        target = SimpleNamespace(name="tools", family="mcp", runtime=runtime_config)
        resolved = SimpleNamespace(family="mcp", provider=SimpleNamespace(name="local"), targets={"tools": target},
            routes={name: SimpleNamespace(target_name="tools", tool_name=name,
                tool_access=ToolAccess.from_values(binding["domain"], binding["access"]))
                for name, binding in spec["tool_bindings"].items()})
        await asyncio.to_thread(run_node, 0, {}, set(), {n.node_id: n for n in trace.nodes}, sleeps.append,
            identity, set(), [0], None, resolved, Runtime(), {"tools": RuntimeTarget("tools", "mcp", "local")}, max_workers=4)
        assert actual == list(tool_nodes) and sessions == [identity]
        expected = spec["expected_final_state"]
        if spec["workload"] == "Filesystem":
            final = {str(f.relative_to(workspace)): digest(f) for f in sorted(workspace.rglob('*')) if f.is_file()}
            assert final == expected["files"], "Final filesystem changed"
            verifier = subprocess.run([sys.executable, str(source / "verify.py")], capture_output=True, text=True,
                timeout=60, env={**os.environ, "FILESYSTEM_TEST_DIR": str(workspace)})
            (output / "verification.log").write_text(verifier.stdout + verifier.stderr)
            business_passed = verifier.returncode == 0
            assert business_passed == spec["original_business_passed"]
        else:
            encoded = json.dumps(state.db, sort_keys=True, separators=(',', ':')).encode()
            assert hashlib.sha256(encoded).hexdigest() == expected["sha256"], "Final Retail database changed"
            business_passed = spec["original_business_passed"]
        measured = spec["measurement"]
        assert abs(sum(sleeps) / 1000 - measured["candidate_D_s"] - measured["customer_wait_s"]) < 1e-7
        write(output / "result.json", {"task": identity, "tool_calls": len(actual), "all_outputs_match": True,
            "final_state_matches": True, "business_passed": business_passed, "model_calls": 0,
            "llm_and_customer_waits_skipped": True, "actual_wait_seconds": 0,
            "scope": "Real local SDK/upstream tools via ATSuite run_node; not cloud performance."})


async def verify(source: Path, output: Path) -> None:
    """Keep each validation state isolated; stop dispatch after a runtime mismatch."""
    assert not output.exists(), "Keep existing verification evidence"
    output.mkdir(parents=True)
    tasks = [json.loads(line) for line in (source / "index.jsonl").read_text().splitlines()]
    semaphore, stop = asyncio.Semaphore(4), asyncio.Event()

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            folder = (output / task["task"]).resolve()
            folder.mkdir()
            try:
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.verify_codex_atg",
                        "--worker", "--source", str((source / task["directory"]).resolve()), "--output", str(folder), cwd=ROOT,
                        stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(folder / "session"),
                             "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                assert child.returncode == 0 and (folder / "result.json").exists(), str(folder)
                print(json.dumps(json.loads((folder / "result.json").read_text())), flush=True)
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(t) for t in tasks), return_exceptions=True)
    failures = [str(result) for result in results if isinstance(result, BaseException)]
    assert not failures, failures
    rows = [json.loads(p.read_text()) for p in output.glob('*/result.json')]
    assert len(rows) == 142 and sum(r['tool_calls'] for r in rows) == 928
    assert sum(r['business_passed'] for r in rows) == 136
    write(output / "summary.json", {"tasks": len(rows), "tool_calls": 928, "all_outputs_and_final_states_match": True,
        "business_passed": 136, "original_failures_preserved": 6, "model_calls": 0, "cloud_invocations": 0,
        "waits_skipped_for_validation": True, "executor": "atsuite.invoker.run_node",
        "verifier_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    asyncio.run(worker(args.source, args.output) if args.worker else verify(args.source, args.output))
