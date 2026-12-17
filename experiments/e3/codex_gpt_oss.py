"""Native Codex/GPT-OSS capture: gate the 213 cases on three scientific preflights."""

import argparse
import asyncio
import copy
import csv
import hashlib
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import traceback
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from experiments.e3.capture_model import write
from experiments.e3.factorial_selection import (
    PILOT, SYSTEM, PilotTools, filesystem_tools, register_tools, retail_guidelines,
    solution_name, validate_retail,
)
from experiments.e3.manifest import digest
from experiments.e3.filesystem_validation import validate_filesystem
from experiments.e3.omp_api_timing import TimingProxy
from experiments.e3.plot_state_vs_llm import state_totals

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.environ.get("E3_CODEX_OSS_OUTPUT", str(ROOT / "results/e3-codex-gpt-oss")))
MODEL = "openai/gpt-oss-20b"


def stage_input(source: Path, directory: Path) -> Path:
    """Keep immutable inputs inside the loader's allowed root without copying multi-GB data."""
    destination = directory / source.name
    os.link(source, destination)
    assert destination.resolve().parent == directory.resolve() and destination.samefile(source)
    return destination


def dimension(task: dict) -> int:
    """Read the declared matrix dimension from the original prompt."""
    match = re.search(r"A (?:is|has shape) (\d+) by", task["prompt"])
    if not match:
        raise ValueError("Missing declared matrix dimension")
    return int(match[1])


def prepare() -> None:
    """Seal original task inputs, the API deployment and the scientific launch gate."""
    if (OUTPUT / "plan.json").exists():
        raise FileExistsError("Keep the current sealed experiment")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results/e3-three-workloads/runtime-manifests/ScientificComputation.json"
    scientific = json.loads(source.read_text())["tasks"]
    small = next(t for t in scientific if "normal-32-4-seed-1001-request-01" == t["task_id"].removeprefix("scientificcomputation-"))
    medium = max((t for t in scientific if dimension(t) < 512), key=dimension)
    large = min((t for t in scientific if dimension(t) >= 512), key=dimension)
    tasks = [{"id": t["task_id"], "workload": "ScientificComputation", "definition": t} for t in scientific]
    manifests = [source]
    for domain in ("filesystem", "retail"):
        path = ROOT / f"results/e3-workload-71/{domain}/tasks.json"
        tasks.extend(json.loads(path.read_text())["tasks"])
        manifests.append(path)
    assert len(tasks) == len({t["id"] for t in tasks}) == 213
    linked = OUTPUT / "scientific/inputs"
    linked.mkdir(parents=True)
    assets = []
    for task in scientific:
        verification = task["verification"]
        original = Path(verification.get("input_npz") or task["readiness"]["inputs"]["files"][0].get("path", ""))
        if not original.is_file():
            filename = task["readiness"]["inputs"]["files"][0]["name"]
            original = ROOT / "results/e3-three-workloads/runtime-inputs/scientific" / filename
        assert original.is_file(), original
        declared = task["readiness"]["inputs"]["files"][0]
        assert digest(original) == declared["sha256"], original
        stage_input(original, linked)
        assets.append(original)
    shuffled = copy.deepcopy(tasks)
    random.Random(17).shuffle(shuffled)
    preflight = [small["task_id"], medium["task_id"], large["task_id"]]
    # First formal cases check both new domain integrations before a long numerical case.
    first = [next(t for t in tasks if t["id"] == i) for i in ("filesystem-001", "retail-0")]
    ordered = first + [t for t in shuffled if t["id"] not in {r["id"] for r in first}]
    sources = [Path(__file__), ROOT / "experiments/e3/codex_capture.py", ROOT / "experiments/e3/omp_api_timing.py",
               ROOT / "experiments/e3/factorial_selection.py", ROOT / "experiments/e3/pilot_tools.py",
               ROOT / "experiments/e3/workload_pilot.py", ROOT / "results/e3-factorial-selection/guarded_retries.py"]
    sources += list((ROOT / "benchmarks/ScientificComputation/nodes/tensor_workspace").glob("*.py"))
    user = json.loads((ROOT / "results/e3-factorial-selection/plan.json").read_text())["retail_user_model"]
    plan = {"tasks": ordered, "preflight": preflight, "model": MODEL, "provider": "groq", "reasoning": "low",
            "model_settings": {"provider": {"only": ["groq"], "allow_fallbacks": False},
                               "reasoning": {"effort": "low"}, "max_output_tokens": 8192,
                               "parallel_tool_calls": False, "temperature": 0, "top_p": 1, "store": False},
            "retail_user_model": user, "codex_version": subprocess.check_output(["codex", "--version"], text=True).strip(),
            "gate": "All three original scientific cases must pass independent solve/residual checks, finish native "
                    "Codex, call real tools, and retain complete per-response timing before the formal 213 start.",
            "attempts": "One task attempt; no business-score retries or validator-driven answer repair. "
                        "One native HTTP retry maximum; preserve all attempt timing. Stop on integration failure.",
            "D": "Upstream HTTP request through complete Responses SSE EOF, every retry included; customer "
                 "simulation/tools/backoff excluded. Each call records generation round and retry attempt.",
            "files": {str(p.resolve()): digest(p) for p in sources + manifests + assets}}
    # Reuse the input collection's pinned fixture and toolkit hashes without changing it.
    cohort = json.loads((ROOT / "results/e3-workload-71/provenance.json").read_text())
    plan["files"].update(cohort["files"])
    write(OUTPUT / "plan.json", plan)
    write(OUTPUT / "seal.json", {"plan_sha256": digest(OUTPUT / "plan.json")})
    print(json.dumps({"cases": 213, "preflight": [(t["task_id"], dimension(t)) for t in (small, medium, large)]}))


def load_plan(identity: str | None = None) -> dict:
    """Reject modified source, task inputs and deployment settings before inference."""
    assert digest(OUTPUT / "plan.json") == json.loads((OUTPUT / "seal.json").read_text())["plan_sha256"]
    plan = json.loads((OUTPUT / "plan.json").read_text())
    scientific_inputs = {p.name: p for p in (OUTPUT / "scientific/inputs").glob("*")}
    for name, checksum in plan["files"].items():
        staged = scientific_inputs.get(Path(name).name)
        if staged is not None:
            if identity is not None and staged.stem != identity:
                continue
            assert staged.resolve().parent == (OUTPUT / "scientific/inputs").resolve() and staged.samefile(name)
        if digest(Path(name)) != checksum:
            raise ValueError("Sealed source/input changed: " + name)
    return plan


async def native_codex(folder: Path, identity: str, definitions: list[dict], prompt: str,
                       system: str, tools: PilotTools, endpoint: str, plan: dict) -> dict:
    """Keep the native Codex loop and protocol; relay only pins routing and records durations."""
    from experiments.e3.codex_capture import run

    api = folder / "api"
    api.mkdir()
    proxy = TimingProxy(api, "https://openrouter.ai/api/v1", MODEL, api_path="responses",
                        request_overrides=plan["model_settings"], flat_tool_namespaces=True)
    prefix = "model_providers.e3."
    overrides = {"model_provider": '"e3"', prefix + "name": '"E3 OpenRouter"',
                 prefix + "base_url": json.dumps(proxy.base_url), prefix + "env_key": '"OPENROUTER_API_KEY"',
                 prefix + "wire_api": '"responses"', prefix + "requires_openai_auth": "false",
                 prefix + "supports_websockets": "false", prefix + "request_max_retries": "1",
                 prefix + "stream_max_retries": "0", "model_context_window": "131072",
                 "model_auto_compact_token_limit": "110000"}
    config = {"model": {"name": MODEL, "codex_overrides": overrides},
              "tool": {"endpoint": endpoint}, "session_timeout_s": 900}
    manifest = folder / "public-task.json"
    write(manifest, {"tasks": [{"task_id": identity, "prompt": prompt, "tool_definitions": definitions}]})
    workload = next(task["workload"] for task in plan["tasks"] if task["id"] == identity)
    resume, clean, result = None, False, {}
    try:
        for number in range(10):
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
        expected = sum(c.get("response_metadata", {}).get("status") == "completed" for c in proxy.calls)
        await asyncio.to_thread(proxy.finish, clean, expected)


async def worker(identity: str, phase: str) -> None:
    """Use one fresh resident MCP backend, unchanged tools, and independent business checks."""
    plan = load_plan(identity)
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    folder = OUTPUT / phase / identity
    if (folder / "started.json").exists():
        raise FileExistsError("Inspect the existing attempt before any repeat")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "codex-home").mkdir(exist_ok=True)
    write(folder / "started.json", {"id": identity, "phase": phase})
    load_dotenv(ROOT / ".env")
    from atsuite_sdk.state import get_state_runtime
    from atsuite.tracing import TraceCollector
    from benchmarks.DataSciBench.langgraph_agent.trace_recorder import TraceRecorder
    runtime = get_state_runtime()
    assert runtime.runtime == "mcp" and runtime.root == folder / "session"
    workspace = runtime.session_dir(identity)
    workspace.mkdir(parents=True, exist_ok=True)
    os.chdir(workspace)
    recorder = TraceRecorder(folder / "trace", identity, identity)
    collector = TraceCollector(identity, identity, folder / "trace")
    tools = PilotTools(recorder, collector)
    original, lock = tools.call, asyncio.Lock()
    async def call(name, args, key, wave=None):
        async with lock:
            return await original(name, args, key, wave)
    tools.call = call
    service, thread, user, user_recorder, state = None, None, None, None, None
    validation, error, answer = {"ok": False}, None, {}
    async with AsyncExitStack() as stack:
        try:
            system = SYSTEM + "\nUse only the benchmark MCP tools. Never supply uid."
            if task["workload"] == "Filesystem":
                shutil.copytree(task["input_dir"], workspace, dirs_exist_ok=True)
                definitions, _ = await filesystem_tools(stack, workspace)
                prompt = task["prompt"] + "\nThe task directory is " + str(workspace)
            elif task["workload"] == "Retail":
                definitions, _, state = register_tools(PILOT, "Retail")
                from benchmarks.DataSciBench.langgraph_agent.model_client import create_model_client
                user_recorder = TraceRecorder(folder / "user-trace", identity, identity)
                user = create_model_client(user_recorder, plan["retail_user_model"])
                tools.user_model = user
                tools.user_messages = [{"role": "system", "content": retail_guidelines() +
                    '\nReturn only your next customer message as plain text.\n<scenario>\n' +
                    json.dumps(task["official_task"]["user_scenario"]) + "\n</scenario>"}]
                prompt = (await tools.speak("Hello! How can I help you today?"))["message"]
                definitions.append({"name": "speak_to_user", "description": "Speak to the customer and receive their reply.",
                    "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}})
                system += "\n" + (PILOT / "sources/tau2-bench/data/tau2/domains/retail/policy.md").read_text()
                system += "\nUse speak_to_user for dialogue until the customer stops."
            else:
                os.environ["ATSUITE_SCIENTIFIC_PROBLEMS"] = str(OUTPUT / "scientific/inputs")
                from benchmarks.ScientificComputation.nodes.tensor_workspace import implementation
                definitions = copy.deepcopy(task["definition"]["tool_definitions"])
                prompt = task["definition"]["prompt"]
                system += '\nUse summary_only=true for large operations. Return JSON {"solution_tensor":"stored name"}.'
            for d in definitions:
                d["parameters"].get("properties", {}).pop("uid", None)
                d["parameters"]["required"] = [k for k in d["parameters"].get("required", []) if k != "uid"]
            from fastmcp import FastMCP
            from fastmcp.tools.tool import Tool, ToolResult
            import uvicorn
            loop = asyncio.get_running_loop()
            class ObservedTool(Tool):
                async def run(self, arguments):
                    pending = asyncio.run_coroutine_threadsafe(tools.call(self.name, arguments, uuid4().hex), loop)
                    return ToolResult(await asyncio.wrap_future(pending))
            server = FastMCP("e3-codex")
            for d in definitions:
                server.add_tool(ObservedTool(name=d["name"], description=d["description"], parameters=d["parameters"]))
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            service = uvicorn.Server(uvicorn.Config(server.http_app(path="/mcp"), log_level="error"))
            thread = threading.Thread(target=service.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            while not service.started:
                if not thread.is_alive():
                    raise RuntimeError("MCP service failed")
                await asyncio.sleep(.05)
            answer = await native_codex(folder, identity, definitions, prompt, system, tools, f"http://127.0.0.1:{port}", plan)
            if task["workload"] == "Filesystem":
                validation = await asyncio.to_thread(validate_filesystem, task, workspace)
                (folder / "verification.log").write_text(validation.pop("log"))
            elif task["workload"] == "Retail":
                validation = validate_retail(task, state)
                validation["user_stopped"] = tools.user_stopped
            else:
                import numpy as np
                definition = task["definition"]
                verification = definition["verification"]
                if "input_npz" in verification:
                    with np.load(verification["input_npz"], allow_pickle=False) as data:
                        matrix, rhs = data["A"], data["B"]
                else:
                    matrix, rhs = np.asarray(verification["matrix"]), np.asarray(verification["rhs"])
                with runtime.execution("benchmarks.ScientificComputation.nodes.tensor_workspace.implementation", identity, "r"):
                    name = solution_name(answer, tools.calls)
                    actual = implementation.tensor_workspace.load(name)
                    names = implementation.tensor_workspace.names()
                reference = await asyncio.to_thread(np.linalg.solve, matrix, rhs)
                residual = float(np.linalg.norm(matrix @ actual - rhs) / np.linalg.norm(rhs))
                ok = actual.shape == reference.shape and np.allclose(actual, reference, rtol=1e-7, atol=1e-9)
                validation = {"ok": bool(ok and np.allclose(matrix @ actual, rhs, rtol=1e-7, atol=1e-9)),
                              "relative_residual": residual, "stored_tensors": names, "solution_tensor": name,
                              "basis": "independent numpy.linalg.solve and original-system residual; stored tensor readback"}
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
            (folder / "error.log").write_text(traceback.format_exc())
        finally:
            if service:
                service.should_exit = True
                await asyncio.to_thread(thread.join, 10)
            if user:
                await user.aclose()
                user_recorder.finish({"status": "complete" if error is None else "failed"})
            if state is not None:
                write(folder / "final-db.json", state.db)
            collector.save()
            timing_path = folder / "api/llm-api-summary.json"
            timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
            reads, writes = state_totals([a for c in tools.calls for a in c["logical_state"]["accesses"]])
            row = {"id": identity, "phase": phase, "harness": "codex", "model": MODEL, "workload": task["workload"],
                   "validation": validation, "error": error, "D_api_s": timing.get("attempt_duration_sum_s"),
                   "D_complete": timing.get("complete", False), "api_calls": timing.get("generation_api_calls", 0),
                   "D_attempt_timing_complete": timing.get("attempt_timing_complete", False),
                   "D_response_streams_complete": bool(timing.get("generation_api_calls")) and not timing.get("incomplete_response_streams"),
                   "S_total_MiB": (reads + writes) / 2**20, "S_read_bytes": reads, "S_write_bytes": writes,
                   "tool_calls": len(tools.calls), "plan_sha256": digest(OUTPUT / "plan.json")}
            write(folder / "answer.json", answer)
            write(folder / "result.json", row)
            recorder.finish({"status": "complete" if error is None else "failed", "validation": validation})
            print(json.dumps(row), flush=True)


async def batch(phase: str, limit: int | None, *, stop_on_failure: bool = True) -> None:
    """Serial resident sessions control memory use; complete each attempt before the next."""
    plan = load_plan()
    if phase == "formal":
        gate = [json.loads((OUTPUT / "preflight" / i / "result.json").read_text()) for i in plan["preflight"]]
        if not all(r["validation"]["ok"] and not r["error"] and r["D_complete"] and r["tool_calls"] for r in gate):
            raise RuntimeError("Scientific preflight gate did not pass; no formal inference authorized")
    identities = plan["preflight"] if phase == "preflight" else [t["id"] for t in plan["tasks"]]
    done = 0
    for identity in identities:
        folder = OUTPUT / phase / identity
        if (folder / "result.json").exists():
            continue
        if (folder / "started.json").exists():
            raise RuntimeError("Inspect interrupted attempt: " + str(folder))
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "worker.log").open("w") as log:
            child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.codex_gpt_oss",
                "worker", "--phase", phase, "--identity", identity, cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(folder / "session"),
                     "CODEX_HOME": str(folder / "codex-home"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
            await child.wait()
        if child.returncode or not (folder / "result.json").exists():
            raise RuntimeError("Worker missing final receipt: " + str(folder))
        row = json.loads((folder / "result.json").read_text())
        print(json.dumps(row), flush=True)
        if stop_on_failure and (row["error"] or not row["D_complete"] or (phase == "preflight" and not row["validation"]["ok"])):
            raise RuntimeError("Capture/compatibility gate failed; preserve this attempt and inspect before spending further")
        done += 1
        if limit and done >= limit:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "worker"])
    parser.add_argument("--phase", choices=["preflight", "formal"], default="preflight")
    parser.add_argument("--identity")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.identity, args.phase))
    else:
        asyncio.run(batch(args.phase, args.limit))
