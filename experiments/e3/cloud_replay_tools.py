"""Real upstream tools for the sealed Codex cloud replay; no model calls."""

import asyncio
import functools
import hashlib
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

import jsonschema

from atsuite_sdk.abstract import registry
from atsuite_sdk.state import get_state_runtime, register_state_object

PAYLOAD = Path(os.environ.get("E3_REPLAY_PAYLOAD", "/app/replay"))
WORKLOAD = os.environ["E3_REPLAY_WORKLOAD"]
TASKS = json.loads((PAYLOAD / "tasks.json").read_text())
RECIPES = json.loads((PAYLOAD / "scientific-recipes.json").read_text()) if (PAYLOAD / "scientific-recipes.json").exists() else {}
_INPUT_LOCK = threading.Lock()


def _problem(filename: str) -> float:
    """Restore large synthetic immutable inputs exactly, independently of Session state."""
    path = PAYLOAD / "scientific" / filename
    if path.exists():
        return 0.0
    recipe = RECIPES[filename]
    import numpy as np
    started = time.perf_counter()
    with _INPUT_LOCK:
        if not path.exists():
            rng = np.random.default_rng(recipe["seed"])
            size = recipe["size"]
            a = rng.normal(size=(size, size)) / np.sqrt(size) + 2 * np.eye(size)
            b = rng.normal(size=(size, recipe["responses"]))
            for name, value in [("A", a), ("B", b)]:
                if hashlib.sha256(value.tobytes()).hexdigest() != recipe[name + "_sha256"]:
                    raise ValueError("Regenerated immutable input changed: " + filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, A=a, B=b)
            temporary.replace(path)
    return time.perf_counter() - started


def _canonical(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _filesystem() -> None:
    from contextlib import AsyncExitStack
    from fastmcp import Client
    from fastmcp.client.transports import NodeStdioTransport

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    async def connect():
        stack = AsyncExitStack()
        script = PAYLOAD / "filesystem-server/node_modules/@modelcontextprotocol/server-filesystem/dist/index.js"
        client = await stack.enter_async_context(Client(NodeStdioTransport(script, args=[str(get_state_runtime().root)])))
        return stack, client, await client.list_tools()

    stack, client, definitions = asyncio.run_coroutine_threadsafe(connect(), loop).result(60)
    mutators = {"write_file", "edit_file", "create_directory", "move_file"}
    for definition in definitions:
        def wrap(name):
            def invoke(**args):
                uid = args.pop("uid", None)
                root = get_state_runtime().session_dir(uid).resolve()

                def bind(value):
                    if isinstance(value, list):
                        return [bind(v) for v in value]
                    if not isinstance(value, str) or not (value == "${WORKSPACE}" or value.startswith("${WORKSPACE}/")):
                        raise ValueError("Access denied - path outside allowed directories: "
                                         + str(value) + " not in ${WORKSPACE}")
                    path = (root / value.removeprefix("${WORKSPACE}").lstrip("/")).resolve()
                    if not path.is_relative_to(root):
                        raise ValueError("Workspace traversal")
                    return str(path)

                for key in {"path", "paths", "source", "destination"} & args.keys():
                    args[key] = bind(args[key])
                try:
                    response = asyncio.run_coroutine_threadsafe(client.call_tool(name, args), loop).result(240)
                except Exception as exc:
                    raise ValueError(str(exc).replace(str(root), "${WORKSPACE}")) from exc
                if any(c.type != "text" for c in response.content):
                    raise ValueError("This text-filesystem replay requires text tool responses")
                result = "\n".join(c.text for c in response.content if c.type == "text")
                if name == "list_allowed_directories":
                    return "Allowed directories:\n${WORKSPACE}"
                return result.replace(str(root), "${WORKSPACE}")
            return invoke

        tool = registry.tool(definition.name, access="rw" if definition.name in mutators else "r",
                             domain="filesystem")(wrap(definition.name))
        tool.parameters_schema = definition.inputSchema


def _retail():
    sys.path.insert(0, str(PAYLOAD / "deps"))
    os.environ["TAU2_DATA_DIR"] = str(PAYLOAD / "tau-data")
    package = types.ModuleType("tau2")
    package.__path__ = [str(PAYLOAD / "tau2")]
    sys.modules["tau2"] = package
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools

    class Database:
        def __init__(self):
            self.db = RetailDB.load(str(PAYLOAD / "retail-db.json")).model_dump(mode="json")

    state = register_state_object("retail_database", Database(), session_scoped=True)
    prototype = RetailTools(RetailDB.model_validate(state.db))
    for name, function in prototype.tools.items():
        def wrap(tool_name, function):
            @functools.wraps(function)
            def invoke(**args):
                args.pop("uid", None)
                toolkit = prototype if get_state_runtime().runtime == "mcp" else RetailTools(RetailDB.model_validate(state.db))
                try:
                    result = toolkit.tools[tool_name](**args)
                    return result.model_dump(mode="json") if hasattr(result, "model_dump") else result
                finally:
                    state.db = toolkit.db.model_dump(mode="json")
            return invoke

        access = "rw" if getattr(function, "__mutates_state__", False) else "r"
        if name in {"calculate", "transfer_to_human_agents"}:
            access = "stateless"
        tool = registry.tool(name, access=access, domain="retail")(wrap(name, function))
        tool.parameters_schema = prototype.get_tools()[name].openai_schema["function"]["parameters"]
    return state


if WORKLOAD == "Filesystem":
    _filesystem()
elif WORKLOAD in {"BabyAI","AgentBenchDB"}:
    import cloud_v5_extra
    cloud_v5_extra.register(WORKLOAD)
elif WORKLOAD == "Retail":
    retail_state = _retail()
elif WORKLOAD == "ScientificComputation":
    os.environ["ATSUITE_SCIENTIFIC_PROBLEMS"] = str(PAYLOAD / "scientific")
    import cloud_scientific as scientific
else:
    raise ValueError("Unknown replay workload")

TOOLS = dict(registry.functions)
registry.functions.clear()


@registry.tool(access="rw")
def replay_initialize(task: str, uid: str | None = None) -> dict:
    """Seed one isolated request before replay, never on ordinary calls."""
    spec = TASKS[task]
    if spec["workload"] != WORKLOAD:
        raise ValueError("Task belongs to another workload")
    root = get_state_runtime().session_dir(uid)
    if spec.get("expansion"):
        from cloud_v5_extra import initialize
        initialize(spec,root,PAYLOAD,uid)
    elif WORKLOAD == "Filesystem":
        import shutil
        shutil.copytree(PAYLOAD / "filesystem" / spec["task"] / "inputs", root, dirs_exist_ok=True)
    prepared_s = _problem(Path(spec["initial_state"]["file"]).name) if WORKLOAD == "ScientificComputation" else 0.0
    return {"initialized": True, "task": task, "immutable_input_preparation_s": prepared_s}


@registry.tool()
def replay_tool(name: str, arguments: dict, uid: str | None = None) -> dict:
    """Use identical schema validation and error receipts on both transports."""
    tool = TOOLS[name]
    args = {k: v for k, v in arguments.items() if k != "uid"}
    runtime = get_state_runtime()
    prepared_s = 0.0
    if name == "scicom_load_tensor":
        problem = args.get("problem", "")
        filename = next((f for f in RECIPES if Path(f).stem == problem), None)
        if filename:
            prepared_s = _problem(filename)
    try:
        jsonschema.validate(args, tool.parameters_schema)
    except jsonschema.ValidationError as exc:
        return {"status": "error", "error": str(exc), "result": None, "state_sync": {},
                "logical_state": {"complete": True, "accesses": [], "tool_executed": False}}
    try:
        result = tool.execute_from_dict({**args, "uid": uid})
        return {"status": "ok", "result": result, "error": "",
                "state_sync": runtime.get_sync_metrics(), "logical_state": runtime.get_logical_state(),
                "immutable_input_preparation_s": prepared_s}
    except Exception as exc:
        return {"status": "error", "result": None, "error": str(exc),
                "state_sync": runtime.get_sync_metrics(), "logical_state": runtime.get_logical_state()}


@registry.tool(access="r")
def replay_verify(task: str, uid: str | None = None) -> dict:
    """Read final state separately from timed replay calls."""
    spec = TASKS[task]
    if spec["workload"] != WORKLOAD:
        raise ValueError("Task belongs to another workload")
    if spec.get("expansion") and WORKLOAD != "ScientificComputation":
        from cloud_v5_extra import verify
        return verify(spec,get_state_runtime().session_dir(uid))
    if WORKLOAD == "Filesystem":
        actual = _files(get_state_runtime().session_dir(uid))
        return {"ok": actual == spec["expected_final_state"]["files"], "files": actual}
    if WORKLOAD == "Retail":
        actual = _canonical(retail_state.db)
        return {"ok": actual == spec["expected_final_state"]["sha256"], "sha256": actual}
    import numpy as np
    tensors = scientific.tensor_workspace
    problem = PAYLOAD / "scientific" / Path(spec["initial_state"]["file"]).name
    _problem(problem.name)
    if problem.suffix == ".json":
        inputs = json.loads(problem.read_text())
    else:
        inputs = np.load(problem, allow_pickle=False)
    a, b = np.asarray(inputs["A"]), np.asarray(inputs["B"])
    candidates = [spec.get("solution_tensor"), spec.get("validation", {}).get("solution_tensor"),
                  spec.get("grading_review", {}).get("solution_tensor"), "X", "x", "solution"]
    for name in dict.fromkeys(n for n in candidates if n):
        if tensors.has(name):
            x = tensors.load(name)
            residual = float(np.linalg.norm(a @ x - b) / max(np.linalg.norm(b), 1e-30))
            with np.load(PAYLOAD / "solutions" / (task + ".npz"), allow_pickle=False) as saved:
                expected = saved["solution"]
            return {"ok": bool(np.allclose(x, expected, rtol=1e-7, atol=1e-9)),
                    "relative_residual": residual, "solution_tensor": name, "tensors": tensors.names()}
    return {"ok": False, "reason": "No captured solution tensor", "tensors": tensors.names()}
