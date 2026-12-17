"""Paired native-harness pilot with one API timing boundary and resident SDK state."""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import traceback
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from experiments.e3.capture_model import write
from experiments.e3.omp_api_timing import TimingProxy
from experiments.e3.pilot_tools import register_tools
from experiments.e3.plot_state_vs_llm import state_totals
from experiments.e3.workload_pilot import (
    OUTPUT as PILOT,
    PilotTools,
    retail_guidelines,
    validate_retail,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/e3-factorial-selection"
HARNESSES = ["langgraph", "openai_agents", "omp"]
MODELS = ["qwen/qwen3.6-35b-a3b", "qwen/qwen3.5-397b-a17b", "deepseek/deepseek-v4-pro"]
SYSTEM = (
    "Complete the task using only the supplied tools and their real results. State persists in this MCP "
    "session. Never supply uid or snapshot arguments. Correct tool errors before proceeding. "
    "Do not access benchmark scoring code or invent results."
)


def model_config(name: str) -> dict:
    """Pin one provider and the same thinking policy across the three MoE capacity tiers."""
    extra = {"provider": {"only": ["deepinfra"], "allow_fallbacks": False},
             "parallel_tool_calls": False, "reasoning": {"enabled": True}}
    return {"name": name, "base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY",
            "seed": 17, "temperature": 0, "top_p": 1, "max_tokens": 8192, "retries": 1,
            "extra_body": extra, "context_window": 40960, "omp_version": "18.17.0",
            "session_timeout_s": 900, "system_prompt": SYSTEM}


def user_message(decision: dict) -> dict:
    """Accept the simulator's equivalent flat JSON message without changing its text."""
    if set(decision) == {"message"} and isinstance(decision["message"], str):
        return {"answer": decision}
    if (set(decision) == {"answer"} and isinstance(decision["answer"], dict)
            and set(decision["answer"]) == {"message"} and isinstance(decision["answer"]["message"], str)):
        return decision
    raise ValueError("Simulator must return one string message")


def prepare() -> None:
    """Freeze six tasks and all 54 conditions before full task measurements."""
    if (OUTPUT / "plan.json").exists():
        raise FileExistsError("Keep the existing predeclared plan")
    from experiments.e3.stateful import prepare_scientific

    scientific = prepare_scientific(OUTPUT / "scientific", [1024])
    reference = ROOT / "results/e3-three-workloads/runtime-manifests/ScientificComputation.json"
    light = next(t for t in json.loads(reference.read_text())["tasks"] if "normal-32-4" in t["task_id"])
    light_source = Path(light["verification"]["input_npz"])
    light_input = OUTPUT / "scientific/inputs" / light_source.name
    shutil.copyfile(light_source, light_input)
    light["verification"]["input_npz"] = str(light_input)
    tasks = [{"id": "scientific-small", "workload": "ScientificComputation", "definition": light},
             {"id": "scientific-1024", "workload": "ScientificComputation", "definition":
              next(t for t in scientific["tasks"] if t["problem"]["seed"] == 1103)}]
    old = json.loads((PILOT / "plan.json").read_text())
    tasks += [t for t in old["tasks"] if t["id"] in {"retail-0", "retail-2"}]
    for name in ("duplicates_searching", "file_merging"):
        source = OUTPUT / "mcpmark/tasks/filesystem/standard/file_context" / name
        tasks.append({"id": "filesystem-" + name, "workload": "Filesystem",
                      "prompt": (source / "description.md").read_text(), "verify": str(source / "verify.py")})
    cells = [{"id": f"{h}-{m}-{t['id']}", "harness": h, "model": MODELS[m], "task": t["id"]}
             for h in HARNESSES for m in range(3) for t in tasks]
    random.Random(17).shuffle(cells)
    for identity in ("omp-0-retail-2", "langgraph-0-scientific-small"):
        regression = next(c for c in cells if c["id"] == identity)
        cells.remove(regression)
        cells.insert(0, regression)
    files = [Path(__file__), ROOT / "experiments/e3/omp_api_timing.py", ROOT / "experiments/e3/omp_capture.py",
             ROOT / "experiments/e3/pilot_tools.py", ROOT / "experiments/e3/workload_pilot.py",
             ROOT / "atsuite_sdk/state.py", ROOT / "atsuite_sdk/abstract.py", PILOT / "plan.json",
             OUTPUT / "file_context.zip", OUTPUT / "filesystem-server/package-lock.json"]
    files += list((OUTPUT / "fixtures/file_context").rglob("*"))
    files += list((OUTPUT / "scientific/inputs").glob("*"))
    files += [reference, light_source]
    files += list((ROOT / "benchmarks/ScientificComputation/nodes/tensor_workspace").glob("*.py"))
    files += list((PILOT / "sources/tau2-bench/src/tau2/domains/retail").glob("*.py"))
    files += list((PILOT / "sources/tau2-bench/data/tau2/domains/retail").glob("*"))
    files.append(OUTPUT / "guarded_retries.py")
    for t in tasks:
        if "verify" in t:
            files += [Path(t["verify"]), Path(t["verify"]).with_name("description.md")]
    user_model = {**old["retail_user_model"], "thinking": "disabled", "max_tokens": 2048}
    plan = {"tasks": tasks, "cells": cells, "harnesses": HARNESSES, "models": [model_config(n) for n in MODELS],
            "retail_user_model": user_model,
            "order": "Native LangGraph tool-call and native Retail conversation regressions first, "
                     "then fixed-seed randomized remaining conditions",
            "harness_implementations": {"langgraph": "langgraph.prebuilt.create_react_agent v2 + ChatOpenAI",
                                        "openai_agents": "Agent + Runner + OpenAIChatCompletionsModel",
                                        "omp": "native OMP CLI with resumed native customer turns"},
            "customer_dialogue": "All harnesses forward ordinary assistant messages to the same customer simulator "
                                 "and continue their native conversation until the customer stops; speak_to_user "
                                 "also remains available. Maximum ten external customer turns; shared resident backend uid.",
            "D": "Sum of every upstream API attempt from request start through full response EOF; includes "
                 "errors and retries, excludes backoff, tools, user simulation; overlap counted per attempt. "
                 "D_wall separately records union of API intervals.",
            "S": "Cumulative SDK logical object/session-file reads and writes; repeated accesses count; "
                 "not physical memory traffic or actual MCP storage synchronization.",
            "sample": "Two predeclared tasks per workload and one initial attempt per condition. One guarded "
                      "initialization/transport retry is allowed only before any business tool or state access; "
                      "all attempts retained, no business-score retries. 54 logical cases provide compatibility/selection "
                      "evidence, not distribution estimates. The sealed guarded_retries.py permits one surplus customer "
                      "JSON closing brace to be removed without changing message text; candidate responses are never repaired.",
            "runtime": "Fresh process per observation; resident local MCP Session, no FaaS restore/save. "
                       "SDK tools serialized to keep mutations and state snapshots consistent.",
            "scientific": "Existing numerical tools and retained SVD factors. One unmodified original e3 "
                          "light problem (33x33, five RHS), plus a 1024x1024 full-rank problem with 16 RHS. "
                          "Covers both low/high state scales; the large pilot input is smaller than the "
                          "historical 2560/3072 matrices. This is not a rerun of all 71 historical inputs.",
            "retail": "Official tau2 tasks/tools/policy and fixed DeepSeek user simulator; strict DB validation, "
                      "not full official dialogue score. User simulation excluded from D. Equivalent simulator "
                      "JSON {message:text} normalized to {answer:{message:text}} with unchanged text and raw trace.",
            "filesystem": "Unmodified MCPMark tasks, fixture and verification; official filesystem MCP server "
                          "2025.12.18 as pinned by MCPMark, bridged through SDK observation.",
            "model_sizes": {MODELS[0]: {"total_B": 35, "active_B": 3, "dense": False},
                            MODELS[1]: {"total_B": 397, "active_B": 17, "dense": False},
                            MODELS[2]: {"total_B": 1600, "active_B": 49, "dense": False}},
            "versions": {p: importlib.metadata.version(p) for p in ("langgraph", "langchain-openai", "langchain-core", "openai-agents", "fastmcp", "openai")},
            "mcpmark_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OUTPUT / "mcpmark", text=True).strip(),
            "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}}
    write(OUTPUT / "plan.json", plan)
    write(OUTPUT / "seal.json", {"plan_sha256": hashlib.sha256((OUTPUT / "plan.json").read_bytes()).hexdigest()})
    print(json.dumps({"tasks": len(tasks), "observations": len(cells)}))


def load_plan() -> dict:
    """Reject source, task, fixture or plan changes after predeclaration."""
    path = OUTPUT / "plan.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == json.loads((OUTPUT / "seal.json").read_text())["plan_sha256"]
    plan = json.loads(path.read_text())
    for name, checksum in plan["files"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != checksum:
            raise ValueError("Sealed source/input changed: " + name)
    return plan


async def filesystem_tools(stack: AsyncExitStack, workspace: Path) -> tuple[list[dict], dict]:
    """Bridge the upstream MCP server to the SDK without changing its tool implementation."""
    from fastmcp import Client
    from fastmcp.client.transports import NodeStdioTransport
    from atsuite_sdk.abstract import registry

    script = OUTPUT / "filesystem-server/node_modules/@modelcontextprotocol/server-filesystem/dist/index.js"
    client = await stack.enter_async_context(Client(NodeStdioTransport(script, args=[str(workspace)])))
    loop = asyncio.get_running_loop()
    definitions, access = [], {}
    mutators = {"write_file", "edit_file", "create_directory", "move_file"}
    for definition in await client.list_tools():
        name = definition.name

        def wrap(tool_name):
            def invoke(**args):
                result = asyncio.run_coroutine_threadsafe(client.call_tool(tool_name, args), loop).result(timeout=240)
                if any(c.type != "text" for c in result.content):
                    raise ValueError("This text-filesystem pilot requires text tool responses")
                return "\n".join(c.text for c in result.content if c.type == "text")
            return invoke

        access[name] = "rw" if name in mutators else "r"
        tool = registry.tool(name, access=access[name])(wrap(name))
        tool.parameters_schema = {**definition.inputSchema, "properties": {
            **definition.inputSchema.get("properties", {}), "uid": {"type": ["string", "null"]}}}
        definitions.append({"name": name, "description": definition.description or name,
                            "parameters": definition.inputSchema})
    return definitions, access


async def native(harness: str, config: dict, definitions: list[dict], access: dict,
                 tools: PilotTools, recorder, prompt: str, system: str, output: Path) -> tuple[dict, dict]:
    """Use real LangGraph and Agents SDK loops; both call the same observed backend."""
    from openai import AsyncOpenAI

    proxy = TimingProxy(output, config["base_url"], config["name"], require_stream=False)
    clean, answer = False, {}
    try:
        if harness == "langgraph":
            import httpx
            from langchain_core.tools import StructuredTool
            from langchain_openai import ChatOpenAI
            from langgraph.prebuilt import create_react_agent
            from atsuite.tracing.core import json_value

            functions = []
            for definition in definitions:
                def wrap(name):
                    async def invoke(**arguments):
                        result = await tools.call(name, arguments, uuid4().hex)
                        return result if isinstance(result, str) else json.dumps(result)
                    return invoke
                functions.append(StructuredTool.from_function(coroutine=wrap(definition["name"]),
                    name=definition["name"], description=definition["description"], args_schema=definition["parameters"]))
            async def record_response(response):
                await response.aread()
                with (output / "http-responses.jsonl").open("a") as stream:
                    stream.write(json.dumps({"status": response.status_code, "response": response.json()}) + "\n")
            async with httpx.AsyncClient(event_hooks={"response": [record_response]}, timeout=240) as http:
                model = ChatOpenAI(model=config["name"], api_key=os.environ[config["api_key_env"]],
                    base_url=proxy.base_url, temperature=0, top_p=1, max_tokens=config["max_tokens"],
                    max_retries=config["retries"], extra_body=config["extra_body"], http_async_client=http,
                    use_responses_api=False)
                graph = create_react_agent(model, functions, prompt=system)
                history = [{"role": "user", "content": prompt}]
                for _ in range(10):
                    result = await graph.ainvoke({"messages": history}, {"recursion_limit": 85})
                    answer = {"text": str(result["messages"][-1].content)}
                    write(output / "native-messages.json", json_value(result["messages"]))
                    (output / "answer.txt").write_text(answer["text"])
                    if tools.user_model is None or tools.user_stopped:
                        break
                    reply = await tools.speak(answer["text"])
                    if tools.user_stopped:
                        break
                    history = [*result["messages"], {"role": "user", "content": reply["message"]}]
                else:
                    raise RuntimeError("Customer dialogue turn budget exhausted")
                clean = True
        else:
            from agents import Agent, FunctionTool, ModelSettings, OpenAIChatCompletionsModel, Runner, RunConfig
            from agents import set_trace_processors
            import httpx
            from atsuite.tracing.core import json_value

            set_trace_processors([])
            functions = []
            for definition in definitions:
                def wrap(name):
                    async def invoke(ctx, arguments):
                        result = await tools.call(name, json.loads(arguments), uuid4().hex)
                        return result if isinstance(result, str) else json.dumps(result)
                    return invoke
                functions.append(FunctionTool(name=definition["name"], description=definition["description"],
                    params_json_schema=definition["parameters"], on_invoke_tool=wrap(definition["name"]),
                    strict_json_schema=False))
            async def record_response(response):
                await response.aread()
                with (output / "http-responses.jsonl").open("a") as stream:
                    stream.write(json.dumps({"status": response.status_code, "response": response.json()}) + "\n")
            async with httpx.AsyncClient(event_hooks={"response": [record_response]}, timeout=240) as http, \
                AsyncOpenAI(base_url=proxy.base_url, api_key=os.environ[config["api_key_env"]],
                            max_retries=config["retries"], timeout=240, http_client=http) as client:
                agent = Agent(name="SelectionPilot", instructions=system, tools=functions,
                    model=OpenAIChatCompletionsModel(config["name"], client),
                    model_settings=ModelSettings(temperature=0, top_p=1, max_tokens=config["max_tokens"],
                                                 parallel_tool_calls=False, extra_body=config["extra_body"]))
                history, responses, items = prompt, [], []
                for _ in range(10):
                    remaining = 40 - len(responses)
                    if remaining <= 0:
                        raise RuntimeError("Agent API turn budget exhausted")
                    result = await Runner.run(agent, history, max_turns=remaining,
                                              run_config=RunConfig(tracing_disabled=True))
                    responses.extend(result.raw_responses)
                    items.extend(item.to_input_item() for item in result.new_items)
                    write(output / "native-items.json", items)
                    write(output / "model-responses.json", json_value(responses))
                    (output / "answer.txt").write_text(str(result.final_output))
                    answer = {"text": str(result.final_output)}
                    if tools.user_model is None or tools.user_stopped:
                        break
                    reply = await tools.speak(answer["text"])
                    if tools.user_stopped:
                        break
                    history = [*result.to_input_list(), {"role": "user", "content": reply["message"]}]
                else:
                    raise RuntimeError("Customer dialogue turn budget exhausted")
                clean = True
    finally:
        timing = await asyncio.to_thread(proxy.finish, clean, 1)
    return answer, timing


async def omp_dialogue(identity: str, config: dict, output: Path, manifest: Path,
                       workload: str, prompt: str, tools: PilotTools) -> tuple[dict, dict]:
    """Resume native OMP conversations when an ordinary assistant message needs a customer reply."""
    from experiments.e3.omp_capture import run
    from experiments.e3.codex_api_timing import union_seconds

    output.mkdir(parents=True)
    rounds, resume_id, finished = [], None, False
    answer, timing = {}, {}
    try:
        for index in range(10):
            folder = output / "rounds" / f"{index:02d}"
            rounds.append(folder)
            result = await run(identity, config, folder, manifest=manifest, workload=workload,
                               uid=identity, prompt=prompt, resume_id=resume_id)
            if result["task_status"] != "agent_completed":
                raise RuntimeError(result["error"] or "OMP incomplete")
            answer = {"text": (folder / "answer.txt").read_text()}
            if tools.user_model is None or tools.user_stopped:
                finished = True
                break
            reply = await tools.speak(answer["text"])
            if tools.user_stopped:
                finished = True
                break
            resume_id, prompt = result["request_id"], reply["message"]
        else:
            raise RuntimeError("Customer dialogue turn budget exhausted")
    finally:
        calls, events, native_events, summaries = [], [], [], []
        for folder in rounds:
            if not (folder / "llm-api-summary.json").exists():
                continue
            summaries.append(json.loads((folder / "llm-api-summary.json").read_text()))
            calls.extend(json.loads(line) for line in (folder / "llm-api-calls.jsonl").read_text().splitlines())
            events.append((folder / "llm-api-events.jsonl").read_text())
            native_events.append((folder / "events.jsonl").read_text())
        complete = bool(summaries) and finished and all(s["complete"] for s in summaries)
        timed = bool(summaries) and len(summaries) == len(rounds) and all(s["attempt_timing_complete"] for s in summaries)
        total = sum(c["duration_s"] for c in calls) if timed else None
        timing = {"complete": complete, "attempt_timing_complete": timed,
                  "attempt_duration_sum_s": total, "generation_api_calls": len(calls),
                  "llm_api_total_s": total if complete else None,
                  "llm_api_wall_s": union_seconds([(c["started_ns"], c["ended_ns"]) for c in calls]) if complete else None,
                  "rounds": len(rounds), "boundary": "Sum of native resumed-conversation HTTP attempt lifetimes; "
                  "customer simulator excluded; same resident backend Session and uid across rounds"}
        write(output / "llm-api-summary.json", timing)
        (output / "llm-api-calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
        (output / "llm-api-events.jsonl").write_text("".join(events))
        (output / "events.jsonl").write_text("".join(native_events))
    return answer, timing


def parse_answer(text: str) -> dict:
    """Accept a native JSON answer with optional Markdown fences; never search arbitrary prose."""
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    answer = json.loads(text)
    if not isinstance(answer, dict):
        raise ValueError("Final answer must be an object")
    return answer


def solution_name(answer: dict, calls: list[dict]) -> str:
    """Grade stored numerical work even when a native final response includes prose."""
    if "text" in answer:
        try:
            answer = parse_answer(answer["text"])
        except ValueError:
            answer = {}
    if isinstance(answer.get("solution_tensor"), str):
        return answer["solution_tensor"]
    for call in reversed(calls):
        if call["tool_name"] == "scicom_solve_from_svd" and not call.get("error"):
            result = call["result"]
            result = json.loads(result) if isinstance(result, str) else result
            if result.get("isError") is False:
                return result["result"]["tensor_name"]
    raise ValueError("No reported or successfully stored solution")


async def worker(identity: str) -> None:
    """Run one predeclared condition in a fresh process and preserve failures."""
    plan = load_plan()
    cell = next(c for c in plan["cells"] if c["id"] == identity)
    task = next(t for t in plan["tasks"] if t["id"] == cell["task"])
    folder = OUTPUT / "capture" / identity
    if (folder / "started.json").exists():
        raise FileExistsError("Preserve this attempt; do not silently repeat it")
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "started.json", cell)
    os.environ.update(ATSUITE_RUNTIME="mcp", PROVIDER="", ATSUITE_SESSION_ROOT=str(folder / "session"))
    load_dotenv(ROOT / ".env")
    from atsuite_sdk.state import get_state_runtime
    from atsuite.tracing import TraceCollector
    from benchmarks.DataSciBench.langgraph_agent.trace_recorder import TraceRecorder

    runtime = get_state_runtime()
    if runtime.runtime != "mcp" or runtime.root != folder / "session":
        raise RuntimeError("Launch through run: SDK must initialize with this process's MCP Session environment")
    workspace = runtime.session_dir(identity)
    workspace.mkdir(parents=True, exist_ok=True)
    os.chdir(workspace)
    recorder = TraceRecorder(folder / "trace", identity, identity)
    collector = TraceCollector(identity, identity, folder / "trace")
    tools = PilotTools(recorder, collector)
    # State-changing toolkit methods and state snapshots share one serial backend contract.
    original_call, lock = tools.call, asyncio.Lock()
    async def call(name, arguments, key, wave=None):
        async with lock:
            return await original_call(name, arguments, key, wave)
    tools.call = call
    config = model_config(cell["model"])
    answer, timing, validation, error = {}, {}, {"ok": False}, None
    user_model, service, service_thread = None, None, None
    async with AsyncExitStack() as stack:
        try:
            if task["workload"] == "Retail":
                definitions, access, state = register_tools(PILOT, "Retail")
                from benchmarks.DataSciBench.langgraph_agent.model_client import create_model_client
                user_recorder = TraceRecorder(folder / "user-trace", identity, identity)
                user_model = create_model_client(user_recorder, plan["retail_user_model"])
                tools.user_model = user_model
                tools.user_messages = [{"role": "system", "content": retail_guidelines() +
                    '\nReturn only your next customer message as plain text.\n<scenario>\n' +
                    json.dumps(task["official_task"]["user_scenario"]) + "\n</scenario>"}]
                prompt = (await tools.speak("Hello! How can I help you today?"))["message"]
                definitions.append({"name": "speak_to_user", "description": "Speak to the customer and receive their reply.",
                    "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}})
                access["speak_to_user"] = "stateless"
                system = SYSTEM + "\n" + (PILOT / "sources/tau2-bench/data/tau2/domains/retail/policy.md").read_text()
                system += '\nUse speak_to_user for all dialogue. When the customer stops, give a brief final summary.'
            elif task["workload"] == "Filesystem":
                shutil.copytree(OUTPUT / "fixtures/file_context", workspace, dirs_exist_ok=True)
                definitions, access = await filesystem_tools(stack, workspace)
                prompt = task["prompt"] + "\nThe task directory is " + str(workspace)
                system = SYSTEM + '\nGive a brief final summary after completing all filesystem changes.'
            else:
                os.environ["ATSUITE_SCIENTIFIC_PROBLEMS"] = str(OUTPUT / "scientific/inputs")
                from experiments.e3.prepare import definitions as read_definitions
                from atsuite_sdk.abstract import registry
                definitions = [d for d in read_definitions(["benchmarks.ScientificComputation.nodes.tensor_workspace.implementation"])
                               if d["name"] in {"scicom_load_tensor", "scicom_svd_decompose", "scicom_solve_from_svd", "scicom_list_tensor_names"}]
                access = {d["name"]: registry.functions[d["name"]].access for d in definitions}
                prompt = task["definition"]["prompt"]
                system = SYSTEM + '\nReport the stored solution tensor name. Use summary_only=true for large operations.'
            for d in definitions:
                d["parameters"].get("properties", {}).pop("uid", None)
            write(folder / "public-task.json", {"prompt": prompt, "system": system, "tool_definitions": definitions})
            if cell["harness"] == "omp":
                from fastmcp import FastMCP
                from fastmcp.tools.tool import Tool, ToolResult
                import uvicorn
                loop = asyncio.get_running_loop()
                class ObservedTool(Tool):
                    async def run(self, arguments):
                        pending = asyncio.run_coroutine_threadsafe(tools.call(self.name, arguments, uuid4().hex), loop)
                        return ToolResult(await asyncio.wrap_future(pending))
                server = FastMCP("selection-pilot")
                for d in definitions:
                    server.add_tool(ObservedTool(name=d["name"], description=d["description"], parameters=d["parameters"]))
                import socket
                sock = socket.socket()
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
                service = uvicorn.Server(uvicorn.Config(server.http_app(path="/mcp"), log_level="error"))
                service_thread = threading.Thread(target=service.run, kwargs={"sockets": [sock]}, daemon=True)
                service_thread.start()
                while not service.started:
                    if not service_thread.is_alive():
                        raise RuntimeError("MCP service failed to start")
                    await asyncio.sleep(.05)
                manifest = folder / "task.json"
                write(manifest, {"tasks": [{"task_id": identity, "prompt": prompt, "tool_definitions": definitions}]})
                os.environ["OMP_BINARY"] = "/root/.local/bin/omp"
                answer, timing = await asyncio.wait_for(omp_dialogue(identity, {"model": {**config, "system_prompt": system},
                    "tool": {"endpoint": f"http://127.0.0.1:{port}"}}, folder / "omp", manifest,
                    task["workload"], prompt, tools), timeout=900)
            else:
                answer, timing = await asyncio.wait_for(native(cell["harness"], config, definitions, access,
                    tools, recorder, prompt, system, folder), timeout=900)
            if task["workload"] == "Retail":
                validation = validate_retail(task, state)
                validation["user_stopped"] = tools.user_stopped
            elif task["workload"] == "Filesystem":
                checked = await asyncio.to_thread(subprocess.run, [sys.executable, task["verify"]],
                    env={**os.environ, "FILESYSTEM_TEST_DIR": str(workspace)}, capture_output=True, text=True, timeout=60)
                (folder / "verification.log").write_text(checked.stdout + checked.stderr)
                validation = {"ok": checked.returncode == 0, "basis": "unmodified upstream MCPMark verify.py"}
            else:
                import numpy as np
                from benchmarks.ScientificComputation.nodes.tensor_workspace.implementation import tensor_workspace
                with runtime.execution("benchmarks.ScientificComputation.nodes.tensor_workspace.implementation", identity, "r"):
                    solution_tensor = solution_name(answer, tools.calls)
                    solution = tensor_workspace.load(solution_tensor)
                    names = tensor_workspace.names()
                with np.load(task["definition"]["verification"]["input_npz"]) as original:
                    a, b = original["A"], original["B"]
                residual = float(np.linalg.norm(a @ solution - b) / np.linalg.norm(b))
                validation = {"ok": residual < 1e-8 and len(names) >= 6, "relative_residual": residual,
                              "solution_tensor": solution_tensor, "stored_tensors": names,
                              "basis": "original-system residual and retained factor state; final JSON style not graded"}
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
            (folder / "error.log").write_text(traceback.format_exc())
        finally:
            if service:
                service.should_exit = True
                await asyncio.to_thread(service_thread.join, 10)
            if user_model:
                await user_model.aclose()
                user_recorder.finish({"status": "complete" if error is None else "failed"})
            collector.save()
            reads, writes = state_totals([a for c in tools.calls for a in c["logical_state"]["accesses"]])
            if not timing:
                path = folder / ("omp/llm-api-summary.json" if cell["harness"] == "omp" else "llm-api-summary.json")
                timing = json.loads(path.read_text()) if path.exists() else {}
            row = {**cell, "workload": task["workload"], "validation": validation, "error": error,
                   "D_api_s": timing.get("attempt_duration_sum_s"), "D_wall_s": timing.get("llm_api_wall_s"),
                   "D_complete": timing.get("attempt_timing_complete", False),
                   "S_total_bytes": reads + writes, "S_total_MiB": (reads + writes) / 2**20,
                   "S_read_bytes": reads, "S_write_bytes": writes, "tool_calls": len(tools.calls),
                   "tool_errors": sum(bool(c.get("error")) for c in tools.calls),
                   "api_calls": timing.get("generation_api_calls", 0), "api_complete": timing.get("complete", False),
                   "plan_sha256": hashlib.sha256((OUTPUT / "plan.json").read_bytes()).hexdigest()}
            write(folder / "answer.json", answer)
            write(folder / "result.json", row)
            recorder.finish({"status": "complete" if error is None else "failed", "validation": validation})
            print(json.dumps(row), flush=True)


async def run_all(limit: int | None) -> None:
    """Run paired conditions sequentially to avoid cross-request endpoint contention."""
    plan = load_plan()
    completed = 0
    for cell in plan["cells"]:
        folder = OUTPUT / "capture" / cell["id"]
        if (folder / "result.json").exists():
            continue
        if (folder / "started.json").exists():
            raise RuntimeError("Unfinished attempt; inspect it before proceeding: " + str(folder))
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "worker.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.factorial_selection",
                "worker", cell["id"], cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
                     "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(folder / "session")})
            await process.wait()
        if process.returncode != 0 or not (folder / "result.json").exists():
            raise RuntimeError("Worker failed; inspect: " + str(folder))
        row = json.loads((folder / "result.json").read_text())
        print(json.dumps({"finished": cell["id"], "ok": row["validation"]["ok"], "error": row["error"],
                          "D": row["D_api_s"], "S": row["S_total_MiB"]}), flush=True)
        completed += 1
        if limit and completed >= limit:
            break


def main() -> None:
    """Prepare or execute the sealed native-harness selection pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "worker", "run"])
    parser.add_argument("identity", nargs="?")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.identity))
    else:
        asyncio.run(run_all(args.limit))


if __name__ == "__main__":
    main()
