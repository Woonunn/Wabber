"""Capture the frozen 213 tasks with official DSH and the official DeepSeek API."""

import argparse
import asyncio
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3 import capture_codex_deepseek as shared
from experiments.e3 import codex_gpt_oss, plot_codex_bailian
from experiments.e3.capture_model import write
from experiments.e3.convert_codex_traces import WORKSPACE, events
from experiments.e3.export_codex_deepseek import error_aware_atg
from experiments.e3.manifest import digest

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "traces/deepseek-harness/deepseek-v4.1-flash/three-workloads-213/2026-11-08"
INSTALL = Path("/root/.local/share/wabber/deepseek-harness")
DSH = INSTALL / "node_modules/.bin/dsh"
MODEL = "deepseek-v4.1-flash"
HARNESS = "deepseek-harness"


def prepare() -> None:
    """Reuse frozen tasks and validators, sealing the new harness and provider."""
    if OUTPUT.exists():
        raise FileExistsError("Preserve existing attempts: " + str(OUTPUT))
    source = ROOT / "traces/codex/deepseek-v4.1-flash/three-workloads-213/2026-11-08/raw/plan.json"
    assert digest(source) == json.loads(source.with_name("seal.json").read_text())["plan_sha256"]
    plan = json.loads(source.read_text())
    plan.update(harness=HARNESS, api_base_url="https://api.deepseek.com/anthropic", api_key_env="DEEPSEEK_API_KEY",
                api_model="deepseek-flash", concurrency=8, scientific_concurrency=2,
                harness_version="0.2.2-rc.1", harness_profile="sdk-minimal with benchmark MCP tools only",
                model_settings={"thinking": "enabled", "reasoning_effort": "high", "max_tokens": 8192},
                attempt_policy="One original task attempt; no score retries or verifier feedback. No candidate HTTP retries. Stop dispatch on integration/observation failure; preserve business failures.")
    plan.pop("codex_version", None)
    paths = [Path(__file__), ROOT / "experiments/e3/deepseek_harness_timing.py",
             INSTALL / "package-lock.json"]
    paths += sorted((INSTALL / "node_modules/@deepseek-ai/dsh/lib").glob("*.js"))
    plan["files"].update({str(p): digest(p) for p in paths})
    assert Counter(t["workload"] for t in plan["tasks"]) == dict.fromkeys(
        ("Filesystem", "Retail", "ScientificComputation"), 71)
    for name, expected in plan["files"].items():
        assert digest(Path(name)) == expected, name
    staged = OUTPUT / "raw/scientific/inputs"
    staged.mkdir(parents=True)
    for path in (ROOT / "traces/datasets/scientific-71/inputs").iterdir():
        codex_gpt_oss.stage_input(path, staged)
    write(OUTPUT / "raw/plan.json", plan)
    write(OUTPUT / "raw/seal.json", {"plan_sha256": digest(OUTPUT / "raw/plan.json")})
    snapshots = OUTPUT / "producer-source"
    snapshots.mkdir()
    for path in paths:
        shutil.copyfile(path, snapshots / path.name)
    write(OUTPUT / "manifest.json", {"schema_version": 1, "harness": HARNESS, "model": MODEL,
        "dataset": plan["dataset_revision"], "capture_status": "prepared", "harness_version": plan["harness_version"],
        "api_provider": "DeepSeek official platform", "api_base_url": plan["api_base_url"], "api_model": plan["api_model"],
        "workloads": dict.fromkeys(("Filesystem", "Retail", "ScientificComputation"), 71),
        "raw_directory": "raw", "captures_directory": "captures", "attempt_index": "attempts.jsonl",
        "contains_retries": False, "concurrency": 8, "scientific_concurrency": 2,
        "tool_environment": plan["runtime"], "format": "atsuite-atg-v1-with-native-evidence"})
    (OUTPUT / "attempts.jsonl").write_text("")
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    catalog["runs"].append({"harness": HARNESS, "model": MODEL, "dataset": plan["dataset_revision"],
        "manifest": str((OUTPUT / "manifest.json").relative_to(ROOT / "traces")), "capture_status": "prepared", "tasks": 213})
    write(catalog_path, catalog)


def configure() -> None:
    """Reuse validators and artifact writers only; replace the native agent entry."""
    shared.OUTPUT = OUTPUT
    shared.export_case = export_case
    plot_codex_bailian.rpc_measurements = rpc_measurements


async def native_dsh(folder, identity, definitions, prompt, system, tools, endpoint, plan) -> dict:
    """Drive the official SDK profile over its documented JSON-RPC protocol."""
    api, home = folder / "api", folder / "dsh-home"
    api.mkdir()
    proxy = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.deepseek_harness_timing",
        str(api), cwd=ROOT, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    process, clean = None, False
    native = folder / "dsh"
    native.mkdir()
    log = (native / "events.jsonl").open("w")
    stderr = (native / "stderr.log").open("w")
    try:
        for _ in range(200):
            if (api / "ready.json").exists():
                break
            if proxy.returncode is not None:
                raise RuntimeError("Timing proxy exited")
            await asyncio.sleep(.05)
        else:
            raise TimeoutError("Timing proxy startup")
        base_url = json.loads((api / "ready.json").read_text())["base_url"]
        patch = [{"id": name, "disabled": True} for name in
                 ("tool-fs", "tool-working-directory", "persistent-bash", "persistent-pwsh", "mcp-resources")]
        patch += [{"id": "llm-deepseek", "config": {"apiKeyEnv": "DEEPSEEK_API_KEY", "baseURL": base_url,
            "thinking": "enabled", "reasoningEffort": "high", "maxTokens": 8192,
            "retryPolicy": {"mode": "normal", "maxRetries": 0}}},
            {"insert": [{"id": "benchmark-mcp", "name": "@deepseek-ai/dsh-mcp-client", "config": {
                "serverName": "benchmark", "transport": "streamable-http", "url": endpoint + "/mcp",
                "toolCallTimeoutMs": 300000, "failOnStartupError": True}}]}]
        # JSON is a YAML subset; no environment expressions or secrets enter this file.
        write(native / "patch.json", patch)
        write(folder / "public-task.json", {"tasks": [{"task_id": identity, "prompt": prompt,
                                                        "tool_definitions": definitions}]})
        process = await asyncio.create_subprocess_exec(str(DSH), "--profile", "sdk-minimal", "--patch",
            str(native / "patch.json"), cwd=Path.cwd(), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=stderr, limit=64 * 1024**2,
            env={**os.environ, "DSH_HOME": str(home), "DSH_SYSTEM_PROMPT": system})
        notifications, serial = [], 0

        async def request(method, params=None):
            nonlocal serial
            serial += 1
            packet = {"jsonrpc": "2.0", "id": serial, "method": method}
            if params is not None:
                packet["params"] = params
            process.stdin.write((json.dumps(packet) + "\n").encode())
            await process.stdin.drain()
            while True:
                line = await asyncio.wait_for(process.stdout.readline(), timeout=900)
                if not line:
                    raise RuntimeError("DSH stdio closed; see " + str(native / "stderr.log"))
                value = json.loads(line)
                log.write(json.dumps({"received_ns": time.time_ns(), "event": value}) + "\n")
                log.flush()
                if "method" in value:
                    notifications.append(value)
                    if "id" in value:
                        raise RuntimeError("Unexpected interactive DSH request")
                elif value.get("id") == serial:
                    if "error" in value:
                        raise RuntimeError("DSH RPC: " + json.dumps(value["error"]))
                    return value.get("result")

        initialized = await request("initialize", {"cwd": str(Path.cwd()), "provider": "deepseek-official",
            "model": "deepseek-flash", "reasoningEffort": "high", "maxTokens": 8192})
        write(native / "initialized.json", initialized)
        for number in range(10):
            offset = len(notifications)
            await request("session/prompt", {"sessionId": identity,
                "contentBlocks": [{"type": "text", "text": prompt}]})
            await request("session/wait", {"sessionId": identity})
            current = [n["params"]["event"] for n in notifications[offset:] if n["method"] == "session.event"]
            ends = [e["data"]["reason"] for e in current if e["type"] == "turn/end"]
            if not ends or ends[-1].get("kind") != "completed":
                raise RuntimeError("DSH incomplete turn: " + json.dumps(ends[-1:] or []))
            answers = [e["data"]["message"] for e in current if e["type"] == "assistant/message"]
            answer = "\n".join(b["text"] for b in answers[-1].get("content", []) if b["type"] == "text") if answers else ""
            (folder / "answer.txt").write_text(answer)
            if tools.user_model is None or tools.user_stopped:
                break
            reply = await tools.speak(answer)
            if tools.user_stopped:
                break
            prompt = reply["message"]
        else:
            raise RuntimeError("Customer dialogue turn budget exhausted")
        await request("shutdown")
        await asyncio.wait_for(process.wait(), 30)
        if process.returncode:
            raise RuntimeError("DSH exited unsuccessfully")
        clean = True
        return {"text": answer}
    finally:
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 15)
            except TimeoutError:
                process.kill()
                await process.wait()
        log.close()
        stderr.close()
        # The last message_stop may precede EOF; await the independent proxy's ledger.
        for _ in range(200):
            boundaries = events(api / "llm-api-events.jsonl") if (api / "llm-api-events.jsonl").exists() else []
            if sum(r["event"] == "start" for r in boundaries) == sum(r["event"] == "end" for r in boundaries):
                break
            await asyncio.sleep(.05)
        proxy.terminate()
        await proxy.wait()
        calls = events(api / "llm-api-calls.jsonl") if (api / "llm-api-calls.jsonl").exists() else []
        complete = bool(calls) and len(boundaries) == len(calls) * 2 and all(
            c["http_status"] == 200 and c["stream_complete"] for c in calls)
        write(api / "llm-api-summary.json", {"complete": clean and complete,
            "attempt_timing_complete": complete, "generation_api_calls": len(calls),
            "attempt_duration_sum_s": sum(c["duration_s"] for c in calls),
            "incomplete_response_streams": sum(not c["stream_complete"] for c in calls)})
        write(folder / "dialogue.json", {"messages": tools.user_messages if tools.user_model else []})


def session_events(folder: Path) -> list[dict]:
    """Read lossless native SDK notifications, including tool results."""
    return [r["event"]["params"]["event"] for r in events(folder / "dsh/events.jsonl")
            if r["event"].get("method") == "session.event"]


def rpc_measurements(folder: Path, task: dict) -> list[dict]:
    """Pair native tool-call/result events independently of backend observations."""
    starts, rows = {}, []
    for event in session_events(folder):
        data = event["data"]
        if event["type"] == "tool/call":
            starts[data["callId"]] = event
        elif event["type"] == "tool/result":
            message = data["message"]
            start = starts.pop(message["toolCallId"])
            rows.append({"task": task["id"], "workload": task["workload"], "item_id": message["toolCallId"],
                "tool": start["data"]["name"].removeprefix("mcp__benchmark__"),
                "started_ns": int(start["time"] * 1e6), "ended_ns": int(event["time"] * 1e6),
                "roundtrip_s": (event["time"] - start["time"]) / 1000, "complete": True,
                "status": "failed" if message.get("isError") else "completed"})
    assert not starts, "Unfinished native MCP calls"
    return rows


def decisions(folder: Path) -> list[dict]:
    """Join official wire content to exact native tool results by provider call id."""
    outputs = {e["data"]["message"]["toolCallId"]: e["data"]["message"]["content"]
               for e in session_events(folder) if e["type"] == "tool/result"}
    result = []
    for request in events(folder / "api/llm-api-calls.jsonl"):
        calls, messages = [], []
        for block in request["content"]:
            if block["type"] == "tool_use":
                calls.append({"call_id": block["id"], "name": block["name"].removeprefix("mcp__benchmark__"),
                    "args": block["input"], "released_ns": block["released_ns"],
                    "native_output": outputs.pop(block["id"])})
            else:
                messages.append(block)
        result.append({**request, "frozen_output": {"calls": calls, "messages": messages}})
    assert not outputs, "Native results missing from official API ledger"
    return result


def export_case(task: dict, plan: dict) -> dict:
    """Reuse the proven ATG builder with native DSH decisions and original state."""
    folder, target = OUTPUT / "raw/formal" / task["id"], OUTPUT / "captures" / task["id"]
    target.mkdir(parents=True, exist_ok=True)
    row = json.loads((folder / "probe-result.json").read_text())
    requests = decisions(folder)
    records = events(folder / "trace/events.jsonl")
    tools = [r for r in records if r["kind"] == "tool"]
    clocks = [r for r in records if r["kind"] == "tool_timing"]
    customers = [copy.deepcopy(r) for r in records if r["kind"] == "customer_timing"]
    dialogue = [r for r in records if r["kind"] == "user_dialogue"]
    messages = iter(dialogue)
    customer_calls = [c for r in requests for c in r["frozen_output"]["calls"] if c["name"] == "speak_to_user"]
    for clock in customers:
        if clock.get("model_invoked", True):
            clock["dialogue"] = next(messages)
        else:
            matches = [c for c, outer in zip(customer_calls, [c for c in clocks if c["category"] == "customer_simulation"])
                if outer["started_ns"] <= clock["started_ns"] <= clock["ended_ns"] <= outer["ended_ns"]]
            assert len(matches) == 1 and "###STOP###" in json.dumps(matches[0]["native_output"])
            clock["dialogue"] = {"agent_message": matches[0]["args"]["message"], "user_message": "###STOP###",
                "cached_terminal_reply": True, "source": "Captured native MCP result; no simulator API invocation."}
    assert next(messages, None) is None
    workspace, final = "__no_filesystem_paths__", None
    if task["workload"] == "Filesystem":
        public = json.loads((folder / "public-task.json").read_text())["tasks"][0]
        workspace = public["prompt"].split("\nThe task directory is ")[-1]
        if not (target / "inputs").exists():
            shutil.copytree(task["input_dir"], target / "inputs")
        shutil.copyfile(task["verify"], target / "verify.py")
        state = {"kind": "session_files", "directory": "inputs", "workspace_binding": WORKSPACE}
        final = {"kind": "files_sha256", "files": {str(p.relative_to(workspace)): digest(p)
                 for p in sorted(Path(workspace).rglob("*")) if p.is_file()}}
    elif task["workload"] == "Retail":
        state = {"kind": "retail_db", "file": "../shared/retail-db.json"}
        final = {"kind": "canonical_json_sha256", "sha256": hashlib.sha256(json.dumps(
            json.loads((folder / "final-db.json").read_text()), sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    else:
        path = shared.DATASETS[1] / "inputs" / task["definition"]["readiness"]["inputs"]["files"][0]["name"]
        state = {"kind": "immutable_scientific_problem", "file": str(path.relative_to(ROOT / "traces")),
            "sha256": digest(path), "path_base": "trace_catalog_root", "tool_environment_variable": "ATSUITE_SCIENTIFIC_PROBLEMS"}
        for name in ("solution.npz", "final-tensors.json"):
            if (folder / name).exists():
                shutil.copyfile(folder / name, target / name)
    graph = error_aware_atg(requests, tools, clocks, customers, workspace, task["id"])
    graph["discription"] = "Frozen official DeepSeek Harness decisions and measured official API streams"
    graph.update(harness=HARNESS, model=MODEL)
    write(target / "trace.atg.json", graph)
    write(target / "source-result.json", row)
    (target / "llm-requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests))
    access = task.get("definition", {}).get("tool_access", {})
    mutators = {"write_file", "edit_file", "create_directory", "move_file"} if task["workload"] == "Filesystem" else set(task.get("mutation_family", []))
    bindings = {name: {"tool": name, "domain": "scientific_tensors" if access else task["workload"].lower(),
        "access": access.get(name, "rw") if access else "rw" if name in mutators else "r"}
        for name in sorted({t["tool_name"] for t in tools})}
    write(target / "replay.json", {"schema_version": 1, "format": "atsuite-atg-v1", "task": task["id"],
        "workload": task["workload"], "harness": HARNESS, "model": MODEL, "trace": "trace.atg.json",
        "initial_state": state, "expected_final_state": final, "original_business_passed": row["success"],
        "validation": row["validation"], "measurement": graph["measurement"], "tool_bindings": bindings,
        "runtime_binding_required": True, "cloud_execution_verified": False,
        "state_policy": {"mcp": "Initialize once; retain resident state between calls.",
                         "faas": "Restore from object storage per call; persist updated state after writes."}})
    return graph["measurement"]


async def worker(identity: str) -> None:
    """Run existing original validators around the native DSH session."""
    configure()
    from experiments.e3 import bailian_probe

    bailian_probe.native_codex = native_dsh
    await shared.worker(identity)
    folder = OUTPUT / "raw/formal" / identity
    for name in ("result.json", "probe-result.json"):
        path = folder / name
        row = json.loads(path.read_text())
        row.update(harness=HARNESS, api_provider="DeepSeek official platform", api_model="deepseek-flash")
        write(path, row)


def collect() -> dict:
    """Publish original traces and exact measurement tables without new inference."""
    configure()
    summary = shared.collect()
    plan = json.loads((OUTPUT / "raw/plan.json").read_text())
    summary.update(harness=HARNESS, api_provider="DeepSeek official platform", api_model="deepseek-flash",
                   concurrency=plan["concurrency"], scientific_concurrency=plan.get("scientific_concurrency", 2))
    write(OUTPUT / "summary.json", summary)
    write(OUTPUT / "raw/summary.json", summary)
    return summary


async def run(limit: int | None) -> None:
    """Capture fresh tasks concurrently; retain all terminal business outcomes."""
    configure()
    plan = shared.verify_plan()
    pending = [t for t in plan["tasks"] if not (OUTPUT / "raw/formal" / t["id"] / "probe-result.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    small, heavy, stop = asyncio.Semaphore(6), asyncio.Semaphore(2), asyncio.Event()

    def status(errors):
        rows = [json.loads(p.read_text()) for p in (OUTPUT / "raw/formal").glob("*/probe-result.json")]
        write(OUTPUT / "status.json", {"updated_utc": datetime.now(UTC).isoformat(), "planned": 213,
            "completed": len(rows), "passed": sum(r["success"] for r in rows), "gate_errors": errors})

    async def launch(task):
        async with heavy if task["workload"] == "ScientificComputation" else small:
            if stop.is_set() or (OUTPUT / "STOP_AFTER_ACTIVE").exists():
                return
            folder = OUTPUT / "raw/formal" / task["id"]
            try:
                if (folder / "started.json").exists():
                    raise RuntimeError("Preserve interrupted attempt: " + str(folder))
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", __spec__.name,
                        "worker", "--identity", task["id"], cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "DASHSCOPE_API_KEY": "",
                             "ATSUITE_SESSION_ROOT": str(folder / "session"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                path = folder / "probe-result.json"
                if child.returncode or not path.exists():
                    raise RuntimeError("Worker missing receipt: " + str(folder))
                row = json.loads(path.read_text())
                if not row["D_complete"] or "Incomplete logical state observation" in str(row["error"]):
                    raise RuntimeError("Integration/measurement gate failed: " + str(folder))
                print(json.dumps({"task": task["id"], "passed": row["success"], "api_calls": row["api_calls"],
                    "D_s": row["D_api_s"], "S_MiB": row["S_total_MiB"], "error": row["error"]}), flush=True)
                status([])
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    errors = [str(r) for r in results if isinstance(r, BaseException)]
    status(errors)
    collect()
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker", "collect"))
    parser.add_argument("--identity")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.identity))
    elif args.action == "run":
        asyncio.run(run(args.limit))
    else:
        collect()
