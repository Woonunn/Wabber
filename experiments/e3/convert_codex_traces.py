"""Export original Codex decisions to executable ATSuite partial-order ATGs."""

import argparse
import copy
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path

from atsuite.tracing.storage import read_text
from atsuite.utils import parse_arguments
from atsuite_sdk.workflow import Trace
from experiments.e3.codex_bailian_capture import load_plan
from experiments.e3.manifest import digest

WORKSPACE = "${WORKSPACE}"
PATH_FIELDS = {"path", "paths", "source", "destination"}


def events(path: Path) -> list[dict]:
    """Read retained event logs without changing original archives."""
    return [json.loads(line) for line in read_text(path).splitlines() if line]


def write(path: Path, value: dict) -> None:
    """Write deterministic derived metadata."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def timestamp_ns(value: str) -> int:
    """Keep native wall timestamps at their actual millisecond precision."""
    delta = datetime.fromisoformat(value.replace("Z", "+00:00")) - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86400 + delta.seconds) * 10**9 + delta.microseconds * 1000


def map_paths(args: dict, source: str, target: str) -> dict:
    """Rebind only declared path arguments, preserving file content and JSON types."""
    def path(value):
        if isinstance(value, list):
            return [path(item) for item in value]
        if not isinstance(value, str) or not (value == source or value.startswith(source + "/")):
            raise ValueError("Path outside the captured workspace")
        suffix = value[len(source):]
        if ".." in Path(suffix).parts:
            raise ValueError("Workspace traversal in trace")
        return target + suffix

    return {key: path(value) if key in PATH_FIELDS else copy.deepcopy(value) for key, value in args.items()}


def bind_trace(payload: dict, workspace: Path) -> dict:
    """Materialize an ATG for the workspace supplied by session initialization."""
    result = copy.deepcopy(payload)
    for node in result["nodes"]:
        for edge in node["edge_to"]:
            wrapped = edge.get("params", {}).get("input")
            if wrapped is not None:
                wrapped["__atsuite_json_args__"] = map_paths(
                    wrapped["__atsuite_json_args__"], WORKSPACE, str(workspace.resolve())
                )
    return result


def native_decisions(rollout: list[dict], api: list[dict]) -> list[dict]:
    """Join decisions to exact response IDs, using the final resumed history once."""
    calls, messages, decisions, outputs = [], [], {}, {}
    for event in rollout:
        item = event.get("payload", {})
        if event["type"] == "response_item":
            if item.get("type") == "function_call":
                calls.append({"call_id": item["call_id"], "name": item["name"],
                              "args": json.loads(item["arguments"]), "released_ns": timestamp_ns(event["timestamp"])})
            elif item.get("type") == "function_call_output":
                assert item["call_id"] not in outputs
                outputs[item["call_id"]] = item["output"]
            elif item.get("type") == "message" and item.get("role") == "assistant":
                messages.append(item)
        elif event["type"] == "token_usage_record":
            identity = item["response_id"]
            assert identity not in decisions
            decisions[identity] = {"calls": calls, "messages": messages}
            calls, messages = [], []
    assert not calls and len(decisions) == len(api)
    result = []
    for request in api:
        assert request["http_status"] == 200 and request["stream_complete"] and request["attempt"] == 1
        response = request["response_metadata"]["id"]
        decision = decisions.pop(response)
        for call in decision["calls"]:
            call["native_output"] = outputs.pop(call["call_id"])
        result.append({**request, "frozen_output": decision})
    assert not outputs and not decisions
    return result


def build_atg(requests: list[dict], tools: list[dict], clocks: list[dict], customers: list[dict],
              workspace: str, identity: str) -> dict:
    """Preserve streaming releases and the captured backend's serialization lock."""
    nodes = [{"id": 0, "name": "start", "type": "start", "time": 0, "output": None, "edge_to": []}]
    frontier, last_tool = [0], None
    timings = {row["key"]: row for row in clocks}
    by_args = defaultdict(deque)
    signature = lambda name, args: (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
    for tool in tools:
        by_args[signature(tool["tool_name"], tool["args"])].append(tool)
    observed_keys = []

    def add(kind, name, seconds, parents, output=None, args=None, **metadata):
        assert math.isfinite(seconds) and seconds >= 0
        index = len(nodes)
        node = {"id": index, "name": name, "type": kind, "time": seconds * 1000,
                "output": output, "edge_to": [], "metadata": metadata}
        nodes.append(node)
        for parent in dict.fromkeys(parents):
            nodes[parent]["edge_to"].append({"id": index, "interval": nodes[parent].get("customer_wait_ms", 0),
                "params": {"input": {"__atsuite_json_args__": args}} if args is not None else {}})
        return index

    units = sorted([(r["started_ns"], "llm", r) for r in requests]
                   + [(r["started_ns"], "customer", r) for r in customers])
    for _, kind, row in units:
        if kind == "customer":
            index = add("start", "customer_wait", 0, frontier, row.get("dialogue"),
                        source_started_ns=row["started_ns"], source_ended_ns=row["ended_ns"], role="customer_simulation")
            nodes[index]["customer_wait_ms"] = row["duration_s"] * 1000
            frontier = [index]
            continue
        start, end = row["started_ns"], row["ended_ns"]
        assert end > start and math.isclose(row["duration_s"], (end - start) / 1e9, abs_tol=1e-9)
        cursor, prefix, current_tools = start, frontier, []
        for call in row["frozen_output"]["calls"]:
            boundary = min(end, max(cursor, call["released_ns"]))
            index = add("llm", "candidate_stream", (boundary - cursor) / 1e9, prefix,
                        api_call_id=row["api_call_id"], response_id=row["response_metadata"]["id"],
                        round=row["round"], source_started_ns=cursor, source_ended_ns=boundary)
            prefix, cursor = [index], boundary
            candidates = by_args[signature(call["name"], call["args"])]
            assert candidates, "Unobserved native tool call"
            tool = candidates.popleft()
            timing = timings.pop(tool["key"])
            assert timing["category"] == "backend_tool" and tool["error"] is None
            assert tool["logical_state"]["complete"]
            normalized = map_paths(tool["args"], workspace, WORKSPACE)
            previous = [last_tool] if last_tool is not None else []
            last_tool = add("tool_use", tool["tool_name"], timing["duration_s"], [index, *previous],
                            tool["result"], normalized, call_id=call["call_id"], source_key=tool["key"],
                            api_call_id=row["api_call_id"], release_observed_ns=call["released_ns"],
                            source_started_ns=timing["started_ns"], source_ended_ns=timing["ended_ns"],
                            logical_state=tool["logical_state"], sdk_observed_duration_s=tool["duration_s"])
            observed_keys.append(tool["key"])
            current_tools.append(last_tool)
        tail = add("llm", "candidate_stream", (end - cursor) / 1e9, prefix,
                   row["frozen_output"], api_call_id=row["api_call_id"], response_id=row["response_metadata"]["id"],
                   round=row["round"], source_started_ns=cursor, source_ended_ns=end)
        frontier = [tail, *current_tools[-1:]]
    add("end", "end", 0, frontier)
    assert observed_keys == [tool["key"] for tool in tools], "Native/SDK execution order differs"
    assert not timings and not any(by_args.values())
    payload = {"name": identity, "discription": "Frozen native Codex calls; measured streaming waits; serialized backend execution",
               "deploy_config": "", "schema_version": 1, "format": "atsuite-atg-v1", "nodes": nodes,
               "binding": {"workspace": WORKSPACE, "argument_encoding": "__atsuite_json_args__"},
               "measurement": {"candidate_api_calls": len(requests), "candidate_D_s": sum(r["duration_s"] for r in requests),
                   "tool_calls": len(tools), "customer_wait_s": sum(r["duration_s"] for r in customers),
                   "llm_segments": sum(n["type"] == "llm" for n in nodes),
                   "scope": "LLM segment time sums to original API D. Customer waits are edge intervals, not candidate LLM time. Tool time is reference metadata; runtime executes real tools."}}
    validate_atg(payload)
    return payload


def validate_atg(payload: dict) -> None:
    """Reject missing nodes, cycles, changed JSON arguments and double-counted waits."""
    trace = Trace.from_dict(payload)
    assert [n.node_id for n in trace.nodes] == list(range(len(trace.nodes)))
    indegree = Counter(edge.target_id for node in trace.nodes for edge in node.edge_to)
    assert all(0 <= edge.target_id < len(trace.nodes) for node in trace.nodes for edge in node.edge_to)
    ready, visited = deque([0]), set()
    while ready:
        current = ready.popleft()
        assert current not in visited
        visited.add(current)
        node = trace.nodes[current]
        assert math.isfinite(node.time_ms) and node.time_ms >= 0
        for edge in node.edge_to:
            if trace.nodes[edge.target_id].node_type == "tool_use":
                wrapped = edge.params["input"]
                assert parse_arguments(wrapped, "validation") == {**wrapped["__atsuite_json_args__"], "uid": "validation"}
            indegree[edge.target_id] -= 1
            if indegree[edge.target_id] == 0:
                ready.append(edge.target_id)
    assert len(visited) == len(trace.nodes)
    m = payload["measurement"]
    assert math.isclose(sum(n.time_ms / 1000 for n in trace.nodes if n.node_type == "llm"), m["candidate_D_s"], abs_tol=1e-8)
    assert sum(n.node_type == "tool_use" for n in trace.nodes) == m["tool_calls"]
    assert math.isclose(sum(e.interval_ms / 1000 for n in trace.nodes for e in n.edge_to), m["customer_wait_s"], abs_tol=1e-8)


def convert(source: Path, output: Path) -> dict:
    """Export only first attempts; retain provenance and portable initial inputs."""
    plan = load_plan(source)
    assert not output.exists(), "Preserve the existing conversion"
    output.mkdir(parents=True)
    (output / "shared").mkdir()
    database = Path(next(name for name in plan["files"] if name.endswith('/retail/db.json')))
    shutil.copyfile(database, output / "shared/retail-db.json")
    index, evidence = [], {}
    for task in plan["tasks"]:
        folder, target = source / "formal" / task["id"], output / task["id"]
        target.mkdir()
        receipt = json.loads((folder / "probe-result.json").read_text())
        assert receipt["id"] == task["id"] and receipt["error"] is None and receipt["D_complete"]
        paths = sorted(folder.glob("codex/rounds/*/rollout.jsonl"))
        assert paths
        api = events(folder / "api/llm-api-calls.jsonl")
        requests = native_decisions(events(paths[-1]), api)
        records = events(folder / "trace/events.jsonl")
        tools = [r for r in records if r["kind"] == "tool"]
        clocks = [r for r in records if r["kind"] == "tool_timing"]
        customers = [copy.deepcopy(r) for r in records if r["kind"] == "customer_timing"]
        dialogue = [r for r in records if r["kind"] == "user_dialogue"]
        assert len(customers) == len(dialogue)
        for clock, message in zip(customers, dialogue):
            clock["dialogue"] = message
            assert not any(clock["started_ns"] < r["ended_ns"] and r["started_ns"] < clock["ended_ns"] for r in requests)
        # The original public prompt carries the exact session path; raw logs stay immutable.
        if task["workload"] == "Filesystem":
            public = json.loads((folder / "public-task.json").read_text())["tasks"][0]
            workspace = public["prompt"].split("\nThe task directory is ")[-1]
            assert Path(workspace).is_dir()
            shutil.copytree(task["input_dir"], target / "inputs")
            shutil.copyfile(task["verify"], target / "verify.py")
            state = {"kind": "session_files", "directory": "inputs", "workspace_binding": WORKSPACE,
                     "initialization": "Seed once per request; never restore on ordinary MCP calls."}
            final = {str(f.relative_to(workspace)): digest(f) for f in sorted(Path(workspace).rglob('*')) if f.is_file()}
            final_state = {"kind": "files_sha256", "files": final}
        else:
            workspace = "__no_filesystem_paths__"
            state = {"kind": "retail_db", "file": "../shared/retail-db.json", "initialization": "Seed one fresh DB per request; use Runtime persistence thereafter."}
            final_state = {"kind": "canonical_json_sha256", "sha256": hashlib.sha256(json.dumps(
                json.loads((folder / "final-db.json").read_text()), sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
        payload = build_atg(requests, tools, clocks, customers, workspace, task["id"])
        assert len(api) == receipt["api_calls"] and len(tools) == receipt["tool_calls"]
        assert math.isclose(payload["measurement"]["candidate_D_s"], receipt["D_api_s"], abs_tol=1e-8)
        write(target / "trace.atg.json", payload)
        Trace.from_file(target / "trace.atg.json")
        (target / "llm-requests.jsonl").write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in requests))
        write(target / "source-result.json", receipt)
        mutators = {"write_file", "edit_file", "create_directory", "move_file"} if task["workload"] == "Filesystem" else set(task["mutation_family"])
        write(target / "replay.json", {"schema_version": 1, "format": "atsuite-atg-v1", "task": task["id"],
            "workload": task["workload"], "harness": "codex", "model": plan["model"], "trace": "trace.atg.json",
            "initial_state": state, "expected_final_state": final_state, "original_business_passed": receipt["success"],
            "workspace_source": workspace if task["workload"] == "Filesystem" else None,
            "tool_bindings": {name: {"tool": name, "domain": task["workload"].lower(),
                                     "access": "rw" if name in mutators else "r"} for name in sorted({t["tool_name"] for t in tools})},
            "source_plan_sha256": digest(source / "plan.json"), "measurement": payload["measurement"],
            "state_policy": {"mcp": "Initialize once; retain resident state between calls.",
                             "faas": "Restore from object storage per call; persist updated state after writes."},
            "runtime_binding_required": True, "cloud_execution_verified": False})
        index.append({"task": task["id"], "workload": task["workload"], "directory": task["id"],
                      "business_passed": receipt["success"], "retry_round": 0, **payload["measurement"]})
        for path in [folder / "probe-result.json", folder / "api/llm-api-calls.jsonl", paths[-1], folder / "trace/events.jsonl"]:
            actual = path if path.exists() else Path(str(path) + '.gz')
            evidence[str(actual)] = digest(actual)
    summary = {"tasks": len(index), "passed": sum(r["business_passed"] for r in index),
               "candidate_api_calls": sum(r["candidate_api_calls"] for r in index), "tool_calls": sum(r["tool_calls"] for r in index),
               "candidate_D_s": sum(r["candidate_D_s"] for r in index), "customer_wait_s": sum(r["customer_wait_s"] for r in index),
               "llm_segments": sum(r["llm_segments"] for r in index), "model_calls_during_conversion": 0,
               "source_files_sha256": evidence, "converter_sha256": digest(Path(__file__)),
               "scope": "Executable ATSuite ATG export. Deployment/session binding and cloud preflight remain separate."}
    assert len(index) == 142 and summary["passed"] == 136 and summary["candidate_api_calls"] == 900 and summary["tool_calls"] == 928
    write(output / "conversion-summary.json", summary)
    (output / "index.jsonl").write_text(''.join(json.dumps(row) + '\n' for row in index))
    print(json.dumps({k:v for k,v in summary.items() if k != "source_files_sha256"}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bind-workspace", type=Path)
    args = parser.parse_args()
    if args.bind_workspace:
        payload = json.loads(args.source.read_text())
        write(args.output, bind_trace(payload, args.bind_workspace))
    else:
        convert(args.source, args.output)
