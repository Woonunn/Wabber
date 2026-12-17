"""Export subscribed Codex code-mode traces as measured temporal-order ATGs."""

import argparse
import asyncio
import json
import math
import shutil
from pathlib import Path

from experiments.e3 import capture_codex_sol as sol
from experiments.e3.capture_model import write
from experiments.e3.convert_codex_traces import WORKSPACE, map_paths, timestamp_ns, validate_atg
from experiments.e3.manifest import digest


def native_decisions(rollout: list[dict], api: list[dict]) -> list[dict]:
    """Retain code-mode scripts, their outputs and direct calls without evaluating JS."""
    calls, controls, messages, decisions, outputs = [], [], [], {}, {}
    for event in rollout:
        item = event.get("payload", {})
        if event["type"] == "response_item":
            kind = item.get("type")
            if kind == "function_call":
                calls.append({"call_id": item["call_id"], "name": item["name"], "args": json.loads(item["arguments"]),
                              "released_ns": timestamp_ns(event["timestamp"])})
            elif kind == "custom_tool_call":
                controls.append({"call_id": item["call_id"], "name": item["name"], "script": item["input"],
                                 "released_ns": timestamp_ns(event["timestamp"])})
            elif kind in ("function_call_output", "custom_tool_call_output"):
                assert item["call_id"] not in outputs
                outputs[item["call_id"]] = item["output"]
            elif kind == "message" and item.get("role") == "assistant":
                messages.append(item)
        elif event["type"] == "token_usage_record":
            assert item["response_id"] not in decisions
            decisions[item["response_id"]] = {"calls": calls, "control_calls": controls, "messages": messages}
            calls, controls, messages = [], [], []
    assert not calls and not controls and len(decisions) == len(api)
    result = []
    for request in api:
        assert request["native_completion_verified"] is True and request["stream_complete"] is True
        assert request["transport"] == "responses_websocket" and request["status"].get("code", 0) == 0
        decision = decisions.pop(request["response_metadata"]["id"])
        for call in decision["calls"] + decision["control_calls"]:
            call["native_output"] = outputs.pop(call["call_id"])
        result.append({**request, "frozen_output": decision})
    assert not outputs and not decisions
    return result


def measured_atg(requests, tools, clocks, customers, workspace, identity) -> dict:
    """Preserve observed overlaps and serial SDK order, without inventing JS causality."""
    timings = {clock["key"]: clock for clock in clocks}
    assert len(timings) == len(clocks)
    assert {t["key"] for t in tools} == {c["key"] for c in clocks if c["category"] == "backend_tool"}
    phases = []
    for tool in tools:
        timing = timings[tool["key"]]
        assert tool["logical_state"]["complete"] is True
        phases.append({"start": timing["started_ns"], "end": timing["ended_ns"], "kind": "tool_use",
            "name": tool["tool_name"], "duration": timing["duration_s"], "output": tool["result"],
            "args": map_paths(tool["args"], workspace, WORKSPACE), "metadata": {
                "source_key": tool["key"], "logical_state": tool["logical_state"],
                "captured_error": tool["error"], "sdk_observed_duration_s": tool["duration_s"]}})
    for customer in customers:
        phases.append({"start": customer["started_ns"], "end": customer["ended_ns"], "kind": "customer",
            "name": "customer_wait", "duration": customer["duration_s"], "output": customer.get("dialogue"),
            "args": None, "metadata": {"role": "customer_simulation"}})
    release_times = [phase["start"] for phase in phases]
    for request in requests:
        start, end = request["started_ns"], request["ended_ns"]
        assert end > start and math.isclose(request["duration_s"], (end - start) / 1e9, abs_tol=1e-9)
        cuts = sorted({start, end, *[time for time in release_times if start < time < end]})
        for left, right in zip(cuts, cuts[1:]):
            phases.append({"start": left, "end": right, "kind": "llm", "name": "candidate_stream",
                "duration": (right - left) / 1e9, "output": request["frozen_output"] if right == end else None,
                "args": None, "metadata": {"api_call_id": request["api_call_id"],
                    "response_id": request["response_metadata"]["id"], "round": request["round"]}})
    phases.sort(key=lambda phase: (phase["start"], phase["end"]))
    nodes = [{"id": 0, "type": "start", "name": "start", "time": 0, "output": None, "edge_to": []}]
    exits, ancestors = [], []
    for index, phase in enumerate(phases):
        assert phase["end"] >= phase["start"] and math.isfinite(phase["duration"]) and phase["duration"] >= 0
        eligible = {i for i in range(index) if phases[i]["end"] <= phase["start"]}
        inherited = set().union(*(ancestors[i] for i in eligible))
        parents = eligible - inherited
        entry = len(nodes)
        metadata = {**phase["metadata"], "source_started_ns": phase["start"], "source_ended_ns": phase["end"]}
        node = {"id": entry, "type": "start" if phase["kind"] == "customer" else phase["kind"],
                "name": phase["name"], "time": 0 if phase["kind"] == "customer" else phase["duration"] * 1000,
                "output": phase["output"], "metadata": metadata, "edge_to": []}
        nodes.append(node)
        for parent in ([exits[i] for i in sorted(parents)] or [0]):
            nodes[parent]["edge_to"].append({"id": entry, "interval": 0, "params":
                {"input": {"__atsuite_json_args__": phase["args"]}} if phase["args"] is not None else {}})
        exit_id = entry
        if phase["kind"] == "customer":
            exit_id = len(nodes)
            node["edge_to"].append({"id": exit_id, "interval": phase["duration"] * 1000, "params": {}})
            nodes.append({"id": exit_id, "type": "start", "name": "customer_wait_complete", "time": 0,
                          "output": None, "edge_to": [], "metadata": {"role": "customer_simulation"}})
        exits.append(exit_id)
        ancestors.append(eligible | inherited)
    terminal = set(range(len(phases))) - set().union(*ancestors)
    end_id = len(nodes)
    nodes.append({"id": end_id, "type": "end", "name": "end", "time": 0, "output": None, "edge_to": []})
    for parent in ([exits[i] for i in sorted(terminal)] or [0]):
        nodes[parent]["edge_to"].append({"id": end_id, "interval": 0, "params": {}})
    graph = {"name": identity, "discription": "Frozen code-mode outputs and actual SDK operations with observed temporal order",
        "deploy_config": "", "schema_version": 1, "format": "atsuite-atg-v1", "nodes": nodes,
        "binding": {"workspace": WORKSPACE, "argument_encoding": "__atsuite_json_args__"},
        "dependency_basis": "Measured temporal precedence, including streaming releases and overlapping LLM/tool intervals. Backend operations stay serialized. This does not claim to recover hidden JavaScript causal dependencies; scripts are retained as evidence, not re-executed.",
        "measurement": {"candidate_api_calls": len(requests), "candidate_D_s": sum(r["duration_s"] for r in requests),
            "tool_calls": len(tools), "customer_wait_s": sum(c["duration_s"] for c in customers),
            "customer_tool_calls": sum(c["category"] == "customer_simulation" for c in clocks),
            "llm_segments": sum(n["type"] == "llm" for n in nodes),
            "scope": "Original native WebSocket LLM durations; original SDK state and tool durations; customer waits are separate edge intervals."}}
    validate_atg(graph)
    return graph


def collect() -> dict:
    with sol.sol_capture(native_decisions, measured_atg) as capture:
        summary = capture.collect()
    incomplete = []
    native_rounds = []
    for path in (sol.OUTPUT / "raw/formal").glob("*/probe-result.json"):
        receipt = json.loads(path.read_text())
        rounds = [json.loads(p.read_text()) for p in path.parent.glob("codex/rounds/*/llm-api-summary.json")]
        native_rounds.extend(rounds)
        if receipt["D_complete"]:
            continue
        incomplete.append({"task": receipt["id"], "failure_origin": "native_timing_observation",
            "D_llm_s": None, "native_responses": sum(r.get("recorded_model_responses", 0) or 0 for r in rounds),
            "timed_native_responses": sum(r["generation_api_calls"] for r in rounds),
            "observed_D_lower_bound_s": sum(r["observed_api_duration_sum_s"] for r in rounds),
            "included_in_timing_comparison": False, "retried": False})
    write(sol.OUTPUT / "incomplete-measurements.json", {"cases": incomplete})
    summary.update(reasoning_effort=sol.EFFORT, authentication="chatgpt_subscription", concurrency=8, scientific_concurrency=2,
                   tool_mode="native_code_orchestration", incomplete_measurements=incomplete,
                   native_response_receipts=sum(r.get("recorded_model_responses", 0) or 0 for r in native_rounds),
                   timed_native_response_spans=sum(r["generation_api_calls"] for r in native_rounds),
                   observed_D_lower_bound_s=sum(r["observed_api_duration_sum_s"] for r in native_rounds),
                   dependency_basis="observed_temporal_precedence", exporter_sha256=digest(Path(__file__)))
    write(sol.OUTPUT / "summary.json", summary)
    write(sol.OUTPUT / "raw/summary.json", summary)
    snapshot = sol.OUTPUT / "producer-source/experiments/e3/export_codex_sol.py"
    shutil.copyfile(__file__, snapshot)
    files = [p for folder in ("captures", "measurements", "producer-source") for p in (sol.OUTPUT / folder).rglob("*") if p.is_file()]
    files += [p for p in (sol.OUTPUT / "runtime-revisions").rglob("*") if p.is_file()]
    files += [sol.OUTPUT / name for name in ("summary.json", "manifest.json", "attempts.jsonl", "incomplete-measurements.json")]
    write(sol.OUTPUT / "conversion-seal.json", {"model_calls_during_export": 0,
        "exporter_sha256": digest(Path(__file__)), "files": {str(p.relative_to(sol.OUTPUT)): digest(p) for p in files}})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "collect"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    sol.collect = collect
    if args.action == "run":
        asyncio.run(sol.run(args.limit))
    else:
        collect()
