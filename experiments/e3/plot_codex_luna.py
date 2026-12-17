"""Plot Codex/Luna state measurements and native API timing, retaining legacy support."""

import argparse
import csv
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3.codex_api_timing import summarize
from experiments.e3.manifest import digest
from experiments.e3.plot_llm_round_time import plot_rows as plot_rounds
from experiments.e3.plot_llm_round_time import thinking_round_durations
from experiments.e3.plot_state_vs_llm import COLORS, ROOT, state_totals
from experiments.e3.plot_state_vs_llm import plot_rows as plot_state

INDEX = ROOT / "results/e3-codex-luna-timed/batch/capture-index.json"
OUTPUT = ROOT / "figure/e3/codex-luna-timed"


def measured_calls(directory: Path) -> list[dict]:
    """Verify complete generation spans against raw OTLP timestamps; exclude warmups."""
    summary = json.loads((directory / "llm-api-summary.json").read_text())
    if summary.get("complete") is not True:
        raise ValueError("Incomplete native API timing")
    calls = [json.loads(line) for line in (directory / "llm-api-calls.jsonl").read_text().splitlines()]
    if any(type(c["warmup"]) is not bool for c in calls):
        raise ValueError("Unknown API warmup classification")
    generation = [c for c in calls if c["warmup"] is False]
    if not generation or len(generation) != summary["generation_api_calls"]:
        raise ValueError("Native generation count mismatch")
    keys = [(c["trace_id"], c["api_call_id"]) for c in generation]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate native API calls")
    rounds = directory / "rounds.json"
    folders = [Path(r["trace"]) for r in json.loads(rounds.read_text())] if rounds.exists() else [directory]
    original = {}
    for folder in folders:
        phase = json.loads((folder / "llm-api-summary.json").read_text())
        raw = [json.loads(line) for line in (folder / "otel-spans.jsonl").read_text().splitlines()]
        derived, coverage = summarize(raw, phase["recorded_model_responses"], True)
        if coverage["complete"] is not True:
            raise ValueError("Raw OTLP coverage is incomplete")
        original.update({(c["trace_id"], c["api_call_id"]): c for c in derived if c["warmup"] is False})
    if set(keys) != set(original):
        raise ValueError("Native API calls disagree with original OTLP spans")
    for call in generation:
        raw = original[(call["trace_id"], call["api_call_id"])]
        if (call["started_ns"] != raw["started_ns"] or call["ended_ns"] != raw["ended_ns"]
                or call["source"] != "native_otlp_request_span" or call["model"] != "gpt-6-luna"
                or not math.isclose(call["duration_s"], raw["duration_s"], rel_tol=1e-12)):
            raise ValueError("Invalid native API duration")
    if not math.isclose(sum(c["duration_s"] for c in generation), summary["llm_api_total_s"], rel_tol=1e-12):
        raise ValueError("Native API total mismatch")
    return generation


def seconds(timestamp: str) -> float:
    """Read a native UTC timestamp without using CLI receipt times."""
    value = datetime.fromisoformat(timestamp)
    if value.tzinfo is None:
        raise ValueError("Native timing must include a timezone")
    return value.timestamp()


def model_gaps(events: list[dict]) -> list[dict]:
    """Estimate serial response latency between input availability and generated output."""
    users = [e["payload"] for e in events if e["type"] == "event_msg"
             and e["payload"].get("type") == "item_completed"
             and e["payload"]["item"]["type"] == "UserMessage"]
    responses = [e for e in events if e["type"] == "token_usage_record"]
    if len(users) != 1 or not responses:
        raise ValueError("Expected one native user turn and recorded model responses")
    response_ids = [e["payload"]["response_id"] for e in responses]
    if len(set(response_ids)) != len(response_ids):
        raise ValueError("Duplicate model response identities")
    ready = users[0]["completed_at_ms"] / 1000
    pending, gaps = None, []

    def append(end: float) -> None:
        if end <= ready:
            raise ValueError("Missing or nonpositive model interval")
        gaps.append({"started_utc": datetime.fromtimestamp(ready, UTC).isoformat(),
                     "ended_utc": datetime.fromtimestamp(end, UTC).isoformat(),
                     "duration_s": end - ready})

    for event in events:
        payload = event["payload"]
        if event["type"] != "response_item":
            continue
        kind = payload.get("type")
        if kind in {"custom_tool_call", "function_call"}:
            if pending is not None:
                raise ValueError("Overlapping native wrappers require explicit response timing")
            append(seconds(event["timestamp"]))
            pending = payload["call_id"]
        elif kind in {"custom_tool_call_output", "function_call_output"}:
            if pending is None or payload["call_id"] != pending:
                raise ValueError("Unmatched native Tool output")
            ready = seconds(event["timestamp"])
            pending = None
    if pending is not None:
        raise ValueError("Unclosed native Tool call")
    append(seconds(responses[-1]["timestamp"]))
    # shortcut: this baseline has one serial wrapper per response; reject other layouts.
    if len(gaps) != len(responses):
        raise ValueError("Native response count disagrees with reconstructed rounds")
    for gap, response_id in zip(gaps, response_ids):
        gap["response_id"] = response_id
    return gaps


def tool_envelope(result: dict) -> dict:
    """Recover original metadata also when Codex stores the MCP result as JSON text."""
    if "atsuite" in result.get("_meta", {}):
        return result
    content = result.get("content", [])
    if len(content) == 1 and content[0].get("type") == "text":
        embedded = json.loads(content[0]["text"])
        if isinstance(embedded, dict) and "_meta" in embedded:
            return embedded
    raise ValueError("Missing original Tool metadata")


def tool_state(call: dict, service_events: list[dict]) -> tuple[list[dict], dict | None]:
    """Keep unknown state unknown unless the original stack proves a preaccess rejection."""
    meta = tool_envelope(call["result"])["_meta"]["atsuite"]
    logical = meta.get("logical_state", {})
    if logical.get("complete") is True:
        state_totals(logical["accesses"])
        return logical["accesses"], None
    matches = [e for e in service_events if e.get("event") == "tool_execution"
               and e.get("request_id") == meta.get("request_id")
               and e.get("run_id") == meta.get("run_id") and e.get("tool_name") == call["tool"]]
    if len(matches) == 1:
        event = matches[0]
        stack = event.get("traceback", "")
        before_body = ("with runtime.execution(" in stack and "runtime.observe_logical_state(" in stack
                       and "in _mcp_execution" in stack and "result = self.func(**call_args)" not in stack)
        bootstrap_rejection = (event.get("error") == "State bootstrap is disabled for closed Trace replay"
                               and 'raise ValueError("State bootstrap is disabled for closed Trace replay")' in stack
                               and "with runtime.execution(" in stack and "runtime.observe_logical_state(" in stack
                               and "result = self.func(**call_args)" not in stack)
        lock_timeout = (event.get("status") == "timeout" and event.get("error") == "MCP Session state access timed out"
                        and "stack.enter_context(lock.hold(" in stack and "in hold" in stack)
        wrong_session = (event.get("status") == "error" and event.get("error") ==
                         "MCP execution environment belongs to another Session; route this uid to its own environment"
                         and 'raise ValueError("MCP execution environment belongs to another Session;' in stack)
        if (before_body and (lock_timeout or wrong_session)) or bootstrap_rejection:
            return [], {"call_id": call["id"], "tool": call["tool"], "request_id": meta["request_id"],
                        "basis": "Recorded stack rejects the call at Session/bootstrap validation, before entering the logical state observer or business function.",
                        "state_accesses": [], "service_event": event}
    raise ValueError("Missing complete state observation for " + call["id"])


def main() -> None:
    """Export the selected complete batch, including its recorded feedback phases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source, output = args.index.resolve(), args.output.resolve()
    index = json.loads(source.read_text())
    measured = "llm_timing_coverage" in index["summary"]
    captures = {c["id"]: c for c in index["captures"]}
    if (len(captures) != 213 or len(index["requests"]) != 213
            or Counter(c["workload"] for c in captures.values()) != dict.fromkeys(COLORS, 71)):
        raise ValueError("Expected 213 three-workload Codex requests")
    rows, intervals, proofs, state_errors, evidence = [], [], [], [], {}
    for request in index["requests"]:
        capture = captures[request["task"]]
        directory = Path(capture["trace"])
        metadata = json.loads((directory / "result.json").read_text())
        assert capture["capture_status"] == "complete" and metadata["model"] == "gpt-6-luna"
        assert metadata.get("thread_id", metadata.get("outcome", {}).get("request_id")) == capture["request_id"]
        assert request["workload"] == capture["workload"]
        events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
        rollout = [json.loads(line) for line in (directory / "rollout.jsonl").read_text().splitlines()]
        service = directory.parent / "service.log"
        service_events = [json.loads(line) for line in service.read_text().splitlines() if line.startswith("{")]
        calls = [e["item"] for e in events if e["type"] == "item.completed"
                 and e.get("item", {}).get("type") == "mcp_tool_call"]
        assert len(calls) == capture["tool_calls"]
        accesses, missing = [], []
        for call in calls:
            assert call["server"] == "benchmark"
            try:
                observed, proof = tool_state(call, service_events)
            except ValueError as exc:
                missing.append({"task": capture["id"], "call_id": call["id"],
                                "tool": call["tool"], "error": str(exc), "events": str(directory / "events.jsonl")})
                continue
            accesses.extend(observed)
            if proof:
                proofs.append({"task": capture["id"], "service_log": str(service), **proof})
        reads, writes = state_totals(accesses)
        state_errors.extend(missing)
        gaps = measured_calls(directory) if measured else model_gaps(rollout)
        durations = thinking_round_durations(gaps)
        total = sum(durations)
        rows.append({"arrival_id": request["arrival_id"], "task": request["task"],
                     "workload": request["workload"], "live_request_id": capture["request_id"],
                     "stateful_plotted": True if reads + writes > 0 else None if missing else False,
                     "state_complete": not missing, "tool_calls": len(calls),
                     "S_read_bytes": reads if not missing else None,
                     "S_write_bytes": writes if not missing else None,
                     "S_total_bytes": reads + writes if not missing else None,
                     "S_total_MiB": (reads + writes) / 2**20 if not missing else None,
                     "observed_read_bytes_lower_bound": reads, "observed_write_bytes_lower_bound": writes,
                     "llm_calls": len(gaps),
                     "thinking_rounds": len(durations), "D_llm_s": total,
                     "raw_llm_api_total_s": sum(c["duration_s"] for c in gaps),
                     "mean_round_s": total / len(durations), "timing_is_estimate": not measured,
                     "feedback_phases": capture.get("rounds", 1), "feedback_repairs": capture.get("repairs", 0),
                     "original_trace": str(directory), "recorded_business_success": capture["business_success"]})
        intervals.extend({"task": request["task"], "feedback_phase": gap.get("round", 0),
                          **gap, "round": i} for i, gap in enumerate(gaps, 1))
        for path in [directory / "events.jsonl", directory / "rollout.jsonl", directory / "result.json", service]:
            evidence[str(path)] = digest(path)
        if measured:
            for path in [directory / "llm-api-summary.json", directory / "llm-api-calls.jsonl", directory / "rounds.json",
                         *directory.glob("rounds/*/otel-spans.jsonl"), *directory.glob("rounds/*/llm-api-summary.json")]:
                evidence[str(path)] = digest(path)
    selected = [r for r in rows if r["stateful_plotted"]]
    assert len(rows) == len({r["live_request_id"] for r in rows}) == 213
    state_selected = [r for r in selected if r["state_complete"]]
    if measured:
        assert not state_errors
        assert len(state_selected) == len(selected)
        assert len({(r["trace_id"], r["api_call_id"]) for r in intervals}) == len(intervals)
        assert len(intervals) == sum(c["llm_api_timing"]["generation_api_calls"] for c in captures.values())
        assert math.isclose(sum(r["raw_llm_api_total_s"] for r in rows), index["summary"]["llm_api_total_s"], rel_tol=1e-12)
    else:
        assert len(selected) == 148 and len(state_selected) == 147
        assert len({r["response_id"] for r in intervals}) == len(intervals)
    output.mkdir(parents=True, exist_ok=True)
    for name, values in [("requests", rows), ("model-intervals", intervals)]:
        with (output / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    plot_state(state_selected, output / "state-vs-llm", estimated=not measured)
    plot_rounds(selected, output / "llm-round-time", estimated=not measured)
    provenance = {"model": "Codex + gpt-6-luna", "source_index": str(source),
                  "index_sha256": digest(source), "requests": len(rows),
                  "plotted": {"llm_round_time": len(selected), "state_vs_llm": len(state_selected)},
                  "excluded_stateless": sum(r["stateful_plotted"] is False for r in rows),
                  "excluded_incomplete_S": len(selected) - len(state_selected),
                  "workloads_plotted": dict(Counter(r["workload"] for r in selected)),
                  "state_workloads_plotted": dict(Counter(r["workload"] for r in state_selected)),
                  "colors": COLORS, "model_responses": len(intervals), "tool_calls": sum(r["tool_calls"] for r in rows),
                  "S": "All original Tool logical state read bytes plus write bytes, including repeated accesses.",
                  "timing_is_estimate": not measured,
                  "D": "Sum of per-round maximum generation API durations, measured from original OTLP request start through response stream completion. Warmups and validator calls are excluded." if measured else "Estimated native gaps between wrapper calls; precise API start/end times are absent.",
                  "mean": "Total LLM time divided by LLM round count, merging parallel calls by maximum duration. Feedback phases are not themselves the model round count.",
                  "parallel_rule": "Overlapping model intervals within each request count once using max duration; different requests are never merged.",
                  "requests_with_parallel_llm": sum(r["llm_calls"] > r["thinking_rounds"] for r in rows),
                  "generation_api_total_s": sum(r["raw_llm_api_total_s"] for r in rows),
                  "limits": ["API duration includes client/network latency and response generation, not GPU-only reasoning time.",
                             "Agent Tool state and all feedback phases are included. Benchmark validator Tool calls, warmups, and archived interrupted attempts are excluded.",
                             "Business failures remain included when stateful."],
                  "preaccess_rejection_proofs": proofs, "incomplete_state_observations": state_errors,
                  "input_sha256": evidence,
                  "source_sha256": {str(p): digest(p) for p in [Path(__file__), ROOT / "atsuite_sdk/state.py", ROOT / "atsuite_sdk/abstract.py",
                      ROOT / "experiments/e3/codex_api_timing.py", ROOT / "experiments/e3/plot_llm_round_time.py", ROOT / "experiments/e3/plot_state_vs_llm.py"]},
                  "model_calls": 0, "cloud_calls": 0}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({k: v for k, v in provenance.items() if k not in {
        "input_sha256", "preaccess_rejection_proofs", "source_sha256"}}, indent=2))


if __name__ == "__main__":
    main()
