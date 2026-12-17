"""Plot the final OMP/Qwen traces, measured HTTP attempts and original state accesses."""

import csv
import json
import math
from bisect import bisect_left
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3.manifest import digest
from experiments.e3.plot_codex_luna import tool_state
from experiments.e3.plot_llm_round_time import plot_rows as plot_rounds
from experiments.e3.plot_llm_round_time import thinking_round_durations
from experiments.e3.plot_state_vs_llm import COLORS, ROOT, state_totals
from experiments.e3.plot_state_vs_llm import plot_rows as plot_state

BASE = ROOT / "results/e3-omp-qwen/batch/capture-index.json"
RECOVERY = ROOT / "results/e3-omp-qwen-recovery/resolved-capture-index.json"
OUTPUT = ROOT / "figure/e3/omp-qwen"
MODEL = "qwen/qwen3.6-35b-a3b"


def native_events(path: Path) -> list[dict]:
    """Skip streaming text updates while retaining complete assistant and Tool records."""
    prefixes = tuple('{"type":"' + name + '"' for name in ("message_end", "tool_execution_end"))
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.startswith(prefixes)]


def measured_rounds(folder: Path, messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Verify original HTTP starts/ends and assign retries to their model decision round."""
    calls = [json.loads(line) for line in (folder / "llm-api-calls.jsonl").read_text().splitlines()]
    events = [json.loads(line) for line in (folder / "llm-api-events.jsonl").read_text().splitlines()]
    starts = {e["api_call_id"]: e for e in events if e["event"] == "start"}
    ends = {e["api_call_id"]: e for e in events if e["event"] == "end"}
    keys = [c["api_call_id"] for c in calls]
    if (not calls or len(keys) != len(set(keys)) or set(keys) != set(starts) or set(keys) != set(ends)
            or len(events) != 2 * len(calls)):
        raise ValueError("Missing or duplicate measured HTTP attempt boundaries")
    successful = [m for m in messages if m.get("stopReason") not in {"error", "aborted"}]
    if not successful or any(m.get("model") != MODEL for m in messages):
        raise ValueError("Missing final assistant generations or wrong model")
    completions = [int(m["completedAt"] * 1_000_000) for m in successful]
    if completions != sorted(completions):
        raise ValueError("Nonchronological assistant responses")
    groups = [[] for _ in successful]
    for call in calls:
        key = call["api_call_id"]
        if (call["model"] != MODEL or call["source"] != "upstream_http_stream_proxy"
                or call["started_ns"] != starts[key]["started_ns"]
                or call["ended_ns"] != ends[key]["ended_ns"]
                or not 0 < call["started_ns"] < call["ended_ns"]
                or not math.isclose(call["duration_s"], (call["ended_ns"] - call["started_ns"]) / 1e9, rel_tol=1e-12)):
            raise ValueError("Invalid measured HTTP duration")
        number = bisect_left(completions, call["started_ns"])
        if number == len(groups):
            raise ValueError("HTTP attempt has no subsequent assistant completion")
        groups[number].append(call)
    rounds = []
    for message, attempts in zip(successful, groups):
        if not attempts:
            raise ValueError("Assistant response has no measured HTTP request")
        start = min(c["started_ns"] for c in attempts)
        end = max(c["ended_ns"] for c in attempts)
        # Retries contribute time to the same decision; overlapping attempts use max.
        duration = sum(thinking_round_durations(attempts))
        rounds.append({"response_id": message.get("responseId"), "started_ns": start, "ended_ns": end,
                       "started_utc": datetime.fromtimestamp(start / 1e9, UTC).isoformat(),
                       "ended_utc": datetime.fromtimestamp(end / 1e9, UTC).isoformat(),
                       "duration_s": duration, "api_attempts": len(attempts),
                       "incomplete_response_streams": sum(not c["stream_complete"] for c in attempts)})
    return rounds, calls


def main() -> None:
    """Draw both figures for the final 213 task identities without re-executing experiments."""
    baseline = json.loads(BASE.read_text())
    recovery = json.loads(RECOVERY.read_text())
    captures = {c["id"]: c for c in baseline["captures"]}
    replacements = {c["id"]: c for c in recovery["captures"]}
    assert len(captures) == 213 and len(replacements) == 28 and replacements.keys() <= captures.keys()
    captures.update(replacements)
    assert Counter(c["workload"] for c in captures.values()) == dict.fromkeys(COLORS, 71)
    rows, intervals, attempts, proofs, missing, evidence = [], [], [], [], [], {}
    for request in baseline["requests"]:
        capture = captures[request["task"]]
        directory = Path(capture["trace"])
        assert capture["capture_status"] == "complete" and capture["model"] == MODEL
        assert request["workload"] == capture["workload"]
        phases = json.loads((directory / "rounds.json").read_text())
        service = directory.parent / "service.log"
        service_events = [json.loads(line) for line in service.read_text().splitlines() if line.startswith("{")]
        accesses, request_rounds, request_attempts, request_missing = [], [], [], []
        tool_count = 0
        for phase in phases:
            folder = Path(phase["trace"])
            events = native_events(folder / "events.jsonl")
            messages = [e["message"] for e in events if e["type"] == "message_end"
                        and e["message"].get("role") == "assistant"]
            current, current_attempts = measured_rounds(folder, messages)
            request_rounds.extend({"task": capture["id"], "feedback_phase": phase["round"], **c} for c in current)
            request_attempts.extend({"task": capture["id"], "feedback_phase": phase["round"], **c} for c in current_attempts)
            for event in events:
                if event["type"] != "tool_execution_end":
                    continue
                tool_count += 1
                details = event.get("result", {}).get("details", {})
                call = {"id": event["toolCallId"], "tool": details.get("mcpToolName", event["toolName"]),
                        "result": {"_meta": details.get("mcpMeta", {})}}
                try:
                    observed, proof = tool_state(call, service_events)
                except ValueError as exc:
                    request_missing.append({"task": capture["id"], "call_id": call["id"], "error": str(exc)})
                    continue
                accesses.extend(observed)
                if proof:
                    proofs.append({"task": capture["id"], "feedback_phase": phase["round"], **proof})
            for name in ("events.jsonl", "llm-api-events.jsonl", "llm-api-calls.jsonl", "llm-api-summary.json"):
                evidence[str(folder / name)] = digest(folder / name)
        assert tool_count == capture["tool_calls"]
        reads, writes = state_totals(accesses)
        durations = thinking_round_durations(request_rounds)
        total = sum(durations)
        rows.append({"arrival_id": request["arrival_id"], "task": capture["id"], "workload": capture["workload"],
                     "live_request_id": capture["request_id"], "recovery_selected": capture["id"] in replacements,
                     "stateful_plotted": True if reads + writes else None if request_missing else False,
                     "state_complete": not request_missing, "tool_calls": tool_count,
                     "S_read_bytes": reads if not request_missing else None,
                     "S_write_bytes": writes if not request_missing else None,
                     "S_total_bytes": reads + writes if not request_missing else None,
                     "S_total_MiB": (reads + writes) / 2**20 if not request_missing else None,
                     "llm_calls": len(request_rounds), "thinking_rounds": len(durations), "D_llm_s": total,
                     "mean_round_s": total / len(durations), "api_attempts": len(request_attempts),
                     "raw_api_attempt_s": sum(c["duration_s"] for c in request_attempts),
                     "incomplete_response_streams": sum(not c["stream_complete"] for c in request_attempts),
                     "timing_is_estimate": False, "feedback_phases": len(phases),
                     "business_success": capture["business_success"], "original_trace": str(directory)})
        intervals.extend(request_rounds)
        attempts.extend(request_attempts)
        missing.extend(request_missing)
        for path in (directory / "rounds.json", directory / "result.json", service):
            evidence[str(path)] = digest(path)
    selected = [r for r in rows if r["stateful_plotted"]]
    state_selected = [r for r in selected if r["state_complete"]]
    assert len(rows) == len({r["task"] for r in rows}) == 213
    assert not missing and len(selected) == len(state_selected) == 208
    assert len(attempts) == len({c["api_call_id"] for c in attempts}) == 2191
    assert len(intervals) == 2144
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, values in (("requests", rows), ("model-intervals", intervals), ("api-attempts", attempts)):
        with (OUTPUT / (name + ".csv")).open("w", newline="") as stream:
            fields = list(dict.fromkeys(key for row in values for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
    plot_rounds(selected, OUTPUT / "llm-round-time")
    plot_state(state_selected, OUTPUT / "state-vs-llm")
    provenance = {"model": "OMP + " + MODEL, "source_indices": {str(p): digest(p) for p in (BASE, RECOVERY)},
                  "requests": len(rows), "recovery_replacements": len(replacements),
                  "plotted": {"llm_round_time": len(selected), "state_vs_llm": len(state_selected)},
                  "excluded_stateless": len(rows) - len(selected),
                  "workloads_plotted": dict(Counter(r["workload"] for r in selected)), "colors": COLORS,
                  "S": "All agent Tool logical state read bytes plus write bytes, including repeated accesses; verifier Tool calls excluded.",
                  "D": "Measured upstream HTTP attempt durations, summed within each model decision including retries; overlapping calls use max and count once.",
                  "mean": "Total LLM attempt time divided by successful assistant decision count; failed attempts are attached to the following recovered response rather than counted as new rounds.",
                  "timing_is_estimate": False, "api_attempts": len(attempts), "model_decisions": len(intervals),
                  "raw_api_attempt_s": sum(c["duration_s"] for c in attempts),
                  "incomplete_response_streams": sum(not c["stream_complete"] for c in attempts),
                  "requests_with_parallel_llm": sum(r["llm_calls"] > r["thinking_rounds"] for r in rows),
                  "business_success": dict(Counter(r["business_success"] for r in rows)),
                  "preaccess_rejection_proofs": proofs, "incomplete_state_observations": missing,
                  "input_sha256": evidence,
                  "source_sha256": {str(p): digest(p) for p in (Path(__file__), ROOT / "experiments/e3/plot_codex_luna.py",
                      ROOT / "experiments/e3/plot_llm_round_time.py", ROOT / "experiments/e3/plot_state_vs_llm.py")},
                  "limits": ["API latency includes network/relay overhead, not GPU-only reasoning time.",
                             "Two requests contain terminated response streams followed by successful retries; measured failed-attempt durations are included, not relabeled as complete generations.",
                             "Final recovery traces replace 28 baseline requests. Some recovery prompts, timeouts and sampling settings changed; see OMP_CAPTURE.md and resolution-summary.json.",
                             "Feedback phases and business failures remain included. Preflight and superseded executions are excluded."],
                  "model_calls": 0, "cloud_calls": 0}
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({k: v for k, v in provenance.items() if k not in {
        "input_sha256", "source_sha256", "preaccess_rejection_proofs"}}, indent=2))


if __name__ == "__main__":
    main()
