"""Join native subscribed Codex WebSocket spans to completed response receipts."""

import json
import math
from pathlib import Path

from experiments.e3.codex_api_timing import TimingCollector, summarize
from experiments.e3.convert_codex_traces import timestamp_ns
from experiments.e3.plot_codex_bailian import events


class SubscriptionTimingCollector(TimingCollector):
    """Keep complete recorded spans when only the local OTLP acknowledgement fails."""

    def finish(self, clean_exit: bool) -> dict:
        report = super().finish(clean_exit)
        errors = report["collector_errors"]
        if errors and all("Broken pipe" in error or "Connection reset by peer" in error for error in errors):
            _, verified = summarize(self.spans, report["recorded_model_responses"], clean_exit)
            report.update(verified)
            report["collector_ack_errors"] = errors
            report["coverage_basis"] = "All native response spans and response receipts matched despite failed local OTLP acknowledgements."
            (self.output / "llm-api-summary.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


def response_calls(folder: Path, model: str, effort: str, offset: int = 0) -> list[dict]:
    """Require matching turn/model/effort and bracketed, ordered completed responses."""
    report = json.loads((folder / "llm-api-summary.json").read_text())
    assert report["complete"] is True, "Incomplete native WebSocket timing coverage"
    calls = [call for call in events(folder / "llm-api-calls.jsonl") if call["warmup"] is False]
    rollout = events(folder / "rollout.jsonl")
    context = [row["payload"] for row in rollout if row["type"] == "turn_context"][-1]
    assert context["model"] == model and context["effort"] == effort
    receipts = [row for row in rollout if row["type"] == "token_usage_record"
                and row["payload"]["turn_id"] == context["turn_id"]]
    assert len(calls) == len(receipts) == report["generation_api_calls"] > 0
    assert len({row["payload"]["response_id"] for row in receipts}) == len(receipts)
    result = []
    for number, (call, receipt) in enumerate(zip(calls, receipts)):
        assert call["model"] == model and call["transport"] == "responses_websocket"
        assert call["status"].get("code", 0) == 0
        start, end, recorded = call["started_ns"], call["ended_ns"], timestamp_ns(receipt["timestamp"])
        assert start <= end and math.isfinite(call["duration_s"])
        assert math.isclose(call["duration_s"], (end - start) / 1e9, abs_tol=1e-9)
        assert start <= recorded + 1_000_000 and abs(recorded - end) <= 2_000_000_000
        if number + 1 < len(calls):
            assert end <= calls[number + 1]["started_ns"]
            assert recorded <= calls[number + 1]["started_ns"] + 1_000_000
        result.append({**call, "round": offset + number + 1, "attempt": 1,
            "http_status": None, "stream_complete": True, "native_completion_verified": True,
            "response_metadata": {"id": receipt["payload"]["response_id"], "model": model, "status": "completed"},
            "response_mapping_basis": "Ordered per-turn native response receipts, timestamp-bracketed against complete WebSocket spans."})
    return result


def native_decisions(rollout: list[dict], api: list[dict]) -> list[dict]:
    """Keep original native calls/outputs while validating actual WebSocket success."""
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
            assert item["response_id"] not in decisions
            decisions[item["response_id"]] = {"calls": calls, "messages": messages}
            calls, messages = [], []
    assert not calls and len(decisions) == len(api)
    result = []
    for request in api:
        assert request["transport"] == "responses_websocket" and request["http_status"] is None
        assert request["native_completion_verified"] is True and request["stream_complete"] is True
        assert request["status"].get("code", 0) == 0 and request["attempt"] == 1
        decision = decisions.pop(request["response_metadata"]["id"])
        for call in decision["calls"]:
            call["native_output"] = outputs.pop(call["call_id"])
        result.append({**request, "frozen_output": decision})
    assert not outputs and not decisions
    return result
