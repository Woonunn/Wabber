"""Native response rounds exclude wrapper waits and preserve observed Tool state."""

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3.codex_api_timing import summarize
from experiments.e3.plot_codex_luna import measured_calls, model_gaps, tool_envelope, tool_state
from experiments.e3.plot_llm_round_time import thinking_round_durations


def event(timestamp, kind, **payload):
    return {"timestamp": datetime.fromtimestamp(timestamp, UTC).isoformat(),
            "type": kind, "payload": payload}


class NativeTimingTests(unittest.TestCase):
    def test_measured_spans_exclude_warmup_merge_parallel_and_reject_modified_times(self):
        raw = [{"name": "responses_websocket.stream_request", "traceId": "trace", "spanId": str(i),
                "startTimeUnixNano": str(int(start * 1e9)), "endTimeUnixNano": str(int(end * 1e9)),
                "attributes": {"websocket.warmup": warmup, "model": "gpt-6-luna"}}
               for i, (start, end, warmup) in enumerate([(0.5, 0.8, True), (1, 9, False),
                                                        (1, 11, False), (12, 16, False)])]
        calls, summary = summarize(raw, 3, True)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "otel-spans.jsonl").write_text("".join(json.dumps(c) + "\n" for c in raw))
            (root / "llm-api-calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
            (root / "llm-api-summary.json").write_text(json.dumps(summary))
            generation = measured_calls(root)
            self.assertEqual(len(generation), 3)
            durations = thinking_round_durations(generation)
            self.assertEqual(durations, [10, 4])
            self.assertEqual(sum(durations) / len(durations), 7)
            calls[-1]["ended_ns"] += 1
            (root / "llm-api-calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
            with self.assertRaisesRegex(ValueError, "Invalid native API duration"):
                measured_calls(root)

    def test_eight_responses_average_12_5_seconds_excluding_long_tool_waits(self):
        events = [event(1000, "event_msg", type="item_completed",
                        item={"type": "UserMessage"}, completed_at_ms=1_000_000)]
        start = 1000
        for i in range(8):
            end = start + 12.5
            events.append(event(end, "token_usage_record", response_id=str(i)))
            if i < 7:
                events.extend([event(end, "response_item", type="custom_tool_call", call_id=str(i)),
                               event(end + 50, "response_item", type="custom_tool_call_output", call_id=str(i))])
                start = end + 50
        durations = thinking_round_durations(model_gaps(events))
        self.assertEqual(len(durations), 8)
        self.assertEqual(sum(durations), 100)
        self.assertEqual(sum(durations) / len(durations), 12.5)
        events.append(event(start + 13, "token_usage_record", response_id="extra"))
        with self.assertRaisesRegex(ValueError, "response count"):
            model_gaps(events)

    def test_parallel_model_calls_use_max_and_count_once(self):
        calls = [{"started_utc": datetime.fromtimestamp(start, UTC).isoformat(),
                  "ended_utc": datetime.fromtimestamp(end, UTC).isoformat(), "duration_s": end - start}
                 for start, end in [(0, 8), (0, 10), (11, 15)]]
        self.assertEqual(thinking_round_durations(calls), [10, 4])


class NativeStateTests(unittest.TestCase):
    def test_nested_metadata_and_preaccess_timeout_require_original_evidence(self):
        accesses = [{"object_id": "note", "operation": "read", "bytes": 5},
                    {"object_id": "note", "operation": "write", "bytes": 7}]
        envelope = {"_meta": {"atsuite": {"request_id": "r", "run_id": "u",
                                         "logical_state": {"complete": True, "accesses": accesses}}}}
        nested = {"content": [{"type": "text", "text": json.dumps(envelope)}]}
        self.assertEqual(tool_envelope(nested), envelope)
        call = {"id": "call", "tool": "write", "result": nested}
        self.assertEqual(tool_state(call, []), (accesses, None))
        envelope["_meta"]["atsuite"]["logical_state"] = {}
        call["result"] = envelope
        with self.assertRaisesRegex(ValueError, "Missing complete state"):
            tool_state(call, [])
        proof = {"event": "tool_execution", "request_id": "r", "run_id": "u", "tool_name": "write",
                 "status": "timeout", "error": "MCP Session state access timed out",
                 "traceback": "with runtime.execution( runtime.observe_logical_state( in _mcp_execution stack.enter_context(lock.hold( in hold"}
        observed, certificate = tool_state(call, [proof])
        self.assertEqual(observed, [])
        self.assertEqual(certificate["service_event"], proof)
        proof["request_id"] = "other-call"
        with self.assertRaisesRegex(ValueError, "Missing complete state"):
            tool_state(call, [proof])

    def test_truncated_state_metadata_remains_unknown(self):
        truncated = {"content": [{"type": "text", "text": '{"_meta":{"atsuite": …208594 chars truncated…'}]}
        with self.assertRaises(ValueError):
            tool_envelope(truncated)

    def test_wrong_session_rejection_is_zero_only_before_the_business_function(self):
        error = "MCP execution environment belongs to another Session; route this uid to its own environment"
        call = {"id": "call", "tool": "read_file", "result": {"_meta": {"atsuite": {
            "request_id": "r", "run_id": "u", "logical_state": {}}}}}
        proof = {"event": "tool_execution", "request_id": "r", "run_id": "u", "tool_name": "read_file",
                 "status": "error", "error": error,
                 "traceback": 'with runtime.execution( runtime.observe_logical_state( in _mcp_execution raise ValueError("' + error + '")'}
        self.assertEqual(tool_state(call, [proof])[0], [])
        proof["traceback"] += " result = self.func(**call_args)"
        with self.assertRaisesRegex(ValueError, "Missing complete state"):
            tool_state(call, [proof])


if __name__ == "__main__":
    unittest.main()
