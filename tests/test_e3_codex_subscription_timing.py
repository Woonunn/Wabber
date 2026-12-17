"""Native response timing must match the requested model, effort and receipts."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.e3.codex_subscription_timing import native_decisions, response_calls


class SubscriptionTimingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.call = {"api_call_id": "span", "model": "gpt-6.1-sol", "status": {"code": 0},
            "started_ns": 1_000_000_000, "ended_ns": 2_000_000_000, "duration_s": 1,
            "transport": "responses_websocket", "warmup": False}
        self.rollout = [
            {"type": "turn_context", "timestamp": "1970-01-01T00:00:01Z",
             "payload": {"turn_id": "turn", "model": "gpt-6.1-sol", "effort": "high"}},
            {"type": "response_item", "timestamp": "1970-01-01T00:00:01.500Z",
             "payload": {"type": "function_call", "call_id": "tool", "name": "read", "arguments": "{}"}},
            {"type": "token_usage_record", "timestamp": "1970-01-01T00:00:02Z",
             "payload": {"turn_id": "turn", "response_id": "response"}},
            {"type": "response_item", "timestamp": "1970-01-01T00:00:02.100Z",
             "payload": {"type": "function_call_output", "call_id": "tool", "output": "original"}}]
        (self.folder / "llm-api-summary.json").write_text(json.dumps({"complete": True, "generation_api_calls": 1}))

    def normalize(self):
        (self.folder / "llm-api-calls.jsonl").write_text(json.dumps(self.call))
        (self.folder / "rollout.jsonl").write_text("\n".join(map(json.dumps, self.rollout)))
        return response_calls(self.folder, "gpt-6.1-sol", "high")

    def test_native_time_and_output_are_preserved_without_inventing_http_status(self):
        calls = self.normalize()
        self.assertEqual(calls[0]["duration_s"], 1)
        self.assertIsNone(calls[0]["http_status"])
        joined = native_decisions(self.rollout, calls)
        self.assertEqual(joined[0]["frozen_output"]["calls"][0]["native_output"], "original")

    def test_wrong_reasoning_effort_is_rejected(self):
        self.rollout[0]["payload"]["effort"] = "low"
        with self.assertRaises(AssertionError):
            self.normalize()

    def test_failed_native_span_is_rejected(self):
        self.call["status"]["code"] = 2
        with self.assertRaises(AssertionError):
            self.normalize()

    def test_missing_response_receipt_is_rejected(self):
        self.rollout = [r for r in self.rollout if r["type"] != "token_usage_record"]
        with self.assertRaises(AssertionError):
            self.normalize()

    def test_response_timestamp_must_match_span(self):
        self.rollout[2]["timestamp"] = "1970-01-01T00:00:05Z"
        with self.assertRaises(AssertionError):
            self.normalize()


if __name__ == "__main__":
    unittest.main()
