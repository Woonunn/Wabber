"""Measured OMP retry time belongs to a model decision, not an extra round."""

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3.plot_codex_luna import tool_state
from experiments.e3.plot_omp_qwen import MODEL, measured_rounds


class OmpPlotTests(unittest.TestCase):
    def fixture(self, root, windows):
        calls, events = [], []
        for i, (start, end, complete) in enumerate(windows):
            call = {"api_call_id": str(i), "model": MODEL, "source": "upstream_http_stream_proxy",
                    "started_ns": int(start * 1e9), "ended_ns": int(end * 1e9),
                    "started_utc": datetime.fromtimestamp(start, UTC).isoformat(),
                    "ended_utc": datetime.fromtimestamp(end, UTC).isoformat(),
                    "duration_s": end - start, "stream_complete": complete}
            calls.append(call)
            events.extend([{"event": "start", **call}, {"event": "end", **call}])
        for name, values in (("llm-api-calls", calls), ("llm-api-events", events)):
            (root / (name + ".jsonl")).write_text("".join(json.dumps(c) + "\n" for c in values))

    def test_failed_http_attempt_adds_time_but_not_another_decision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, [(1, 3, False), (4, 8, True), (20, 23, True)])
            messages = [{"model": MODEL, "stopReason": reason, "completedAt": end}
                        for reason, end in [("error", 3100), ("toolUse", 8100), ("stop", 23100)]]
            rounds, attempts = measured_rounds(root, messages)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(len(rounds), 2)
            self.assertEqual([r["duration_s"] for r in rounds], [6, 3])
            self.assertEqual(rounds[0]["incomplete_response_streams"], 1)
            (root / "llm-api-events.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "boundaries"):
                measured_rounds(root, messages)

    def test_parallel_attempts_use_max(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, [(1, 9, True), (1, 11, True), (14, 18, True)])
            messages = [{"model": MODEL, "stopReason": "stop", "completedAt": end} for end in [11100, 18100]]
            rounds, _ = measured_rounds(root, messages)
            self.assertEqual([r["duration_s"] for r in rounds], [10, 4])

    def test_bootstrap_guard_has_no_state_only_before_business_execution(self):
        call = {"id": "call", "tool": "read", "result": {"_meta": {"atsuite": {
            "request_id": "r", "run_id": "u", "logical_state": {}}}}}
        proof = {"event": "tool_execution", "request_id": "r", "run_id": "u", "tool_name": "read",
                 "error": "State bootstrap is disabled for closed Trace replay",
                 "traceback": 'with runtime.execution( runtime.observe_logical_state( raise ValueError("State bootstrap is disabled for closed Trace replay")'}
        self.assertEqual(tool_state(call, [proof])[0], [])
        proof["traceback"] += " result = self.func(**call_args)"
        with self.assertRaisesRegex(ValueError, "Missing complete state"):
            tool_state(call, [proof])


if __name__ == "__main__":
    unittest.main()
