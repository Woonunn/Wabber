"""Native spans survive independently of the process executing heavy SDK tools."""

import http.client
import json
import os
import tempfile
import unittest
from pathlib import Path

from experiments.e3.codex_subscription_collector import ProcessTimingCollector


class ProcessCollectorTest(unittest.TestCase):
    def test_receiver_is_a_separate_process_and_requires_response_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            collector = ProcessTimingCollector(folder)
            self.assertNotEqual(collector.process.pid, os.getpid())
            span = {"name": "responses_websocket.stream_request", "traceId": "trace", "spanId": "span",
                "startTimeUnixNano": "1000000000", "endTimeUnixNano": "2000000000", "attributes": [
                    {"key": "websocket.warmup", "value": {"boolValue": False}},
                    {"key": "model", "value": {"stringValue": "gpt-6.1-sol"}}]}
            body = {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}
            connection = http.client.HTTPConnection("127.0.0.1", collector.port)
            connection.request("POST", "/v1/traces", json.dumps(body), {"Content-Type": "application/json"})
            self.assertEqual(connection.getresponse().status, 200)
            connection.close()
            rows = [{"type": "turn_context", "payload": {"turn_id": "turn"}},
                    {"type": "token_usage_record", "payload": {"turn_id": "turn", "response_id": "response"}}]
            (folder / "rollout.jsonl").write_text("\n".join(map(json.dumps, rows)))
            result = collector.finish(True)
            self.assertTrue(result["complete"])
            self.assertEqual(result["generation_api_calls"], 1)
            self.assertEqual(result["llm_api_total_s"], 1)
            self.assertEqual(collector.process.poll(), 0)


if __name__ == "__main__":
    unittest.main()
