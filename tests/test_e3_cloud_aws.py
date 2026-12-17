"""AWS replay uses attributable native usage and preserves the Aliyun receipt schema."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from atsuite.runtime import InvocationResult, RuntimeSession
from experiments.e3.cloud_replay import measure
from experiments.e3.cloud_replay_aws import merge_records, price_aws


class AWSReplayTests(unittest.TestCase):
    def test_supplement_merge_preserves_old_execution_and_updates_only_same_uid(self):
        old = {"model": "m", "task": "old", "provider": "aws_lambda", "uid": "old-uid", "cost": 1}
        new = {**old, "task": "new", "uid": "new-uid", "cost": 2}
        self.assertEqual(merge_records([old], [new]), [old, new])
        refreshed = {**new, "cost": 3}
        self.assertEqual(merge_records([old, new], [refreshed]), [old, refreshed])
        with self.assertRaises(ValueError):
            merge_records([old], [{**old, "uid": "another-execution"}])

    def row(self, provider):
        return {"provider": provider, "uid": "u", "task": "t", "started_epoch_s": 1,
                "completed_epoch_s": 4, "initialize": {"provider_request_id": "init"},
                "verification": {"provider_request_id": "verify"}, "tool_responses": [
                    {"response": {"provider_request_id": "tool", "result": {"state_sync": {"load_ms": 1,
                        "load_bytes": 10, "save_bytes": 20, "total_ms": 3}}}}]}

    def test_lambda_native_report_currency_and_storage_operations(self):
        row = self.row("aws_lambda")
        index = {rid: [{"message": f"REPORT RequestId: {rid}\tDuration: 100.00 ms\tBilled Duration: 101 ms\tMemory Size: 3008 MB\tMax Memory Used: 200 MB"}]
                 for rid in ["init", "tool", "verify"]}
        result = price_aws(row, {"memory_mb": 3008, "disk_mb": 2048}, index, {"rates": {"USD": 6.5}})
        self.assertFalse(result["missing"])
        self.assertGreater(result["total_usd"], 0)
        self.assertAlmostEqual(result["total_cny"], result["total_usd"] * 6.5)
        self.assertAlmostEqual(result["total_cny"], sum(line["amount"] for line in result["lines"]))
        self.assertTrue(all(line["currency"] == "CNY" for line in result["lines"]))
        self.assertTrue(all(line["currency"] == "USD" for line in result["native_lines"]))
        self.assertIsInstance(result["native_metrics"], list)
        self.assertEqual(result["native_usage"]["writer_lock_puts"], 1)
        self.assertEqual(result["native_usage"]["snapshot_reads"], 1)
        del index["tool"]
        self.assertIsNone(price_aws(row, {"memory_mb": 3008, "disk_mb": 2048}, index,
                                   {"rates": {"USD": 6.5}})["total_usd"])

    def test_agentcore_requires_successful_release_and_usage_tail(self):
        row = self.row("aws_agentcore")
        row.update(session={"provider_session_id": "s"}, release_receipts=[
            {"provider_session_id": "s", "http_status": 200, "closed_epoch_s": 4}])
        payload = {"event_timestamp": 4001, "attributes": {"session.id": "s", "time_elapsed_seconds": 3},
                   "metrics": {"agent.runtime.vcpu.hours.used": .001, "agent.runtime.memory.gb_hours.used": .002}}
        index = {"s": [{"message": json.dumps(payload)}]}
        result = price_aws(row, {"name": "runtime"}, index, {"rates": {"USD": 6.5}})
        self.assertFalse(result["missing"])
        self.assertAlmostEqual(result["total_usd"], .001 * .0895 + .002 * .00945)
        payload["event_timestamp"] = 3999
        pending = price_aws(row, {"name": "runtime"}, {"s": [{"message": json.dumps(payload)}]},
                            {"rates": {"USD": 6.5}})
        self.assertIsNone(pending["total_usd"])
        self.assertIn("AgentCore termination-tail usage pending", pending["missing"])
        row["release_receipts"] = []
        self.assertIsNone(price_aws(row, {"name": "runtime"}, index, {"rates": {"USD": 6.5}})["total_usd"])

    def test_agentcore_lazy_session_id_is_preserved_in_common_receipt(self):
        class Runtime:
            def connect(self, config):
                pass

            def open_session(self, target, uid):
                return RuntimeSession(uid=uid, target_id=target.target_id)

            def invoke(self, request):
                return InvocationResult(status="ok", provider_request_id=request.tool_name,
                    result={"initialized": True, "ok": True}, provider_metadata={"session_id": "native-session"})

            def cleanup_run(self, uid):
                return [{"provider_session_id": "native-session", "http_status": 200, "closed_epoch_s": 4}]

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "trace"
            source.mkdir()
            (source / "replay.json").write_text(json.dumps({"measurement": {"customer_wait_s": 0}, "tool_bindings": {}}))
            (source / "trace.atg.json").write_text(json.dumps({"nodes": [
                {"id": 0, "type": "start", "name": "start", "time": 0, "output": None, "edge_to": []}]}))
            row = {"directory": str(source), "key": "model--t", "task": "t", "workload": "ScientificComputation", "D_llm_s": 0,
                   "harness": "codex", "model": "model", "business_passed": True}
            with (patch("experiments.e3.cloud_replay.create_runtime_adapter", return_value=Runtime()) as adapter,
                  patch("atsuite.invoker.run_node")):
                receipt = measure(row, "aws_agentcore", {"name": "r", "endpoint": "https://example.invalid"},
                                  Path(directory) / "results", skip_waits=True)
            self.assertTrue(receipt["success"], receipt)
            self.assertEqual(receipt["session"]["provider_session_id"], "native-session")
            adapter.assert_called_once_with("aws_agentcore", "session")


if __name__ == "__main__":
    unittest.main()
