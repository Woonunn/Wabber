"""Checks for frozen cloud replay selection and output comparison."""

import unittest

from experiments.e3.cloud_replay import equivalent, execution_trace, normalized
from experiments.e3.cloud_replay_report import price, threshold


class CloudReplayTests(unittest.TestCase):
    def test_cloud_trace_keeps_real_span_order_and_original_business_failure(self):
        receipt = {'uid': 'u', 'task': 't', 'harness': 'deepseek-harness', 'model': 'deepseek-v4.1-flash',
            'provider': 'aws_lambda', 'business_passed': False, 'success': True, 'directory': '/capture/t',
            'invocation_spans': [{'id': 'tool', 'start_ns': 20}], 'wait_spans': [{'id': 'wait', 'start_ns': 10}]}
        trace = execution_trace(receipt)
        self.assertEqual([s['id'] for s in trace['spans']], ['wait', 'tool'])
        self.assertFalse(trace['business_passed'])
        self.assertTrue(trace['replay_success'])
        self.assertEqual(trace['model_calls'], 0)

    def test_nested_json_and_workspace_binding(self):
        expected = normalized('{"values": [1.0, 2.0]}', ())
        self.assertTrue(equivalent({"values": [1.0 + 1e-10, 2.0]}, expected))
        self.assertFalse(equivalent({"values": [1.1, 2.0]}, expected))
        self.assertFalse(equivalent({"values": [1.0]}, expected))
        self.assertFalse(equivalent({"isError": True}, {"isError": False}))
        self.assertFalse(equivalent(True, 1))
        self.assertEqual(normalized({"id": "1234"}, ()), {"id": "1234"})
        self.assertEqual(normalized("Read /old/root/a.txt", ("/old/root",)), "Read ${WORKSPACE}/a.txt")

    def test_threshold_reports_exceptions_instead_of_assuming_separability(self):
        rows = [{"key": "low", "rho_MiB_s": 1, "winner": "ali_fc"},
                {"key": "high", "rho_MiB_s": 100, "winner": "ali_agentrun"}]
        fit = threshold(rows)
        self.assertEqual(fit["accuracy"], 1)
        self.assertGreater(fit["rho_MiB_s"], 1)
        self.assertLess(fit["rho_MiB_s"], 100)
        fit = threshold(rows + [{"key": "counterexample", "rho_MiB_s": 1, "winner": "ali_agentrun"}])
        self.assertEqual(fit["correct"], 2)
        self.assertEqual(len(fit["exceptions"]), 1)

    def test_missing_native_usage_never_becomes_a_zero_cost(self):
        row = {"provider": "ali_fc", "uid": "u", "task": "task", "tool_calls": 1,
               "native_request_ids": ["missing-tool"], "initialize": {"provider_request_id": "missing-init"},
               "verification": {"provider_request_id": "missing-verify"}, "tool_responses": [],
               "started_epoch_s": 0, "completed_epoch_s": 1}
        result = price(row, {"cpu": 2, "memory_mb": 4096, "disk_mb": 10240}, {})
        self.assertIsNone(result["total_cny"])
        self.assertTrue(result["missing"])

    def test_state_baseline_can_separate_identical_rho_values(self):
        rows = [{"key": "a", "rho_MiB_s": 1, "S_total_MiB": 10, "winner": "ali_fc"},
                {"key": "b", "rho_MiB_s": 1, "S_total_MiB": 100, "winner": "ali_agentrun"}]
        self.assertEqual(threshold(rows)["accuracy"], .5)
        self.assertEqual(threshold(rows, "S_total_MiB")["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
