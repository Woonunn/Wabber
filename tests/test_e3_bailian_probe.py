"""Probe selection and stability checks must not accept partial business results."""

import unittest

from experiments.e3.bailian_probe import TASK_IDS, bailian_request, select_tasks, success


class BailianProbeTests(unittest.TestCase):
    def test_text_tool_outputs_keep_all_text_and_call_ids_without_reasoning_mapping(self):
        payload = {"reasoning": {"effort": "high"}, "enable_thinking": True, "input": [
            {"type": "function_call_output", "call_id": "call_7", "output": [
                {"type": "input_text", "text": "Output:"}, {"type": "input_text", "text": "actual result"}]}]}
        bailian_request(payload)
        self.assertNotIn("reasoning", payload)
        self.assertTrue(payload['enable_thinking'])
        self.assertEqual(payload['input'][0], {"type": "function_call_output", "call_id": "call_7",
                                              "output": "Output:\nactual result"})
        with self.assertRaises(ValueError):
            bailian_request({"input": [{"type": "function_call_output", "output": [{"type": "input_image"}]}]})

    def test_selection_ignores_pool_order_and_preserves_the_four_hard_cases(self):
        tasks = [{"id": identity, "workload": "Filesystem" if identity.startswith("filesystem") else "Retail"}
                 for identity in reversed(TASK_IDS)]
        self.assertEqual([t["id"] for t in select_tasks(tasks)], list(TASK_IDS))

    def test_db_success_requires_customer_termination_and_tracking_information(self):
        task = {"workload": "Retail", "official_task": {"evaluation_criteria": {"communicate_info": ["123456"]}}}
        row = {"validation": {"ok": True, "user_stopped": True}, "error": None, "D_complete": True, "tool_calls": 3}
        self.assertFalse(success(row, task, [])['success'])
        self.assertFalse(success(row, task, [{"role": "assistant", "content": "123456"}])['success'])
        dialogue = [{"role": "user", "content": "Tracking number: 123456"}]
        self.assertTrue(success(row, task, dialogue)['success'])
        row['validation']['user_stopped'] = False
        self.assertFalse(success(row, task, dialogue)['success'])
        row['validation']['user_stopped'] = True
        row['D_complete'] = False
        self.assertFalse(success(row, task, dialogue)['success'])


if __name__ == "__main__":
    unittest.main()
