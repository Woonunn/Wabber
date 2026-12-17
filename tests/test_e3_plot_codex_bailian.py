"""Missing state measurements must not turn into zero-byte successful observations."""

import unittest

from experiments.e3.plot_codex_bailian import tool_measurements


class MeasurementTests(unittest.TestCase):
    def test_backend_state_and_customer_timings_are_separate(self):
        task = {"id": "task", "workload": "Retail"}
        records = [{"kind": "tool", "key": "one", "duration_s": .02, "error": None,
                    "logical_state": {"complete": True, "accesses": [
                        {"operation": "read", "bytes": 12}, {"operation": "write", "bytes": 4}]}},
                   {"kind": "tool_timing", "key": "one", "tool_name": "modify", "category": "backend_tool",
                    "duration_s": .03, "started_ns": 1, "ended_ns": 2, "error_type": None},
                   {"kind": "tool_timing", "key": "two", "tool_name": "speak_to_user", "category": "customer_simulation",
                    "duration_s": 2, "started_ns": 2, "ended_ns": 3, "error_type": None}]
        rows, accesses, complete = tool_measurements(records, task)
        self.assertTrue(complete)
        self.assertEqual((rows[0]['S_read_bytes'], rows[0]['S_write_bytes']), (12, 4))
        self.assertIsNone(rows[1]['S_read_bytes'])
        self.assertEqual(sum(a['bytes'] for a in accesses), 16)
        rows, _, complete = tool_measurements(records[1:], task)
        self.assertFalse(complete)
        self.assertIsNone(rows[0]['S_read_bytes'])


if __name__ == '__main__':
    unittest.main()
