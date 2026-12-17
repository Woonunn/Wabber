"""Failed intermediate calls stay visible and cannot bypass the original state checks."""

import copy
import unittest

from experiments.e3.export_codex_deepseek import error_aware_atg
from experiments.e3.convert_codex_traces import validate_atg
from tests import test_e3_convert_codex_traces as fixtures


class ErrorExportTest(unittest.TestCase):
    def test_error_node_output_timing_and_source_are_preserved(self):
        request, tools, clocks = fixtures.ConversionTests().fixture()
        tools[0].update(error="invalid media type", result={"tool_error": "invalid media type"})
        original = copy.deepcopy(tools)
        graph = error_aware_atg([request], tools, clocks, [], "/old", "task")
        backend = [n for n in graph["nodes"] if n["type"] == "tool_use"]
        self.assertEqual(len(backend), 2)
        self.assertEqual(backend[0]["metadata"]["captured_error"], "invalid media type")
        self.assertEqual(backend[0]["output"], tools[0]["result"])
        self.assertEqual(backend[0]["time"], 100)
        self.assertEqual(graph["measurement"]["candidate_D_s"], 10)
        self.assertEqual(tools, original)

    def test_error_does_not_excuse_missing_state_observation(self):
        request, tools, clocks = fixtures.ConversionTests().fixture()
        tools[0].update(error="invalid media type", logical_state={"complete": False})
        with self.assertRaises(AssertionError):
            error_aware_atg([request], tools, clocks, [], "/old", "task")

    def customer_fixture(self):
        request, tools, clocks = fixtures.ConversionTests().fixture()
        request["frozen_output"]["calls"].insert(1, {
            "call_id": "customer", "name": "speak_to_user", "args": {"message": "Please confirm."},
            "released_ns": 6_000_000_000, "native_output": {"message": "yes"}})
        clocks.append({"key": "customer-key", "tool_name": "speak_to_user", "category": "customer_simulation",
            "started_ns": 6_000_000_000, "ended_ns": 6_500_000_000, "duration_s": .5, "error_type": None})
        customers = [{"started_ns": 6_100_000_000, "ended_ns": 6_400_000_000, "duration_s": .3,
                      "dialogue": {"agent_message": "Please confirm.", "user_message": "yes"}}]
        return request, tools, clocks, customers

    def test_native_customer_wait_is_preserved_once_and_is_not_a_backend_tool(self):
        request, tools, clocks, customers = self.customer_fixture()
        original = copy.deepcopy((request, tools, clocks, customers))
        graph = error_aware_atg([request], tools, clocks, customers, "/old", "task")
        validate_atg(graph)
        self.assertEqual(graph["measurement"]["candidate_D_s"], 10)
        self.assertEqual(graph["measurement"]["tool_calls"], 2)
        self.assertAlmostEqual(graph["measurement"]["customer_wait_s"], .3)
        self.assertEqual(sum(e["interval"] for n in graph["nodes"] for e in n["edge_to"]), 300)
        backend = [n for n in graph["nodes"] if n["type"] == "tool_use"]
        self.assertEqual(len(backend), 2)
        wait = next(n for n in graph["nodes"] if n.get("metadata", {}).get("call_id") == "customer")
        self.assertEqual(wait["type"], "start")
        self.assertEqual(wait["output"], {"message": "yes"})
        self.assertEqual(wait["metadata"]["release_observed_ns"], 6_000_000_000)
        self.assertEqual((request, tools, clocks, customers), original)

    def test_customer_call_must_match_the_recorded_dialogue(self):
        request, tools, clocks, customers = self.customer_fixture()
        customers[0]["dialogue"]["agent_message"] = "Different message"
        with self.assertRaises(AssertionError):
            error_aware_atg([request], tools, clocks, customers, "/old", "task")


if __name__ == "__main__":
    unittest.main()
