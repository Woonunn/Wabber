"""Observed code-mode graphs must retain actual LLM/tool overlap and scripts."""

import unittest

from experiments.e3 import capture_codex_deepseek as deepseek
from experiments.e3 import capture_codex_sol as sol
from experiments.e3.export_codex_sol import measured_atg, native_decisions


class CaptureSettingsTest(unittest.TestCase):
    def test_failed_sol_export_restores_deepseek_settings(self):
        self.assertEqual(deepseek.MODEL, "deepseek-v4.1-flash")
        original = deepseek.OUTPUT, deepseek.native_decisions, deepseek.build_atg
        with self.assertRaisesRegex(ValueError, "invalid trace"):
            with sol.sol_capture(native_decisions, measured_atg) as capture:
                self.assertEqual((capture.MODEL, capture.OUTPUT), (sol.MODEL, sol.OUTPUT))
                self.assertIs(capture.native_decisions, native_decisions)
                self.assertIs(capture.build_atg, measured_atg)
                raise ValueError("invalid trace")
        self.assertEqual(deepseek.MODEL, "deepseek-v4.1-flash")
        self.assertEqual((deepseek.OUTPUT, deepseek.native_decisions, deepseek.build_atg), original)


def request(start, end, identity):
    return {"api_call_id": identity, "started_ns": int(start * 1e9), "ended_ns": int(end * 1e9),
            "duration_s": end - start, "round": 1, "response_metadata": {"id": identity},
            "frozen_output": {"calls": [], "control_calls": [], "messages": []}}


def tool(start, end):
    observed = {"key": "tool", "tool_name": "read", "args": {}, "result": "original", "error": None,
                "duration_s": end - start, "logical_state": {"complete": True, "accesses": []}}
    timing = {"key": "tool", "category": "backend_tool", "started_ns": int(start * 1e9),
              "ended_ns": int(end * 1e9), "duration_s": end - start}
    return observed, timing


class ObservedGraphTest(unittest.TestCase):
    def test_llm_and_nested_tool_overlap_is_not_serialized(self):
        observed, timing = tool(2, 5)
        graph = measured_atg([request(0, 10, "one")], [observed], [timing], [], "/old", "task")
        completion = {}
        incoming = {}
        for node in graph["nodes"]:
            completion[node["id"]] = incoming.get(node["id"], 0) + node["time"]
            for edge in node["edge_to"]:
                incoming[edge["id"]] = max(incoming.get(edge["id"], 0), completion[node["id"]] + edge["interval"])
        self.assertEqual(completion[graph["nodes"][-1]["id"]], 10000)
        self.assertEqual(graph["measurement"]["candidate_D_s"], 10)
        self.assertEqual(graph["measurement"]["tool_calls"], 1)

    def test_followup_llm_can_run_while_long_tool_is_still_running(self):
        observed, timing = tool(2, 20)
        graph = measured_atg([request(0, 3, "one"), request(4, 5, "wait")], [observed], [timing], [], "/old", "task")
        backend = next(n for n in graph["nodes"] if n["type"] == "tool_use")
        wait = next(n for n in graph["nodes"] if n.get("metadata", {}).get("api_call_id") == "wait")
        self.assertNotIn(wait["id"], [edge["id"] for edge in backend["edge_to"]])

    def test_customer_time_is_separate_and_counted_once(self):
        customer = {"started_ns": 3_000_000_000, "ended_ns": 4_000_000_000, "duration_s": 1}
        graph = measured_atg([request(0, 2, "one"), request(5, 6, "two")], [], [], [customer], "/old", "task")
        self.assertEqual(graph["measurement"]["candidate_D_s"], 3)
        self.assertEqual(sum(e["interval"] for n in graph["nodes"] for e in n["edge_to"]), 1000)

    def test_custom_script_and_output_are_retained(self):
        rollout = [{"type": "response_item", "timestamp": "1970-01-01T00:00:01Z", "payload": {
            "type": "custom_tool_call", "call_id": "js", "name": "exec", "input": 'await tools.read({});'}},
            {"type": "token_usage_record", "payload": {"response_id": "response"}},
            {"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "js", "output": "original"}}]
        api = [{"native_completion_verified": True, "stream_complete": True, "transport": "responses_websocket",
                "status": {"code": 0}, "response_metadata": {"id": "response"}}]
        call = native_decisions(rollout, api)[0]["frozen_output"]["control_calls"][0]
        self.assertEqual(call["script"], 'await tools.read({});')
        self.assertEqual(call["native_output"], "original")


if __name__ == "__main__":
    unittest.main()
