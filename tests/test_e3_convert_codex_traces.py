"""Conversion must preserve types, streaming overlap and strict failure evidence."""

import copy
import unittest
from pathlib import Path

from atsuite.utils import parse_arguments
from experiments.e3.convert_codex_traces import WORKSPACE, bind_trace, build_atg, map_paths, native_decisions


class ConversionTests(unittest.TestCase):
    def fixture(self):
        calls = [{"call_id": "one", "name": "write_file", "args": {"path": "/old/a", "content": "001\n"},
                  "released_ns": 4_000_000_000},
                 {"call_id": "two", "name": "write_file", "args": {"path": "/old/b", "content": "ABC\n\n"},
                  "released_ns": 8_000_000_000}]
        request = {"started_ns": 1_000_000_000, "ended_ns": 11_000_000_000, "duration_s": 10,
                   "api_call_id": "api", "response_metadata": {"id": "response"}, "round": 1,
                   "frozen_output": {"calls": calls, "messages": []}}
        tools = [{"key": call["call_id"], "tool_name": call["name"], "args": call["args"],
                  "result": "ok", "duration_s": .1, "error": None,
                  "logical_state": {"complete": True, "accesses": []}} for call in calls]
        clocks = [{"key": call["call_id"], "category": "backend_tool", "duration_s": .1,
                   "started_ns": call["released_ns"], "ended_ns": call["released_ns"] + 100_000_000} for call in calls]
        return request, tools, clocks

    def test_streaming_does_not_wait_for_entire_response_and_backend_stays_serial(self):
        request, tools, clocks = self.fixture()
        graph = build_atg([request], tools, clocks, [], "/old", "task")
        nodes = graph["nodes"]
        llm = [n for n in nodes if n["type"] == "llm"]
        backend = [n for n in nodes if n["type"] == "tool_use"]
        self.assertEqual([n["time"] for n in llm], [3000, 4000, 3000])
        self.assertIn(backend[0]["id"], [e["id"] for e in llm[0]["edge_to"]])
        self.assertIn(llm[1]["id"], [e["id"] for e in llm[0]["edge_to"]])
        self.assertIn(backend[1]["id"], [e["id"] for e in backend[0]["edge_to"]])
        self.assertNotIn(llm[1]["id"], [e["id"] for e in backend[0]["edge_to"]])
        bound = bind_trace(graph, Path("/new"))
        incoming = next(e for n in bound["nodes"] for e in n["edge_to"] if e["id"] == backend[0]["id"])
        self.assertEqual(parse_arguments(incoming["params"]["input"], "uid"), {"path": "/new/a", "content": "001\n", "uid": "uid"})

    def test_customer_waits_are_not_candidate_llm_time(self):
        request, tools, clocks = self.fixture()
        customer = {"started_ns": 0, "ended_ns": 500_000_000, "duration_s": .5}
        graph = build_atg([request], tools, clocks, [customer], "/old", "task")
        self.assertEqual(graph["measurement"]["candidate_D_s"], 10)
        self.assertEqual(sum(e["interval"] for n in graph["nodes"] for e in n["edge_to"]), 500)

    def test_typed_arguments_keep_numeric_ids_and_literal_content(self):
        args = {"item_ids": ["001", "123"], "options": {"value": "true"}, "content": "123\n\n"}
        self.assertEqual(parse_arguments({"__atsuite_json_args__": args}, "uid"), {**args, "uid": "uid"})
        with self.assertRaises(ValueError):
            parse_arguments({"__atsuite_json_args__": []}, "uid")
        self.assertEqual(parse_arguments({"values": ["123"]}, "uid"), {"values": [123], "uid": "uid"})

    def test_path_rebinding_never_changes_file_content(self):
        self.assertEqual(map_paths({"path": "/old/x", "content": "/old/x\n"}, "/old", WORKSPACE),
                         {"path": WORKSPACE + "/x", "content": "/old/x\n"})
        for path in ["/old-other/x", "/old/../secret"]:
            with self.assertRaises(ValueError):
                map_paths({"path": path}, "/old", WORKSPACE)

    def test_missing_sdk_call_or_changed_arguments_rejects_export(self):
        request, tools, clocks = self.fixture()
        tools[0]["args"] = {"path": "/old/a", "content": "different"}
        with self.assertRaisesRegex(AssertionError, "Unobserved"):
            build_atg([request], tools, clocks, [], "/old", "task")

    def test_response_id_join_rejects_missing_native_output(self):
        api = [{"http_status": 200, "stream_complete": True, "attempt": 1, "response_metadata": {"id": "r"}}]
        rollout = [{"type": "response_item", "timestamp": "2026-11-08T00:00:00Z",
                    "payload": {"type": "function_call", "call_id": "c", "name": "read", "arguments": "{}"}},
                   {"type": "token_usage_record", "payload": {"response_id": "r"}}]
        with self.assertRaises(KeyError):
            native_decisions(copy.deepcopy(rollout), api)


if __name__ == "__main__":
    unittest.main()
