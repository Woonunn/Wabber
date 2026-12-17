"""Small checks for pilot evidence validation and logarithmic summaries."""

import unittest
import json
import tempfile
import asyncio
import time
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from experiments.e3.workload_pilot import log_summary, validate_papers
from experiments.e3.workload_pilot import PilotTools
from atsuite.tracing import TraceCollector
from benchmarks.DataSciBench.langgraph_agent.trace_recorder import TraceRecorder
from experiments.e3.pilot_model import retail_decision
from experiments.e3.analyze_workload_pilot import agent_timing, include_preexecution_recovery, pair_separation


class WorkloadPilotTests(unittest.TestCase):
    def test_terminal_model_errors_are_measured_without_counting_retries_twice(self):
        events = [
            {"kind": "llm_start", "monotonic_ns": 0},
            {"kind": "llm_error", "monotonic_ns": 1_000_000_000, "retry_delay_s": 1},
            {"kind": "llm", "duration_s": 4},
            {"kind": "llm_start", "monotonic_ns": 5_000_000_000},
            {"kind": "llm_error", "monotonic_ns": 7_000_000_000, "retry_delay_s": None},
        ]
        result = agent_timing(events)
        self.assertEqual(result["D_llm_s"], 6)
        self.assertEqual(result["D_terminal_errors_s"], 2)
        self.assertTrue(result["D_complete"])
        self.assertFalse(agent_timing([{"kind": "llm_start", "monotonic_ns": 0}])["D_complete"])

    def test_recovery_preserves_recorded_agent_time_and_rejects_business_retries(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = {"task": "retail-0", "plan_sha256": "same", "tool_calls": 0,
                        "error": {"type": "JSONDecodeError"}, "usage": {"total_tokens": 1}}
            numeric = ("D_llm_s", "D_user_s", "S_read_bytes", "S_write_bytes", "S_total_bytes", "S_total_MiB",
                       "tool_errors", "llm_calls", "user_llm_calls")
            original.update(dict.fromkeys(numeric, 1))
            recovered = {**original, "error": None, "tool_calls": 2}
            path = Path(temporary) / "user-api-recovery/capture/retail-0/result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(recovered))
            trace = path.parent / "trace"
            trace.mkdir()
            events = [{"kind": "llm_start", "monotonic_ns": 0}, {"kind": "llm", "duration_s": 1}]
            (trace / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            recovered["status"] = "complete"
            path.write_text(json.dumps(recovered))
            with patch("experiments.e3.analyze_workload_pilot.OUTPUT", Path(temporary)):
                result = include_preexecution_recovery([original])[0]
                self.assertEqual(result["D_llm_s"], 2)
                self.assertEqual(result["recovery_attempts"], 1)
                original["tool_calls"] = 1
                with self.assertRaises(ValueError):
                    include_preexecution_recovery([original])

    def test_overlap_requires_proximity_on_both_log_axes(self):
        left = [{"D_llm_s": 10, "S_total_MiB": 1}]
        right = [{"D_llm_s": 15, "S_total_MiB": 1.5}, {"D_llm_s": 10, "S_total_MiB": 100}]
        result = pair_separation(left, right)
        self.assertEqual(result["left_points_with_neighbor"], 1)
        self.assertEqual(result["right_points_with_neighbor"], 1)
        self.assertEqual(result["right_fraction_with_neighbor"], .5)
        self.assertFalse(pair_separation(left, [{"D_llm_s": 10, "S_total_MiB": 0}])["measurable"])

    def test_native_retail_dialogue_is_not_a_json_parse_failure(self):
        response = {"choices": [{"finish_reason": "stop", "message": {"content": "May I have your email?"}}]}
        self.assertEqual(retail_decision(response), {"tool": "speak_to_user", "args": {"message": "May I have your email?"}})
        response["choices"][0]["message"]["content"] = '{"answer":{"summary":"done"}}'
        self.assertEqual(retail_decision(response), {"answer": {"summary": "done"}})
        response["choices"][0]["message"]["content"] = '{"tool":"submit_result","args":{"answer":{"summary":"done"}}}'
        self.assertEqual(retail_decision(response), {"answer": {"summary": "done"}})
        response["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            retail_decision(response)

    def test_zero_and_partial_measurements_are_not_positive_points(self):
        rows = [
            {"D_llm_s": 10, "S_total_MiB": 1, "D_complete": True},
            {"D_llm_s": 100, "S_total_MiB": 100, "D_complete": True},
            {"D_llm_s": 5, "S_total_MiB": 0, "D_complete": True},
            {"D_llm_s": 1000, "S_total_MiB": 1000, "D_complete": False},
        ]
        value = log_summary(rows)
        self.assertEqual((value["n"], value["complete"], value["positive_S"], value["zero_S"]), (4, 3, 2, 1))
        self.assertEqual(value["S_total_MiB"]["log10_width"], 2)
        self.assertEqual(value["D_llm_s"]["max"], 100)

    def test_paper_claims_require_observed_metadata_and_full_text(self):
        papers = [{"title": f"Paper {i}"} for i in range(4)]
        answer = {"papers": papers, "full_text_paper_ids": ["id1", "id2"]}
        calls = [{"tool_name": "search_arxiv", "result": papers}]
        calls += [{"tool_name": "read_arxiv_paper", "args": {"paper_id": name},
                   "result": "Evidence " * 100, "error": None} for name in ("id1", "id2")]
        self.assertTrue(validate_papers(answer, calls)["ok"])
        answer["full_text_paper_ids"] = ["id1", "invented"]
        self.assertFalse(validate_papers(answer, calls)["ok"])
        answer["full_text_paper_ids"] = ["id1", "id2"]
        answer["papers"] = [{"title": "invented"}] * 4
        self.assertFalse(validate_papers(answer, calls)["ok"])


class ConcurrentPilotTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_calls_keep_separate_collector_spans(self):
        from atsuite_sdk.abstract import registry

        class Backend:
            parameters_schema = {"type": "object"}

            def execute_from_dict(self, args):
                time.sleep(.03)
                return {"ok": True}

        runtime = SimpleNamespace(reset_logical_state=lambda: None,
                                  get_logical_state=lambda: {"complete": True, "accesses": []})
        with tempfile.TemporaryDirectory() as temporary:
            recorder = TraceRecorder(Path(temporary) / "trace", "test", "test")
            collector = TraceCollector("test", "test")
            tools = PilotTools(recorder, collector)
            with patch.object(registry, "functions", {"one": Backend(), "two": Backend()}), \
                    patch("atsuite_sdk.state.get_state_runtime", return_value=runtime):
                await asyncio.gather(tools.call("one", {}, "act-0-0"), tools.call("two", {}, "act-0-1"))
            self.assertEqual(set(collector.spans), {"act-0-0", "act-0-1"})
            self.assertEqual(len(tools.calls), 2)


if __name__ == "__main__":
    unittest.main()
