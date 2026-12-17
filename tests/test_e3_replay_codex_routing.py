"""Recorded-model selection, native cost boundaries and configurable comparisons."""

import copy
import csv
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from experiments.e3.replay_codex_routing import (
    canonical_trace,
    load_inputs,
    main,
    parse_args,
    select_rows,
    summarize,
    validate_measurement,
    write_report,
)


class CodexRoutingCLITests(unittest.TestCase):
    def test_baselines_do_not_select_model_or_change_policy_and_invalid_limits_fail(self):
        args = parse_args(["--model", "qwen3.5-27b", "--baselines", "ali_fc", "--seed", "21"])
        self.assertEqual(args.baselines, ["ali_fc"])
        self.assertEqual(args.model, "qwen3.5-27b")
        self.assertEqual(args.seed, 21)
        self.assertEqual(args.feedback_mode, "measured")
        with patch("sys.stderr"):
            for argv in (["--limit", "0"], ["--baselines", "unknown"], ["--baselines", "ali_fc", "ali_fc"]):
                with self.assertRaises(SystemExit):
                    parse_args(argv)
        with tempfile.TemporaryDirectory() as directory, patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                parse_args(["--output", directory])

    def test_active_dataset_is_only_implicit_for_its_model_and_order_is_repeatable(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "catalog.json"
            catalog.write_text(json.dumps({"active_model": "deepseek", "active_dataset": "combined"}))
            rows = [{"task": str(i), "workload": "Filesystem"} for i in range(10)]
            with patch("experiments.e3.replay_codex_routing.load_rows", return_value=(rows, [], {})) as load:
                selected = select_rows(catalog, None, None, ["Filesystem"], 9, 3)
                load.assert_called_with(catalog, "codex", "deepseek", "combined")
                self.assertEqual(selected, select_rows(catalog, None, None, ["Filesystem"], 9, 3))
                self.assertEqual(len(selected[0]), 3)
                select_rows(catalog, "qwen", None, ["Filesystem"], 9, None)
                load.assert_called_with(catalog, "codex", "qwen", None)
                with self.assertRaisesRegex(ValueError, "duplicate task"):
                    select_rows(catalog, "qwen", ["first", "overlap"], ["Filesystem"], 9, None)
                with self.assertRaisesRegex(ValueError, "No eligible traces"):
                    select_rows(catalog, "qwen", None, ["Retail"], 9, None)

    def test_native_cost_requires_complete_same_trace_cny_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trace.atg.json").write_text("{}")
            row = {"task": "t", "model": "qwen", "workload": "Filesystem", "directory": str(root),
                   "tool_calls": 1, "D_llm_s": 2, "S_read_bytes": 1, "S_write_bytes": 2}
            measured = {**row, "provider": "ali_fc", "latency_s": 3, "success": True, "skip_waits": False,
                        "cost": {"total_cny": "0.3", "missing": [], "lines": [
                            {"amount": "0.1", "currency": "CNY"}, {"amount": "0.2", "currency": "CNY"}]}}
            self.assertEqual(validate_measurement(row, measured), Decimal("0.3"))
            for field, value in [("model", "other"), ("skip_waits", True), ("latency_s", float("nan")),
                                 ("S_read_bytes", 9)]:
                with self.assertRaises(ValueError):
                    validate_measurement(row, {**measured, field: value})
            for total in ("NaN", "-1", "0.4"):
                wrong = copy.deepcopy(measured)
                wrong["cost"]["total_cny"] = total
                with self.assertRaises(ValueError):
                    validate_measurement(row, wrong)
            wrong = copy.deepcopy(measured)
            wrong["cost"]["lines"][0]["currency"] = "USD"
            with self.assertRaisesRegex(ValueError, "CNY"):
                validate_measurement(row, wrong)
            other = root / "different"
            other.mkdir()
            (other / "trace.atg.json").write_text('{"different": true}')
            with self.assertRaisesRegex(ValueError, "different ATG"):
                validate_measurement(row, {**measured, "directory": str(other)})

    def test_missing_or_duplicate_provider_pairs_fail_before_trace_or_model_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cloud = root / "cloud"
            (cloud / "formal").mkdir(parents=True)
            (cloud / "deployments.json").write_text("{}")
            record = {"task": "t", "provider": "ali_fc", "model": "model"}
            (cloud / "formal/priced.json").write_text(json.dumps({"records": [record]}))
            args = parse_args(["--cloud", str(cloud)])
            with patch("experiments.e3.replay_codex_routing.select_rows", return_value=(
                [{"task": "t"}], [], {}, "model"
            )):
                with self.assertRaisesRegex(ValueError, "Missing 1 native outcomes"):
                    load_inputs(args)
                args.cloud = [cloud, cloud]
                with self.assertRaisesRegex(ValueError, "Duplicate native outcome"):
                    load_inputs(args)

    def test_canonical_trace_preserves_dependencies_demand_and_intermediate_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph = {"nodes": [
                {"id": 0, "type": "start", "edge_to": [{"id": 1}]},
                {"id": 1, "type": "llm", "name": "candidate", "time": 2000,
                 "edge_to": [{"id": 2}], "metadata": {"source_started_ns": 10, "source_ended_ns": 2000000010}},
                {"id": 2, "type": "start", "edge_to": [{"id": 3}]},
                {"id": 3, "type": "tool_use", "name": "read", "time": 1000, "edge_to": [],
                 "metadata": {"source_started_ns": 2000000010, "source_ended_ns": 3000000010,
                              "captured_error": "expected original error", "logical_state": {"complete": True,
                              "accesses": [{"object_id": "f", "operation": "read", "bytes": 3}]}}}]}
            (root / "trace.atg.json").write_text(json.dumps(graph))
            trace = canonical_trace({"directory": str(root), "task": "t", "D_llm_s": 2,
                                     "S_read_bytes": 3, "S_write_bytes": 0, "tool_calls": 1})
            tool = next(span for span in trace["spans"] if span["kind"] == "tool")
            self.assertEqual(tool["dependencies"], ["1"])
            self.assertEqual(tool["status"], "error")
            self.assertEqual(trace["spans"][-1]["status"], "ok")

    def test_baseline_subset_decimal_savings_zero_cost_and_report_outputs(self):
        row = {"request_index": 1, "arrival_id": "t", "workload": "Retail", "selected_provider": "ali_fc",
               "success": True, "cost_cny": "0.1", "routing_model_cost_cny": "0.02",
               "fc_cost_cny": "0.1", "agentrun_cost_cny": "0.3", "routing_cost_complete": True,
               "cumulative_cost_cny": "0.1", "cumulative_fc_cost_cny": "0.1",
               "cumulative_agentrun_cost_cny": "0.3", "cumulative_routing_model_cost_cny": "0.02",
               "cumulative_with_routing_cny": "0.12"}
        result = summarize([row], ["ali_agentrun"])
        self.assertEqual(set(result["baselines"]), {"ali_agentrun"})
        self.assertEqual(result["cost_including_routing_cny"], "0.12")
        self.assertEqual(result["baselines"]["ali_agentrun"]["saving_pct"], 60)
        self.assertEqual(summarize([row], ["ali_fc"])["baselines"]["ali_fc"]["saving_pct"], -20)
        zero = summarize([{**row, "fc_cost_cny": "0"}], ["ali_fc"])
        self.assertIsNone(zero["baselines"]["ali_fc"]["saving_pct"])
        incomplete = summarize([{**row, "routing_cost_complete": False}], ["ali_agentrun"])
        self.assertIsNone(incomplete["baselines"]["ali_agentrun"]["saving_pct"])
        summary = {**result, "model": "qwen", "datasets": ["retail"], "retrieval_errors": {},
                   "workloads": {"Retail": result}, "arrival_assignment_seed": 9, "feedback_mode": "measured"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_report(output, [row], summary, plots=True)
            with (output / "cumulative_cost.csv").open() as stream:
                reader = csv.DictReader(stream)
                self.assertIn("ali_agentrun_cost_cny", reader.fieldnames)
                self.assertNotIn("ali_fc_cost_cny", reader.fieldnames)
                self.assertEqual(next(reader)["router_with_retrieval_cny"], "0.12")
            for suffix in ("png", "svg", "pdf", "html"):
                self.assertTrue((output / ("cumulative_cost." + suffix)).is_file())
            self.assertIn("Fixed MCP Session", (output / "REPORT.md").read_text())
            self.assertNotIn("Fixed FC", (output / "REPORT.md").read_text())

    def test_validate_only_never_constructs_router_or_requires_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "validation"
            context = {"model": "test", "datasets": ["test"], "excluded": [],
                       "source_sha256": {}, "descriptors": {}, "traces": {}}
            with patch("experiments.e3.replay_codex_routing.load_inputs", return_value=(
                {"requests": [{"workload": "Retail"}]}, {}, {}, context
            )), patch("experiments.e3.replay_codex_routing.build_router") as build, patch("builtins.print"):
                main(["--validate-only", "--output", str(output)])
            build.assert_not_called()
            self.assertTrue((output / "input-summary.json").is_file())
            self.assertFalse((output / "summary.json").exists())
            retrieval = Path(directory) / "usd.json"
            retrieval.write_text('{"currency": "USD"}')
            with patch("experiments.e3.replay_codex_routing.load_inputs", return_value=(
                {"requests": []}, {}, {}, context
            )), self.assertRaisesRegex(ValueError, "currency must be CNY"):
                main(["--validate-only", "--retrieval", str(retrieval), "--output", str(output / "usd")])


if __name__ == "__main__":
    unittest.main()
