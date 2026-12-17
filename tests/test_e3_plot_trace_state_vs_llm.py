"""Selection and measurement provenance for the registered-trace scatter plot."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows


class TracePlotTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        self.case = self.run / "captures/task"
        self.case.mkdir(parents=True)
        self.catalog = self.root / "catalog.json"
        self.write(self.catalog, {"runs": [{"harness": "codex", "model": "qwen3.5-27b", "manifest": "run/manifest.json"}]})
        self.write(self.run / "manifest.json", {"harness": "codex", "model": "qwen3.5-27b", "attempt_index": "attempts.jsonl"})
        self.row = {"task": "task", "workload": "ScientificComputation", "directory": "captures/task",
                    "business_passed": True, "capture_complete": True, "retry_round": 0}
        self.receipt = {"id": "task", "workload": "ScientificComputation", "harness": "codex",
                        "model": "qwen3.5-27b", "D_complete": True, "success": True,
                        "validation": {"ok": True}, "error": None, "api_calls": 2,
                        "D_api_s": 5, "tool_calls": 1, "S_read_bytes": 3, "S_write_bytes": 5}
        measurement = {"candidate_api_calls": 2, "candidate_D_s": 5}
        self.spec = {"task": "task", "workload": "ScientificComputation", "harness": "codex",
                     "model": "qwen3.5-27b", "original_business_passed": True, "measurement": measurement}
        self.graph = {"measurement": measurement, "nodes": [
            {"type": "llm", "time": 2000}, {"type": "llm", "time": 3000},
            {"type": "tool_use", "time": 900000, "metadata": {"logical_state": {"complete": True,
                "accesses": [{"operation": "read", "bytes": 3}, {"operation": "write", "bytes": 5}]}}}]}
        calls = [{"model": "qwen3.5-27b", "http_status": 200, "stream_complete": True,
                  "duration_s": duration} for duration in (2, 3)]
        (self.case / "llm-requests.jsonl").write_text("\n".join(map(json.dumps, calls)))

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def load(self):
        self.write(self.run / "attempts.jsonl", self.row)
        self.write(self.case / "trace.atg.json", self.graph)
        self.write(self.case / "replay.json", self.spec)
        self.write(self.case / "source-result.json", self.receipt)
        return load_rows(self.catalog, "codex", "qwen3.5-27b")

    def test_original_metrics_exclude_tool_duration(self):
        rows, excluded, _ = self.load()
        self.assertEqual(excluded, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["D_llm_s"], 5)
        self.assertEqual(rows[0]["S_total_MiB"], 8 / 2**20)

    def test_explicit_failure_replay_preserves_business_failure_and_demands_complete_capture(self):
        self.row['business_passed'] = False
        self.receipt.update(success=False, validation={'ok': False})
        self.spec['original_business_passed'] = False
        self.assertEqual(self.load()[1][0]['reason'], 'business_failed')
        rows, excluded, _ = load_rows(self.catalog, 'codex', 'qwen3.5-27b', include_business_failures=True)
        self.assertFalse(rows[0]['business_passed'])
        self.assertEqual(rows[0]['grading_basis'], 'original_business_failure')
        self.assertEqual(excluded, [])
        self.row['capture_complete'] = False
        self.load()
        rows, excluded, _ = load_rows(self.catalog, 'codex', 'qwen3.5-27b', include_business_failures=True)
        self.assertEqual(rows, [])
        self.assertEqual(excluded[0]['reason'], 'capture_incomplete')

    def test_dataset_selection_does_not_duplicate_historical_run(self):
        self.load()
        self.write(self.catalog, {"runs": [
            {"harness": "codex", "model": "qwen3.5-27b", "dataset": "original", "manifest": "run/manifest.json"},
            {"harness": "codex", "model": "qwen3.5-27b", "dataset": "combined", "manifest": "run/manifest.json",
             "composed_from_existing_runs": True}]})
        self.assertEqual(len(load_rows(self.catalog, "codex", "qwen3.5-27b")[0]), 1)
        self.assertEqual(len(load_rows(self.catalog, "codex", "qwen3.5-27b", "combined")[0]), 1)

    def test_composed_source_alias_requires_explicit_declaration(self):
        alias = "qwen-source-alias"
        self.row["source_model"] = alias
        self.receipt["model"] = self.spec["model"] = alias
        path = self.case / "llm-requests.jsonl"
        calls = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("\n".join(json.dumps({**c, "model": alias}) for c in calls))
        with self.assertRaisesRegex(ValueError, "Undeclared source model"):
            self.load()
        self.write(self.run / "manifest.json", {"harness": "codex", "model": "qwen3.5-27b",
            "attempt_index": "attempts.jsonl", "composed_from_existing_runs": True, "source_models": [alias]})
        rows, _, _ = self.load()
        self.assertEqual(rows[0]["source_model"], alias)
        self.assertEqual(rows[0]["D_llm_s"], 5)

    def test_unexported_trace_needs_no_graph_files(self):
        self.write(self.run / "attempts.jsonl", {**self.row, "atg_exported": False})
        rows, excluded, _ = load_rows(self.catalog, "codex", "qwen3.5-27b")
        self.assertEqual(rows, [])
        self.assertEqual(excluded[0]["reason"], "atg_not_exported")

    def test_workload_filter_skips_unselected_records(self):
        self.write(self.catalog, {"runs": [{"harness": "codex", "model": "qwen3.5-27b",
            "manifest": "run/manifest.json", "selected_workloads": ["Retail"]}]})
        self.write(self.run / "attempts.jsonl", self.row)
        rows, excluded, _ = load_rows(self.catalog, "codex", "qwen3.5-27b")
        self.assertEqual(rows, [])
        self.assertEqual(excluded, [])

    def test_opt_in_collection_does_not_change_legacy_selection(self):
        self.load()
        self.write(self.catalog, {"runs": [
            {"harness": "codex", "model": "qwen3.5-27b", "dataset": "original", "manifest": "run/manifest.json"},
            {"harness": "codex", "model": "qwen3.5-27b", "dataset": "new", "manifest": "run/manifest.json",
             "default_selection": False}]})
        self.assertEqual(len(load_rows(self.catalog, "codex", "qwen3.5-27b")[0]), 1)
        self.assertEqual(len(load_rows(self.catalog, "codex", "qwen3.5-27b", "new")[0]), 1)

    def test_failures_retries_and_incomplete_captures_need_no_metric_files(self):
        for updates, reason in [({"business_passed": False}, "business_failed"),
                                ({"retry_round": 1}, "retry"),
                                ({"capture_complete": False}, "capture_incomplete")]:
            with self.subTest(reason=reason):
                self.write(self.run / "attempts.jsonl", {**self.row, **updates})
                rows, excluded, _ = load_rows(self.catalog, "codex", "qwen3.5-27b")
                self.assertEqual(rows, [])
                self.assertEqual(excluded[0]["reason"], reason)

    def test_reviewed_success_keeps_original_measurements_and_checks_receipt(self):
        self.receipt.update(success=False, error={"message": "No reported or successfully stored solution"},
                            validation={"ok": False})
        self.write(self.case / "source-result.json", self.receipt)
        self.spec.update(original_business_passed=False, effective_business_passed=True,
                         grading_review={"effective_business_passed": True, "tool_outputs_match": True,
                             "model_calls": 0, "tool_calls_replayed": 1, "D_api_s": 999,
                             "source_receipt_sha256": digest(self.case / "source-result.json")})
        rows, _, _ = self.load()
        self.assertEqual(rows[0]["grading_basis"], "answer_parser_compatibility_review")
        self.assertEqual(rows[0]["D_llm_s"], 5)
        self.receipt["D_api_s"] = 999
        with self.assertRaises(AssertionError):
            self.load()

    def test_authorized_replacement_requires_preserved_matching_receipts(self):
        original = self.run / "failed-original.json"
        repeated = self.run / "repeat.json"
        self.write(original, {**self.receipt, "success": False})
        self.write(repeated, self.receipt)
        self.row.update(retry_round=1, selected_replacement=True)
        self.write(self.run / "manifest.json", {"harness": "codex", "model": "qwen3.5-27b",
            "attempt_index": "attempts.jsonl", "selected_replacements": {"task": {
                "user_authorized": True, "retry_round": 1, "original_receipt": original.name,
                "replacement_receipt": repeated.name, "original_receipt_sha256": digest(original),
                "replacement_receipt_sha256": digest(repeated)}}})
        rows, excluded, _ = self.load()
        self.assertEqual(excluded, [])
        self.assertEqual(rows[0]["grading_basis"], "user_authorized_replacement")
        self.assertEqual(rows[0]["retry_round"], 1)
        self.write(original, {**self.receipt, "success": False, "D_api_s": 99})
        with self.assertRaises(AssertionError):
            self.load()

    def test_missing_state_is_not_treated_as_zero(self):
        self.graph["nodes"][-1]["metadata"]["logical_state"]["complete"] = False
        with self.assertRaisesRegex(ValueError, "Missing complete state"):
            self.load()

    def test_mismatched_time_is_rejected(self):
        self.receipt["D_api_s"] = 6
        with self.assertRaises(AssertionError):
            self.load()

    def test_string_false_is_not_a_success_flag(self):
        self.row["business_passed"] = "False"
        with self.assertRaisesRegex(ValueError, "must be booleans"):
            self.load()

    def test_native_websocket_requires_verified_completion(self):
        path = self.case / "llm-requests.jsonl"
        calls = [json.loads(line) for line in path.read_text().splitlines()]
        for call in calls:
            call.update(transport="responses_websocket", http_status=None, native_completion_verified=True,
                        status={"code": 0}, warmup=False)
        path.write_text("\n".join(map(json.dumps, calls)))
        self.assertEqual(self.load()[0][0]["D_llm_s"], 5)
        calls[0]["native_completion_verified"] = False
        path.write_text("\n".join(map(json.dumps, calls)))
        with self.assertRaises(AssertionError):
            self.load()


if __name__ == "__main__":
    unittest.main()
