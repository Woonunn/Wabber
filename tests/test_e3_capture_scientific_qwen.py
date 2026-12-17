"""Science selection must preserve the original cohort and pinned input identity."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.e3.capture_scientific_qwen import selected_science, verify_plan
from experiments.e3.manifest import digest


class ScientificCaptureTests(unittest.TestCase):
    def test_representative_order_does_not_change_definitions_or_task_count(self):
        tasks = [{"id": f"s-{i}", "workload": "ScientificComputation",
                  "definition": {"prompt": f"A is {i + 1} by {i + 1}", "verification": {"input_npz": "original"}}}
                 for i in range(71)]
        original = copy.deepcopy(tasks)
        selection = selected_science({"tasks": [*tasks, {"id": "other", "workload": "Retail"}]})
        self.assertEqual([t["id"] for t in selection[:2]], ["s-0", "s-70"])
        self.assertEqual({t["id"] for t in selection}, {t["id"] for t in tasks})
        selection[0]["definition"]["verification"]["input_npz"] = "staged"
        self.assertEqual(tasks, original)

    def test_missing_or_duplicate_original_case_is_rejected(self):
        task = {"id": "same", "workload": "ScientificComputation", "definition": {"prompt": "A is 1 by 1"}}
        for tasks in [[task], [task] * 71]:
            with self.assertRaises(AssertionError):
                selected_science({"tasks": tasks})

    def test_source_mutation_is_rejected_before_worker_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            (dataset / "inputs").mkdir(parents=True)
            (root / "raw").mkdir()
            source = root / "producer.py"
            source.write_text("original")
            plan = {"model": "qwen3.5-27b", "tasks": [{"id": str(i)} for i in range(71)],
                    "files": {str(source): digest(source)}}
            (root / "raw/plan.json").write_text(json.dumps(plan))
            (root / "raw/seal.json").write_text(json.dumps({"plan_sha256": digest(root / "raw/plan.json")}))
            with patch("experiments.e3.capture_scientific_qwen.OUTPUT", root), \
                    patch("experiments.e3.capture_scientific_qwen.DATASET", dataset):
                self.assertEqual(verify_plan()["model"], "qwen3.5-27b")
                source.write_text("modified")
                with self.assertRaises(AssertionError):
                    verify_plan()


if __name__ == "__main__":
    unittest.main()
