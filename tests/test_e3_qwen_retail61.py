"""Keep successful evidence intact while removing all unsuccessful attempt data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.e3 import export_qwen_retail61 as export
from experiments.e3.manifest import digest


class RetailRetentionTest(unittest.TestCase):
    def test_failed_attempts_are_removed_without_touching_successes_or_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, dataset, source = root / "capture", root / "dataset", root / "source"
            raw = output / "raw"
            raw.mkdir(parents=True)
            source.mkdir()
            (source / "plan.json").write_text('{"original":"shared source retained"}')
            source_hash = digest(source / "plan.json")
            identities = [f"retail-{i}" for i in range(61)]
            passed = identities[:2]
            for identity in identities:
                folder = raw / "formal" / identity
                folder.mkdir(parents=True)
                (folder / "worker.log").write_text("private attempt data")
                if identity in passed:
                    (folder / "probe-result.json").write_text(json.dumps({"id": identity, "success": True}))
            receipts = {i: digest(raw / "formal" / i / "probe-result.json") for i in passed}
            (raw / "plan.json").write_text(json.dumps({"tasks": [{"id": i} for i in identities],
                "files": {}, "source_dataset_plan_sha256": source_hash}))
            (raw / "seal.json").write_text(json.dumps({"plan_sha256": digest(raw / "plan.json")}))
            (raw / "progress.json").write_text(json.dumps({"processed": identities, "passed": passed, "discarded": 59}))
            with patch.multiple(export, RAW=raw, OUTPUT=output, DATASET=dataset, SOURCE=source):
                retained = export.retain()
            self.assertEqual([t["id"] for t in retained["tasks"]], passed)
            self.assertEqual({p.name for p in (raw / "formal").iterdir()}, set(passed))
            self.assertFalse((raw / "progress.json").exists())
            self.assertEqual(json.loads((dataset / "tasks.json").read_text())["count"], 2)
            for identity, checksum in receipts.items():
                self.assertEqual(digest(raw / "formal" / identity / "probe-result.json"), checksum)
            self.assertEqual(digest(source / "plan.json"), source_hash)
            self.assertEqual(digest(raw / "plan.json"), json.loads((raw / "seal.json").read_text())["plan_sha256"])
