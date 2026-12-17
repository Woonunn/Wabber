"""Check derived-input invariants and deterministic transaction coverage without any API."""

import tempfile
import unittest
from pathlib import Path

from experiments.e3.prepare_workload_71 import (
    FIXTURE, MCPMARK, TEMPLATES, check_filesystem, choose_retail, variant_text,
)


class WorkloadCollectionTests(unittest.TestCase):
    def test_text_variation_preserves_grader_assumptions_and_changes_relevant_data(self):
        fingerprints = []
        for seed in (71001, 71002):
            contents = []
            for path in sorted(FIXTURE.iterdir()):
                text = path.read_text()
                changed = variant_text(text, seed)
                self.assertNotEqual(changed, text)
                self.assertEqual(changed, variant_text(text, seed))
                self.assertEqual(len(changed.encode()), path.stat().st_size)
                self.assertEqual(len(changed.split()), len(text.split()))
                contents.append(changed)
            fingerprints.append(contents)
        self.assertNotEqual(*fingerprints)
        self.assertEqual(fingerprints[0][0], fingerprints[0][1])

    def test_all_official_templates_accept_a_witness_and_reject_bad_outputs(self):
        for template in TEMPLATES:
            with self.subTest(template=template), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                fixture = root / 'inputs'
                fixture.mkdir()
                for path in FIXTURE.iterdir():
                    (fixture / path.name).write_text(variant_text(path.read_text(), 71001))
                before = {p.name: p.read_bytes() for p in fixture.iterdir()}
                check_filesystem(template, fixture, MCPMARK / 'tasks/filesystem' / template / 'verify.py', root / 'check.log')
                self.assertEqual(before, {p.name: p.read_bytes() for p in fixture.iterdir()})

    def test_selection_keeps_each_family_and_excludes_ineligible_cases(self):
        tasks = [{'id': str(i), 'user_scenario': {'case': i}} for i in range(12)]
        audit = [{'id': str(i), 'mutators': ['exchange' if i < 5 else 'return'], 'error': None} for i in range(12)]
        audit[-1]['error'] = {'type': 'ValueError'}
        audit[-2]['mutators'] = []
        selected = choose_retail(tasks, audit, 7)
        ids = {r['id'] for r in selected}
        self.assertEqual(len(ids), 7)
        self.assertFalse(ids & {'10', '11'})
        self.assertTrue(ids & {str(i) for i in range(5)})
        self.assertTrue(ids & {str(i) for i in range(5, 10)})
        self.assertEqual(selected, choose_retail(tasks, audit, 7))
        with self.assertRaises(ValueError):
            choose_retail(tasks, audit, 11)


if __name__ == '__main__':
    unittest.main()
