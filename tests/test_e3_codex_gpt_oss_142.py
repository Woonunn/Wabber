"""A revised GPT-OSS batch must contain the two requested domains exactly once."""

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from experiments.e3.codex_gpt_oss_142 import prepare_fixed, select_tasks


class RequestedScopeTests(unittest.TestCase):
    def test_fixed_plan_preserves_tasks_and_pins_current_sources_without_inference(self):
        from experiments.e3 import codex_gpt_oss as capture
        from experiments.e3 import codex_gpt_oss_142 as revised
        if not (revised.OUTPUT / 'plan.json').is_file():
            self.skipTest('Historical 142-task batch was removed by the user')
        parent = json.loads((revised.OUTPUT / 'plan.json').read_text())
        with tempfile.TemporaryDirectory() as temporary, patch('asyncio.create_subprocess_exec') as inference:
            output = prepare_fixed(Path(temporary) / 'corrected')
            with patch.object(capture, 'OUTPUT', output):
                plan = capture.load_plan()
            self.assertEqual(len(plan['tasks']), 142)
            self.assertEqual([t['id'] for t in plan['tasks']], [t['id'] for t in parent['tasks']])
            for old, new in zip(parent['tasks'], plan['tasks']):
                key = 'official_task' if old['workload'] == 'Retail' else 'input_sha256'
                self.assertEqual(old[key], new[key])
            self.assertIn('tool_protocol', plan['runtime_fixes'])
            inference.assert_not_called()
            with self.assertRaises(FileExistsError):
                prepare_fixed(output)

    def test_scientific_cases_are_excluded_and_existing_order_is_preserved(self):
        requested = [{'id':f'{name}-{i}','workload':name} for name in ('Filesystem','Retail') for i in range(71)]
        tasks = [requested[0],{'id':'old-science','workload':'ScientificComputation'},*requested[1:]]
        self.assertEqual(select_tasks(tasks),requested)

    def test_incomplete_or_duplicate_collections_are_rejected(self):
        tasks = [{'id':f'{name}-{i}','workload':name} for name in ('Filesystem','Retail') for i in range(71)]
        with self.assertRaises(ValueError):
            select_tasks(tasks[:-1])
        tasks[-1]['id']=tasks[-2]['id']
        with self.assertRaises(ValueError):
            select_tasks(tasks)

    def test_fixed_plan_refuses_changed_input_assets(self):
        from experiments.e3 import codex_gpt_oss_142 as revised
        if not (revised.OUTPUT / 'plan.json').is_file():
            self.skipTest('Historical 142-task batch was removed by the user')
        parent = json.loads((revised.OUTPUT / 'plan.json').read_text())
        immutable = next(Path(name) for name in parent['files'] if '/inputs/filesystem-' in name)
        original_digest = revised.digest
        def corrupted(path):
            return 'changed-input' if Path(path) == immutable else original_digest(Path(path))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'must-not-be-created'
            with patch.object(revised, 'digest', side_effect=corrupted):
                with self.assertRaisesRegex(ValueError, 'Changed asset without a matching original'):
                    prepare_fixed(output)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
