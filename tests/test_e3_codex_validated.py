"""Feedback repairs must preserve the session and stop on verified success or infrastructure error."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from experiments.e3.codex_validated_capture import repair_prompt, run


class ValidatedCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def scenario(self, validations, max_repairs=3, provider='codex'):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        manifest = root / 'task.json'
        manifest.write_text(json.dumps({'tasks': [{'task_id': 'one', 'prompt': 'review',
                                                  'verification': {'hidden': 'SECRET_DEFECT'}}]}))
        seen = []
        async def capture(task_id, config, output, **kwargs):
            seen.append(kwargs)
            output.mkdir()
            for name in ('events.jsonl', 'timed-events.jsonl', 'stderr.log', 'answer.txt', 'rollout.jsonl'):
                (output / name).write_text('{}\n')
            return {'request_id': 'same-thread', 'task_status': 'agent_completed', 'capture_status': 'complete',
                    'usage': {'input_tokens': 10}, 'tool_calls': 1, 'successful_tool_calls': 1,
                    'model': 'gpt-6-luna', 'error': None}
        target = ('experiments.e3.omp_capture.run' if provider == 'omp'
                  else 'experiments.e3.codex_validated_capture.codex_capture.run')
        with patch(target, side_effect=capture), \
             patch('experiments.e3.codex_validated_capture.validate_answer', new=AsyncMock(side_effect=validations)):
            result = await run('one', {'model': {'provider': provider, 'name': 'gpt-6-luna', 'max_repairs': max_repairs}}, root / 'trace',
                               manifest=manifest, workload='ClaudeCodeReview')
        return result, seen, root / 'trace'

    async def test_fail_then_pass_resumes_same_session_and_retains_both_rounds(self):
        result, seen, folder = await self.scenario([{'ok': False, 'matched': [False]}, {'ok': True}])
        self.assertTrue(result['business_success'])
        self.assertEqual(result['repairs'], 1)
        self.assertEqual(result['usage']['input_tokens'], 20)
        self.assertIsNone(seen[0]['resume_id'])
        self.assertEqual(seen[1]['resume_id'], 'same-thread')
        self.assertEqual(seen[0]['uid'], seen[1]['uid'])
        self.assertIn('Validation feedback', seen[1]['prompt'])
        self.assertNotIn('SECRET_DEFECT', seen[1]['prompt'])
        self.assertTrue((folder / 'rounds/00/validation.json').exists())
        self.assertTrue((folder / 'rounds/01/validation.json').exists())

    async def test_pass_does_not_trigger_repair(self):
        result, seen, _ = await self.scenario([{'ok': True}])
        self.assertEqual(len(seen), 1)
        self.assertEqual(result['repairs'], 0)

    async def test_omp_uses_same_validator_feedback_loop(self):
        result, seen, _ = await self.scenario([{'ok': False}, {'ok': True}], provider='omp')
        self.assertTrue(result['business_success'])
        self.assertEqual(seen[1]['resume_id'], 'same-thread')
        self.assertEqual(seen[0]['uid'], seen[1]['uid'])

    async def test_bounded_failures_stay_failures(self):
        result, seen, _ = await self.scenario([{'ok': False}] * 3, max_repairs=2)
        self.assertEqual(len(seen), 3)
        self.assertFalse(result['business_success'])
        self.assertEqual(result['task_status'], 'business_failed')

    async def test_validator_infrastructure_error_is_not_feedback_or_success(self):
        result, seen, _ = await self.scenario([RuntimeError('evaluator unavailable')])
        self.assertIsNone(result['business_success'])
        self.assertEqual(result['failure_origin'], 'validation')
        self.assertEqual(len(seen), 1)
