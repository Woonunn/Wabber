"""Original review evidence and numerical replay must remain distinct."""
import asyncio
import json
import unittest
from unittest.mock import patch

from experiments.e3.score_codex_capture import ReviewEvidence, calls_from, payload, scientific_replay
from pathlib import Path


class ScoreTests(unittest.TestCase):
    def test_call_order_and_transport_failures(self):
        calls = [{'id': x, 'type': 'mcp_tool_call', 'tool': 'test', 'status': 'completed',
                  'result': {'structured_content': {'result': '{"x":1}'}}} for x in ('a', 'b')]
        events = [{'type': 'item.started', 'item': c} for c in calls]
        events += [{'type': 'item.completed', 'item': c} for c in reversed(calls)]
        self.assertEqual([c['id'] for c in calls_from(events)], ['a', 'b'])
        self.assertEqual(payload(calls[0]), {'x': 1})
        wrapped = {'structuredContent': {'result': {'x': 2}}}
        self.assertEqual(payload({**calls[0], 'result': {'content': [{'type': 'text', 'text': json.dumps(wrapped)}]}}), {'x': 2})
        with self.assertRaises(ValueError):
            payload({**calls[0], 'error': {'message': 'approval denied'}})

    def test_review_uses_only_observed_tests_in_same_session(self):
        row = {'pr_id': 1, 'ref': 'main', 'suite': 'tests', 'exit_code': 0}
        call = {'tool': 'repo_git_run_tests', 'arguments': {'uid': 'u'}, 'status': 'completed',
                'result': {'structured_content': {'result': row}}}
        evidence = ReviewEvidence([call], 'u')
        self.assertEqual(asyncio.run(evidence.call('repo_git_get_test_results', {'pr_id': 1}, 'k')), {'1:main:tests': row})
        self.assertEqual(ReviewEvidence([call], 'different').runs, {})
        self.assertEqual(ReviewEvidence([], 'u').runs, {})

    def test_numeric_replay_pass_is_not_original_tensor_verification(self):
        from benchmarks.ScientificComputation.nodes.tensor_workspace import implementation as impl
        task = {'verification': {'matrix': [[2.0]], 'rhs': [[4.0]]}, 'report_values': False,
                'tool_definitions': [{'name': 'scicom_create_tensor'}]}
        call = {'id': 'c', 'server': 'benchmark', 'tool': 'scicom_create_tensor', 'status': 'completed',
                'arguments': {'shape': [1, 1], 'values': [2.0], 'name': 'X', 'uid': 'u'},
                'result': {'structured_content': {'result': json.dumps({'isError': False, 'result': [[2.0]], 'tensor_name': 'X'})}}}
        with patch.object(impl, 'tensor_workspace', impl.TensorWorkspace()):
            invalid = {**call, 'id': 'invalid', 'status': 'failed', 'arguments': {'uid': 'u'}}
            result = scientific_replay(task, {'solution_tensor': 'X'}, [invalid, call], 'u', Path('/tmp'))
        self.assertTrue(result['ok'])
        self.assertFalse(result['original_numeric_output_verified'])
        self.assertEqual(result['replayed_argument_rejections'], ['invalid'])
