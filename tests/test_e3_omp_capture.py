"""Exercise OMP config and process capture offline, with no provider requests."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from experiments.e3.capture_model import capture_all
from experiments.e3.omp_capture import check_runtime, outcome, prepare_request, run

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/e3/config/omp_qwen3_6_35b_a3b.json"
FAKE = r'''
import json, os, pathlib, sys, time
if '--version' in sys.argv:
    print('omp/18.17.0')
    sys.exit(0)
prompt = sys.stdin.read()
assert 'hidden scoring answer' not in prompt
assert '--no-tools' in sys.argv and '--no-extensions' in sys.argv
assert sys.argv[sys.argv.index('--provider')+1] == 'openrouter'
session = {'type': 'session', 'id': 'offline-session'}
print(json.dumps(session), flush=True)
if os.environ.get('OMP_TEST_TIMEOUT'):
    time.sleep(30)
message = {'role': 'assistant', 'model': 'qwen/qwen3.6-35b-a3b', 'stopReason': 'stop',
           'content': [{'type': 'text', 'text': '{"solution_tensor":"X"}'}],
           'usage': {'input': 10, 'output': 2, 'cacheRead': 3, 'totalTokens': 15}}
rows = [{'type': 'agent_start'},
        {'type': 'tool_execution_start', 'toolCallId': 'c1', 'toolName': 'mcp__benchmark_scicom_load_tensor', 'args': {}},
        {'type': 'tool_execution_end', 'toolCallId': 'c1', 'toolName': 'mcp__benchmark_scicom_load_tensor',
         'result': {'content': []}, 'isError': False},
        {'type': 'message_end', 'message': message}, {'type': 'agent_end', 'messages': [message]}]
for row in rows:
    if row.get('type') == 'message_end' and os.environ.get('OMP_TEST_RECOVERED'):
        print(json.dumps({'type': 'message_end', 'message': {**message, 'stopReason': 'error', 'errorMessage': 'temporary failure'}}), flush=True)
        print(json.dumps({'type': 'auto_retry_end', 'success': True, 'attempt': 1}), flush=True)
    print(json.dumps(row), flush=True)
sessions = pathlib.Path(sys.argv[sys.argv.index('--session-dir')+1])
(sessions / 'native.jsonl').write_text(json.dumps({'type': 'title', 'title': ''})+'\n'+json.dumps(session)+'\n')
'''


class OMPCaptureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.binary = self.root / 'omp'
        self.binary.write_text('#!' + sys.executable + '\n' + FAKE)
        self.binary.chmod(0o700)
        self.config = json.loads(CONFIG.read_text())
        self.config['model']['api_key_env'] = 'OMP_TEST_KEY'
        self.config['tool'] = {'endpoint': 'http://127.0.0.1:9999'}
        self.task = {'task_id': 'one', 'prompt': 'Solve the input', 'project': 'sample',
                     'verification': {'secret': 'hidden scoring answer'},
                     'tool_definitions': [{'name': 'scicom_load_tensor'}]}
        self.manifest = self.root / 'task.json'
        self.manifest.write_text(json.dumps({'tasks': [self.task]}))
        self.env = patch.dict(os.environ, {'OMP_BINARY': str(self.binary), 'OMP_TEST_KEY': 'fake-secret'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_config_uses_env_reference_exact_model_and_only_benchmark_tools(self):
        output = self.root / 'prepared'
        output.mkdir()
        command, env = prepare_request(self.task, self.config, output, 'ClaudeCodeReview', self.root,
                                       'uid-1', str(self.binary))
        self.assertEqual(env['PI_CODING_AGENT_DIR'], str(output / 'omp-agent'))
        self.assertEqual(env['OMP_MCP_REQUIRE_READY'], '1')
        self.assertNotIn('--no-ui', command)
        self.assertEqual(command[command.index('--tools')+1],
                         'mcp__benchmark_scicom_load_tensor,mcp__benchmark_repo_git_select_repository')
        models = json.loads((output / 'omp-agent/models.yml').read_text())
        provider = models['providers']['openrouter']
        self.assertEqual(provider['apiKey'], 'OMP_TEST_KEY')
        self.assertEqual(provider['models'][0]['compat']['extraBody']['provider'],
                         {'only': ['primeintellect'], 'allow_fallbacks': False})
        for path in output.rglob('*'):
            if path.is_file():
                self.assertNotIn('fake-secret', path.read_text())
                self.assertNotIn('hidden scoring answer', path.read_text())

    async def test_real_subprocess_records_events_session_and_usage_without_double_counting(self):
        output = self.root / 'trace'
        receipt = await run('one', self.config, output, manifest=self.manifest, workload='ScientificComputation')
        self.assertEqual(receipt['capture_status'], 'complete')
        self.assertEqual(receipt['task_status'], 'agent_completed')
        self.assertIsNone(receipt['business_success'])
        self.assertEqual(receipt['usage']['totalTokens'], 15)
        self.assertEqual(receipt['successful_tool_calls'], 1)
        self.assertEqual(json.loads((output / 'answer.txt').read_text()), {'solution_tensor': 'X'})
        self.assertTrue((output / 'sessions/native.jsonl').exists())
        self.assertEqual(len((output / 'events.jsonl').read_text().splitlines()),
                         len((output / 'timed-events.jsonl').read_text().splitlines()))
        events = (output / 'events.jsonl').read_text().replace('qwen/qwen3.6-35b-a3b', 'wrong-model')
        (output / 'events.jsonl').write_text(events)
        self.assertEqual(outcome(output)['task_status'], 'failed')

    async def test_explicit_public_prompt_supports_new_workloads(self):
        output = self.root / 'new-workload'
        receipt = await run('one', self.config, output, manifest=self.manifest,
                            workload='Retail', prompt='Public Retail task')
        self.assertEqual(receipt['task_status'], 'agent_completed')
        self.assertEqual((output / 'prompt.txt').read_text(), 'Public Retail task')

    async def test_timeout_retains_partial_trace_and_does_not_claim_completion(self):
        self.config['session_timeout_s'] = .15
        with patch.dict(os.environ, {'OMP_TEST_TIMEOUT': '1'}):
            receipt = await run('one', self.config, self.root / 'timeout', manifest=self.manifest,
                                workload='ScientificComputation')
        self.assertEqual(receipt['capture_status'], 'incomplete')
        self.assertEqual(receipt['failure_origin'], 'timeout')
        self.assertTrue((self.root / 'timeout/events.jsonl').read_text())

    async def test_recovered_error_does_not_skip_business_validation(self):
        with patch.dict(os.environ, {'OMP_TEST_RECOVERED': '1'}):
            output = self.root / 'recovered'
            result = await run('one', self.config, output, manifest=self.manifest, workload='ScientificComputation')
        self.assertEqual(result['task_status'], 'agent_completed')
        self.assertIsNone(result['error'])
        self.assertEqual(result['recovered_error_messages'], 1)
        rows = [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()]
        final = next(r for r in reversed(rows) if r.get('type') == 'message_end')
        final['message'].update(stopReason='error', errorMessage='unrecovered')
        (output / 'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.assertEqual(outcome(output)['task_status'], 'failed')
        self.assertEqual(outcome(output)['error'], 'unrecovered')

    async def test_recovery_config_controls_prompt_and_timeout(self):
        self.config['model'].update(system_prompt='Use listed tools only.', session_timeout_s=.15)
        with patch.dict(os.environ, {'OMP_TEST_TIMEOUT': '1'}):
            output = self.root / 'limited'
            result = await run('one', self.config, output, manifest=self.manifest, workload='ScientificComputation')
        self.assertEqual(result['failure_origin'], 'timeout')
        command = json.loads((output / 'result.json').read_text())['command']
        self.assertEqual(command[command.index('--system-prompt') + 1], 'Use listed tools only.')

    async def test_interrupted_json_event_keeps_partial_trace_readable(self):
        output = self.root / 'partial-json'
        await run('one', self.config, output, manifest=self.manifest, workload='ScientificComputation')
        with (output / 'events.jsonl').open('a') as stream:
            stream.write('{"type":"message_update","delta":"unfinished')
        result = outcome(output)
        self.assertEqual(result['capture_status'], 'incomplete')
        self.assertEqual(result['task_status'], 'failed')
        self.assertIn('interrupted native event', result['error'])
        self.assertEqual(result['request_id'], 'offline-session')

    async def test_resume_copies_session_and_keeps_uid_and_feedback(self):
        first = self.root / 'rounds/00'
        await run('one', self.config, first, manifest=self.manifest, workload='ScientificComputation', uid='same-uid')
        original = (first / 'sessions/native.jsonl').read_bytes()
        second = self.root / 'rounds/01'
        result = await run('one', self.config, second, manifest=self.manifest, workload='ScientificComputation',
                           resume_id='offline-session', uid='same-uid', prompt='Exact validator feedback')
        self.assertEqual(result['request_id'], 'offline-session')
        self.assertEqual((second / 'prompt.txt').read_text(), 'Exact validator feedback')
        self.assertEqual((first / 'sessions/native.jsonl').read_bytes(), original)
        metadata = json.loads((second / 'result.json').read_text())
        self.assertEqual(metadata['uid'], 'same-uid')
        self.assertIn('--resume', metadata['command'])
        self.assertFalse(result['llm_api_timing']['complete'])

    def test_preflight_rejects_missing_credentials_or_wrong_cli(self):
        with patch.dict(os.environ, {'OMP_TEST_KEY': ''}):
            with self.assertRaisesRegex(ValueError, 'Missing environment'):
                check_runtime(self.config['model'])
        self.config['model']['omp_version'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'Expected OMP'):
            check_runtime(self.config['model'])

    async def test_harness_supports_omp_without_old_captures(self):
        agent = self.root / 'agent.json'
        agent.write_text(json.dumps({'model': {'seed': 17}}))
        tasks = [{'id': str(i), 'agent_config': str(agent)} for i in range(213)]
        with patch('experiments.e3.capture_model.prepared', return_value={'tasks': tasks}), \
             patch('experiments.e3.capture_model._capture', new_callable=AsyncMock) as capture:
            await capture_all(self.root, self.root / 'out', self.config['model'], 10, heavy_concurrency=4)
        self.assertEqual(len(capture.call_args.args[1]), 213)
        self.assertEqual(capture.call_args.kwargs['heavy_concurrency'], 4)

    def test_model_matches_existing_qwen_experiment(self):
        original = json.loads((ROOT / 'benchmarks/DataSciBench/config/langgraph_openrouter_qwen3_6_35b_a3b.json').read_text())['model']
        actual = json.loads(CONFIG.read_text())['model']
        for key in ('name', 'base_url', 'api_key_env', 'max_tokens', 'temperature', 'top_p', 'retries', 'extra_body'):
            self.assertEqual(actual[key], original[key], key)
