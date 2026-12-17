"""Check pinned model settings, answer boundaries, and the real filesystem bridge."""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from experiments.e3.factorial_selection import MODELS, OUTPUT, model_config, parse_answer, user_message, solution_name


class DialogueTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_langgraph_executes_real_tool_loop_with_native_final_text(self):
        import httpx
        from tests.test_harnesses import model_transport
        from experiments.e3.factorial_selection import native
        transport = model_transport(batches=(1,))
        async def respond(self, request):
            return await transport.handle_async_request(request)
        tools = SimpleNamespace(user_model=None, user_stopped=False, call=AsyncMock(return_value='echoed'))
        definitions = [{'name':'echo','description':'Echo one string.', 'parameters':{
            'type':'object','properties':{'value':{'type':'string'}},'required':['value']}}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'OPENROUTER_API_KEY':'offline'}), \
             patch('httpx.AsyncHTTPTransport.handle_async_request', respond):
            answer, _ = await native('langgraph', model_config('fixture'), definitions, {}, tools, None,
                                      'Echo zero.', 'Use the tools.', Path(directory))
            self.assertEqual(len((Path(directory)/'http-responses.jsonl').read_text().splitlines()), 2)
        self.assertEqual(answer, {'text':'done'})
        self.assertEqual(tools.call.await_args.args[:2], ('echo', {'value':'0'}))

    async def test_native_langgraph_keeps_history_after_customer_reply(self):
        from experiments.e3.factorial_selection import native
        from langchain_core.messages import AIMessage, HumanMessage
        tools = SimpleNamespace(user_model=object(), user_stopped=False)
        replies = iter(['my@example.com', '###STOP###'])
        async def speak(text):
            reply = next(replies)
            tools.user_stopped = reply == '###STOP###'
            return {'message': reply}
        tools.speak = AsyncMock(side_effect=speak)
        results = [{'messages':[HumanMessage(content='Customer task'), AIMessage(content=text)]}
                   for text in ('Email?', 'Completed.')]
        graph = SimpleNamespace(ainvoke=AsyncMock(side_effect=results))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'OPENROUTER_API_KEY':'offline'}), \
             patch('langgraph.prebuilt.create_react_agent', return_value=graph):
            await native('langgraph', model_config(MODELS[0]), [], {}, tools, None,
                         'Customer task', 'policy', Path(directory))
        self.assertEqual(graph.ainvoke.await_count, 2)
        state = graph.ainvoke.await_args_list[1].args[0]
        self.assertEqual(state['messages'][0].content, 'Customer task')
        self.assertEqual(state['messages'][-1], {'role':'user','content':'my@example.com'})

    async def test_native_sdk_continues_after_an_assistant_question(self):
        from experiments.e3.factorial_selection import native
        tools = SimpleNamespace(user_model=object(), user_stopped=False)
        replies = iter(['my@example.com', '###STOP###'])
        async def speak(text):
            reply = next(replies)
            tools.user_stopped = reply == '###STOP###'
            return {'message': reply}
        tools.speak = AsyncMock(side_effect=speak)
        results = [SimpleNamespace(final_output=text, raw_responses=[], new_items=[],
                   to_input_list=lambda: [{'role':'assistant','content':'Email?'}]) for text in ('Email?', 'Completed.')]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'OPENROUTER_API_KEY':'offline'}), \
             patch('agents.Runner.run', new_callable=AsyncMock, side_effect=results) as run:
            answer, timing = await native('openai_agents', model_config(MODELS[0]), [], {}, tools, None,
                                          'Customer task', 'policy', Path(directory))
        self.assertEqual(answer, {'text':'Completed.'})
        self.assertEqual(run.await_count, 2)
        self.assertEqual(run.await_args_list[1].args[1][-1], {'role':'user','content':'my@example.com'})
        self.assertTrue(tools.user_stopped)
        self.assertFalse(timing['attempt_timing_complete'])

    async def test_omp_resumes_same_session_and_sums_every_round(self):
        from experiments.e3.factorial_selection import omp_dialogue
        tools = SimpleNamespace(user_model=object(), user_stopped=False)
        async def speak(text):
            tools.user_stopped = text == 'Completed.'
            return {'message':'###STOP###' if tools.user_stopped else 'my@example.com'}
        tools.speak = AsyncMock(side_effect=speak)
        async def run(identity, config, folder, **kwargs):
            folder.mkdir(parents=True)
            index = int(folder.name)
            (folder/'answer.txt').write_text('Email?' if index == 0 else 'Completed.')
            call = {'model':MODELS[0], 'started_ns':(index*3+1)*10**9,
                    'ended_ns':(index*3+2)*10**9, 'duration_s':1}
            (folder/'llm-api-calls.jsonl').write_text(json.dumps(call)+'\n')
            for name in ('llm-api-events.jsonl','events.jsonl'):
                (folder/name).write_text('{}\n')
            (folder/'llm-api-summary.json').write_text(json.dumps({'complete':True,'attempt_timing_complete':True}))
            return {'task_status':'agent_completed','request_id':'same-session'}
        with tempfile.TemporaryDirectory() as directory, \
             patch('experiments.e3.omp_capture.run', new_callable=AsyncMock, side_effect=run) as captured:
            answer, timing = await omp_dialogue('same-uid', {}, Path(directory)/'omp', Path('manifest'),
                                                'Retail', 'Customer task', tools)
            self.assertEqual(len((Path(directory)/'omp/llm-api-calls.jsonl').read_text().splitlines()), 2)
        self.assertEqual(captured.await_args_list[1].kwargs['resume_id'], 'same-session')
        self.assertTrue(all(c.kwargs['uid'] == 'same-uid' for c in captured.await_args_list))
        self.assertEqual(answer, {'text':'Completed.'})
        self.assertEqual(timing['attempt_duration_sum_s'], 2)
        self.assertEqual(timing['llm_api_wall_s'], 2)
        self.assertTrue(timing['complete'])

    async def test_omp_preflight_failure_cannot_claim_api_timing(self):
        from experiments.e3.factorial_selection import omp_dialogue
        with tempfile.TemporaryDirectory() as directory, \
             patch('experiments.e3.omp_capture.run', new_callable=AsyncMock, side_effect=RuntimeError('preflight')):
            output = Path(directory)/'omp'
            with self.assertRaisesRegex(RuntimeError, 'preflight'):
                await omp_dialogue('uid', {}, output, Path('manifest'), 'Retail', 'task', None)
            timing = json.loads((output/'llm-api-summary.json').read_text())
            self.assertFalse(timing['attempt_timing_complete'])
            self.assertIsNone(timing['attempt_duration_sum_s'])


class SelectionTests(unittest.TestCase):
    def test_guarded_retries_reject_business_work_and_completed_generations(self):
        path = OUTPUT/'guarded_retries.py'
        if not path.exists():
            self.skipTest('experiment retry policy absent')
        spec = importlib.util.spec_from_file_location('guarded_retries', path)
        policy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(policy)
        row = {'error':{'type':'RateLimitError'},'tool_calls':0,'S_total_bytes':0,'api_calls':1,'workload':'Filesystem'}
        call = {'http_status':429,'started_ns':1,'ended_ns':2,'duration_s':1e-9}
        self.assertTrue(policy.eligible(row, [call]))
        self.assertFalse(policy.eligible(row, [{**call,'http_status':200}]))
        self.assertFalse(policy.eligible({**row,'tool_calls':1}, [call]))
        self.assertFalse(policy.eligible({**row,'error':None}, [call]))
        self.assertFalse(policy.eligible(row, [{'http_status':429}]))
        self.assertFalse(policy.eligible(row, [{**call,'ended_ns':None}]))
        self.assertTrue(policy.eligible({**row,'workload':'Retail','api_calls':0,'error':{'type':'JSONDecodeError'}}, []))
        self.assertEqual(policy.customer_prefix('{"answer":{"message":"Hello"}}}'), {'answer':{'message':'Hello'}})
        for text in ('{"message":"Hello"} extra', '{"message":"Hello"}{"message":"Other"}', '{"message":1}}'):
            with self.assertRaises(ValueError):
                policy.customer_prefix(text)

    def test_numerical_work_is_independent_of_final_json_style(self):
        call = {'tool_name':'scicom_solve_from_svd','result':'{"isError":false,"result":{"tensor_name":"X"}}'}
        self.assertEqual(solution_name({'text':'Stored the solution in X.'}, [call]), 'X')
        self.assertEqual(solution_name({'solution_tensor':'chosen'}, [call]), 'chosen')
        with self.assertRaises(ValueError):
            solution_name({'text':'Claim success without execution.'}, [{**call, 'error':'failed'}])

    def test_simulator_equivalent_envelopes_preserve_text(self):
        text = 'Yes, please exchange both items.'
        expected = {'answer': {'message': text}}
        self.assertEqual(user_message({'message': text}), expected)
        self.assertEqual(user_message(expected), expected)
        for decision in ({'message': 1}, {'answer': 'yes'}, {'message':'yes','tool':'cancel'}):
            with self.assertRaises(ValueError):
                user_message(decision)

    def test_log_proximity_requires_both_coordinates(self):
        from experiments.e3.analyze_factorial_selection import near
        a = {'D_api_s': 10, 'S_total_MiB': 1}
        self.assertTrue(near(a, {'D_api_s': 20, 'S_total_MiB': .5}))
        self.assertFalse(near(a, {'D_api_s': 21, 'S_total_MiB': 1}))
        self.assertFalse(near(a, {'D_api_s': 10, 'S_total_MiB': 3}))
        self.assertFalse(near(a, {'D_api_s': None, 'S_total_MiB': 1}))

    def test_no_model_or_provider_fallback(self):
        for name in MODELS:
            config = model_config(name)
            self.assertEqual(config['name'], name)
            self.assertEqual(config['extra_body']['provider'], {'only': ['deepinfra'], 'allow_fallbacks': False})
            self.assertFalse(config['extra_body']['parallel_tool_calls'])

    def test_final_answer_boundary(self):
        self.assertEqual(parse_answer('```json\n{"solution_tensor":"X"}\n```'), {'solution_tensor': 'X'})
        for text in ('[]', 'prefix {"answer": 1}', '{"answer": 1} suffix'):
            with self.assertRaises(ValueError):
                parse_answer(text)

    @unittest.skipUnless((OUTPUT / 'filesystem-server/node_modules').exists(), 'experiment-local upstream server absent')
    def test_real_filesystem_bridge_records_sdk_state(self):
        code = '''
import asyncio, os
from pathlib import Path
from contextlib import AsyncExitStack
from experiments.e3.factorial_selection import filesystem_tools
from experiments.e3.workload_pilot import PilotTools
from benchmarks.DataSciBench.langgraph_agent.trace_recorder import TraceRecorder
from atsuite.tracing import TraceCollector
from atsuite_sdk.state import get_state_runtime
async def main():
    root = Path(os.environ['ATSUITE_SESSION_ROOT'])
    assert get_state_runtime().runtime == 'mcp'
    assert get_state_runtime().root == root
    workspace = get_state_runtime().session_dir('test')
    workspace.mkdir(parents=True)
    (workspace/'initial.txt').write_text('original data')
    recorder = TraceRecorder(root/'trace', 'test', 'test')
    tools = PilotTools(recorder, TraceCollector('test','test',root/'trace'))
    async with AsyncExitStack() as stack:
        definitions, access = await filesystem_tools(stack, workspace)
        assert 'write_file' in access
        result = await tools.call('write_file', {'path':str(workspace/'new.txt'),'content':'new data'}, 'write-1')
        assert isinstance(result, str) and 'Successfully' in result, result
        assert (workspace/'new.txt').read_text() == 'new data'
        observations = tools.calls[-1]['logical_state']
        assert observations['complete'], observations
        assert sum(a['bytes'] for a in observations['accesses'] if a['operation']=='write') >= 8, observations
        read = await tools.call('read_text_file', {'path':str(workspace/'new.txt')}, 'read-1')
        assert read == 'new data', repr(read)
        denied = await tools.call('write_file', {'path':str(root/'outside.txt'),'content':'denied'}, 'write-2')
        assert 'tool_error' in denied, denied
        assert not (root/'outside.txt').exists()
asyncio.run(main())
'''
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=45,
                env={**os.environ, 'ATSUITE_RUNTIME':'mcp', 'PROVIDER':'', 'ATSUITE_SESSION_ROOT': directory})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
