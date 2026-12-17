"""Keep provider configuration native and prevent a formal launch after failed science checks."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from experiments.e3.codex_gpt_oss import batch, dimension, stage_input


class CodexOssTests(unittest.IsolatedAsyncioTestCase):
    def test_immutable_staging_satisfies_tensor_loader_path_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root/'original.npz'
            original.write_bytes(b'immutable numerical input')
            allowed = root/'allowed'
            allowed.mkdir()
            staged = stage_input(original, allowed)
            self.assertEqual(staged.resolve().parent, allowed.resolve())
            self.assertTrue(staged.samefile(original))
            self.assertEqual(staged.read_bytes(), original.read_bytes())

    def test_original_matrix_dimension_variants(self):
        self.assertEqual(dimension({'prompt':'A is 2536 by 2536; B has 16 vectors.'}), 2536)
        self.assertEqual(dimension({'prompt':'A has shape 32 by 32, B has 4 vectors.'}), 32)
        with self.assertRaises(ValueError):
            dimension({'prompt':'No matrix dimension'})

    async def test_formal_does_not_launch_when_one_preflight_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for identity in ('a','b','c'):
                directory = root/'preflight'/identity
                directory.mkdir(parents=True)
                (directory/'result.json').write_text(json.dumps({'validation':{'ok':identity!='c'},
                    'error':None,'D_complete':True,'tool_calls':4}))
            with patch('experiments.e3.codex_gpt_oss.OUTPUT', root), \
                 patch('experiments.e3.codex_gpt_oss.load_plan', return_value={'preflight':['a','b','c']}), \
                 patch('asyncio.create_subprocess_exec', new_callable=AsyncMock) as launched:
                with self.assertRaisesRegex(RuntimeError, 'gate did not pass'):
                    await batch('formal',None)
                launched.assert_not_awaited()

    async def test_custom_provider_reaches_native_codex_command(self):
        from experiments.e3.codex_capture import run
        output_stream = asyncio.StreamReader()
        output_stream.feed_data(b'{"type":"thread.started","thread_id":"fixture"}\n{"type":"turn.completed"}\n')
        output_stream.feed_eof()
        child = SimpleNamespace(stdout=output_stream, returncode=0, wait=AsyncMock(return_value=0),
            stdin=SimpleNamespace(write=lambda value:None, drain=AsyncMock(), close=lambda:None))
        timing = SimpleNamespace(config=lambda:{}, finish=lambda clean:{'complete':False})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps({'tasks':[{'task_id':'fixture','tool_definitions':[]}]}))
            with patch('asyncio.create_subprocess_exec', new_callable=AsyncMock, return_value=child) as launched, \
                 patch('experiments.e3.codex_api_timing.TimingCollector', return_value=timing):
                result = await run('fixture', {'model':{'name':'openai/gpt-oss-20b',
                    'codex_overrides':{'model_provider':'"e3"','model_providers.e3.env_key':'"OPENROUTER_API_KEY"'}},
                    'tool':{'endpoint':'http://127.0.0.1:1'}},root/'capture',manifest=manifest,
                    workload='ScientificComputation',prompt='Solve the supplied problem.')
            args = launched.call_args.args
            self.assertEqual(args[:2], ('codex','exec'))
            self.assertIn('model_provider="e3"',args)
            self.assertIn('model_providers.e3.env_key="OPENROUTER_API_KEY"',args)
            self.assertEqual(result['task_status'],'agent_completed')

    async def test_integration_failure_stops_but_business_failure_keeps_next_case(self):
        for broken in (True, False):
            with self.subTest(integration_failure=broken), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                seen = []
                async def launch(*args, **kwargs):
                    identity = args[args.index('--identity')+1]
                    seen.append(identity)
                    folder = root/'formal'/identity
                    (folder/'result.json').write_text(json.dumps({'validation':{'ok':False},
                        'error':{'message':'HTTP 429'} if broken else None,'D_complete':not broken,'tool_calls':1}))
                    return SimpleNamespace(returncode=0, wait=AsyncMock(return_value=0))
                with patch('experiments.e3.codex_gpt_oss.OUTPUT',root), \
                     patch('experiments.e3.codex_gpt_oss.load_plan',return_value={
                         'preflight':[],'tasks':[{'id':'a'},{'id':'b'}]}), \
                     patch('asyncio.create_subprocess_exec',side_effect=launch):
                    if broken:
                        with self.assertRaisesRegex(RuntimeError,'Capture/compatibility gate failed'):
                            await batch('formal',None)
                        self.assertEqual(seen,['a'])
                    else:
                        await batch('formal',None)
                        self.assertEqual(seen,['a','b'])


if __name__ == '__main__':
    unittest.main()
