"""Exercise format failures and task contracts with local responses only."""

import json
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from benchmarks.DataSciBench.langgraph_agent.model_client import OpenAICompatibleClient
from experiments.e3.filesystem_validation import corrected_verifier, validate_filesystem
from experiments.e3.prepare_workload_71 import FIXTURE, MCPMARK, TEMPLATES, solve_filesystem
from experiments.e3.workload_pilot import PilotTools


class CustomerTests(unittest.IsolatedAsyncioTestCase):
    async def test_plain_customer_message_and_stop_need_one_request_each(self):
        config = {"name": "fixture", "base_url": "http://127.0.0.1:1/v1", "seed": 17, "max_tokens": 50}
        recorder = SimpleNamespace(emit=lambda *a, **k: None)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-dummy-key"}):
            client = OpenAICompatibleClient(recorder, config)
        self.addAsyncCleanup(client.aclose)
        tools = PilotTools(recorder, None, client, [{"role": "system", "content": "Act as a customer."}])
        for text in ('I would like to return order #123. "Thanks"', "###STOP###"):
            response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                message=SimpleNamespace(content=text, tool_calls=None))], id="offline", model="fixture",
                model_dump=lambda **kw: {"usage": {}, "choices": [{"message": {"content": text}}]})
            with patch.object(client.client.chat.completions, "create", new=AsyncMock(return_value=response)) as api:
                self.assertEqual(await tools.speak("How can I help?"), {"message": text})
                api.assert_awaited_once()
                self.assertNotIn("response_format", api.call_args.kwargs)
                self.assertNotIn("tools", api.call_args.kwargs)
                self.assertEqual(tools.user_messages[-1]["content"], text)
        self.assertTrue(tools.user_stopped)
        with patch.object(client.client.chat.completions, "create", new=AsyncMock()) as api:
            self.assertEqual(await tools.speak("Goodbye"), {"message": "###STOP###"})
            api.assert_not_awaited()

    async def test_agent_json_remains_strict_and_truncated_customers_are_rejected(self):
        config = {"name": "fixture", "base_url": "http://127.0.0.1:1/v1", "seed": 17,
                  "max_tokens": 50, "retries": 0}
        recorder = SimpleNamespace(emit=lambda *a, **k: None)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-dummy-key"}):
            client = OpenAICompatibleClient(recorder, config)
        self.addAsyncCleanup(client.aclose)
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
            message=SimpleNamespace(content="ordinary text", tool_calls=None))],
            model_dump=lambda **kw: {"usage": {}})
        with patch.object(client.client.chat.completions, "create", new=AsyncMock(return_value=response)) as api:
            with self.assertRaises(json.JSONDecodeError):
                await client.decide("ACT", 1, [])
            self.assertEqual(api.call_args.kwargs["response_format"], {"type": "json_object"})
            response.choices[0].finish_reason = "length"
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                await client.decide("USER", 1, [])

    async def test_empty_customer_output_fails_without_another_paid_generation(self):
        config = {"name": "fixture", "base_url": "http://127.0.0.1:1/v1", "seed": 17,
                  "max_tokens": 50, "retries": 2}
        recorder = SimpleNamespace(emit=lambda *a, **k: None)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-dummy-key"}):
            client = OpenAICompatibleClient(recorder, config)
        self.addAsyncCleanup(client.aclose)
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
            message=SimpleNamespace(content="     ", tool_calls=None))], model_dump=lambda **kw: {"usage": {}})
        with patch.object(client.client.chat.completions, "create", new=AsyncMock(return_value=response)) as api:
            with self.assertRaisesRegex(ValueError, "Empty customer"):
                await client.decide("USER", 1, [])
            api.assert_awaited_once()


class FilesystemContracts(unittest.TestCase):
    def test_any_valid_position_is_accepted_but_missing_and_short_matches_fail(self):
        template = "standard/file_context/pattern_matching"
        original = (MCPMARK / "tasks/filesystem" / template / "verify.py").read_text()
        fixed = corrected_verifier(template, original)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grader = root / "verify.py"
            grader.write_text(fixed)
            functions = runpy.run_path(str(grader))
            reference = "0123456789" * 8
            (root / "large_file.txt").write_text(reference)
            (root / "file_01.txt").write_text(reference)
            (root / "answer.txt").write_text("file_01.txt,2\n")
            self.assertTrue(functions["verify_matches_are_correct"](root))
            self.assertTrue(functions["verify_match_length_is_30_plus"](root))
            grader.write_text(original)
            self.assertFalse(runpy.run_path(str(grader))["verify_matches_are_correct"](root))
            for content in ("", "file_01.txt,52\n", "file_01.txt,0\n", "file_02.txt,1\n"):
                (root / "answer.txt").write_text(content)
                self.assertFalse(functions["verify_matches_are_correct"](root))

    def test_all_templates_keep_witnesses_and_reject_mutated_inputs(self):
        for template in TEMPLATES:
            with self.subTest(template=template), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                workspace, inputs = root / "workspace", root / "inputs"
                shutil.copytree(FIXTURE, inputs)
                shutil.copytree(inputs, workspace)
                grader = root / "verify.py"
                original = (MCPMARK / "tasks/filesystem" / template / "verify.py").read_text()
                grader.write_text(corrected_verifier(template, original))
                task = {"input_dir": str(inputs), "verify": str(grader), "source_template": template}
                self.assertFalse(validate_filesystem(task, workspace)["ok"])
                solve_filesystem(template, workspace, grader)
                self.assertTrue(validate_filesystem(task, workspace)["ok"])
                target = workspace / ("duplicates/file_01.txt" if template.endswith("/duplicates_searching") else "file_01.txt")
                target.write_text("altered original input")
                result = validate_filesystem(task, workspace)
                self.assertFalse(result["ok"])
                self.assertIn(str(target.relative_to(workspace)), result["changed_or_missing_inputs"])

    def test_contract_patch_refuses_an_unreviewed_upstream_version(self):
        with self.assertRaises(ValueError):
            corrected_verifier("standard/file_context/pattern_matching", "different verifier")

    def test_both_duplicates_cannot_be_changed_to_the_same_wrong_content(self):
        template = "standard/file_context/duplicates_searching"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, workspace = root / "inputs", root / "workspace"
            shutil.copytree(FIXTURE, inputs)
            shutil.copytree(inputs, workspace)
            grader = MCPMARK / "tasks/filesystem" / template / "verify.py"
            solve_filesystem(template, workspace, grader)
            for name in ("file_01.txt", "file_02.txt"):
                (workspace / "duplicates" / name).write_text("same wrong content")
            result = validate_filesystem({"input_dir": str(inputs), "verify": str(grader),
                "source_template": template}, workspace)
            self.assertTrue(result["upstream_grader_ok"])
            self.assertFalse(result["ok"])
            self.assertEqual(len(result["changed_or_missing_inputs"]), 2)


if __name__ == "__main__":
    unittest.main()
