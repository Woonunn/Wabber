"""Codex captures must not expose scoring answers or claim unvalidated success."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from experiments.e3.codex_capture import outcome, prompt_for
from experiments.e3.capture_model import capture_all


class CodexCaptureTests(unittest.TestCase):
    def test_prompt_excludes_verification(self):
        task = {"prompt": "Review PR 1", "project": "test", "verification": {"secret": "hidden answer"}}
        prompt = prompt_for(task, "ClaudeCodeReview", "session-1")
        self.assertNotIn("hidden answer", prompt)
        self.assertIn("uid=session-1", prompt)
        self.assertIn("select repository test", prompt)

    def test_native_completion_is_not_business_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "result.json").write_text(json.dumps({"exit_code": 0, "timeout": False, "ended_ns": 1,
                                                         "uid": "x", "model": "gpt-6-luna"}))
            events = [{"type": "thread.started", "thread_id": "thread"},
                      {"type": "item.completed", "item": {"type": "mcp_tool_call", "status": "failed",
                                                           "error": {"message": "approval required"}}},
                      {"type": "item.completed", "item": {"type": "mcp_tool_call", "status": "completed"}},
                      {"type": "turn.completed", "usage": {"input_tokens": 10}}]
            (root / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            result = outcome(root)
            self.assertEqual(result["task_status"], "agent_completed")
            self.assertIsNone(result["business_success"])
            self.assertEqual(result["tool_calls"], 2)
            self.assertEqual(result["successful_tool_calls"], 1)
            events.pop()
            (root / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            self.assertEqual(outcome(root)["task_status"], "failed")

    def test_native_failure_message_reaches_the_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "result.json").write_text(json.dumps({"exit_code":1,"timeout":False,
                "ended_ns":1,"uid":"x","model":"fixture"}))
            events = [{"type":"thread.started","thread_id":"thread"},
                      {"type":"turn.failed","error":{"message":"Tool call validation failed"}}]
            (root / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            self.assertEqual(outcome(root)["error"], "Tool call validation failed")


class CodexInputTests(unittest.IsolatedAsyncioTestCase):
    async def test_codex_does_not_require_a_previous_models_capture_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agent = root / "agent.json"
            agent.write_text(json.dumps({"model": {"seed": 17}}))
            tasks = [{"id": str(i), "agent_config": str(agent), "capture": None} for i in range(213)]
            with patch("experiments.e3.capture_model.prepared", return_value={"tasks": tasks}), \
                 patch("experiments.e3.capture_model._capture", new_callable=AsyncMock) as capture:
                await capture_all(root, root / "out", {"provider": "codex", "name": "gpt-6-luna"}, 6,
                                  heavy_concurrency=3)
            self.assertEqual(len(capture.call_args.args[1]), 213)
            self.assertIsNone(capture.call_args.args[1]["0"]["trace"])
            self.assertEqual(capture.call_args.args[5], 6)
            self.assertEqual(capture.call_args.kwargs["heavy_concurrency"], 3)
