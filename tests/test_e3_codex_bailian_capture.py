"""Timing must survive failures and keep customer simulation separate from backend work."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from experiments.e3.codex_bailian_capture import TimedTools
from experiments.e3.workload_pilot import PilotTools


class TimedToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_backend_and_customer_boundaries_are_recorded_without_changing_results(self):
        events = []
        recorder = SimpleNamespace(emit=lambda kind, **values: events.append({"kind": kind, **values}))
        tool = TimedTools(recorder, None)
        with patch.object(PilotTools, "call", new=AsyncMock(return_value="result")):
            self.assertEqual(await tool.call("read_text_file", {}, "call-1"), "result")
        self.assertEqual(events[-1]["category"], "backend_tool")
        self.assertGreaterEqual(events[-1]["ended_ns"], events[-1]["started_ns"])
        with patch.object(PilotTools, "speak", new=AsyncMock(return_value={"message": "yes"})):
            self.assertEqual(await tool.speak("confirm"), {"message": "yes"})
        self.assertEqual(events[-1]["kind"], "customer_timing")
        self.assertTrue(events[-1]["model_invoked"])

    async def test_exception_is_preserved_with_a_terminal_timing_record(self):
        events = []
        recorder = SimpleNamespace(emit=lambda kind, **values: events.append({"kind": kind, **values}))
        tool = TimedTools(recorder, None)
        with patch.object(PilotTools, "call", new=AsyncMock(side_effect=RuntimeError("failed"))):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                await tool.call("speak_to_user", {}, "call-2")
        self.assertEqual(events[-1]["error_type"], "RuntimeError")
        self.assertEqual(events[-1]["category"], "customer_simulation")
        self.assertGreaterEqual(events[-1]["duration_s"], 0)


if __name__ == "__main__":
    unittest.main()
