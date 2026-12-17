"""Official Retail capture keeps the matching task count and termination semantics."""

import unittest
from unittest.mock import AsyncMock, patch

from experiments.e3.capture_codex_deepseek import verify_plan
from experiments.e3.capture_deepseek_retail61 import OfficialTimedTools


class OfficialHarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_official_stop_token_is_matched_inside_text(self):
        tool = OfficialTimedTools.__new__(OfficialTimedTools)
        tool.user_stopped = False
        with patch('experiments.e3.codex_bailian_capture.TimedTools.speak', new=AsyncMock(return_value={'message': 'Thanks. ###STOP###'})):
            reply = await tool.speak('Done')
        self.assertTrue(tool.user_stopped)
        self.assertEqual(reply['message'], 'Thanks. ###STOP###')

    def test_selected_count_is_sealed_in_plan(self):
        plan = {'model': 'deepseek-v4.1-flash', 'tasks': [{}] * 61, 'expected_tasks': 61}
        with patch('experiments.e3.codex_gpt_oss.load_plan', return_value=plan):
            self.assertEqual(verify_plan(), plan)
            plan['expected_tasks'] = 60
            with self.assertRaises(AssertionError):
                verify_plan()


if __name__ == '__main__':
    unittest.main()
