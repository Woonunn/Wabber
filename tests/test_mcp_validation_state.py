"""Rejecting arguments before execution differs from a failing stateful Tool body."""

import os
import tempfile
import unittest
from unittest.mock import patch

from fastmcp import Client, FastMCP
from pydantic import TypeAdapter

from atsuite_sdk.abstract import UnifiedAgentTool
from atsuite_sdk.mcp_server import ToolValidationStateMiddleware, wrap_tool
from atsuite_sdk.state import StateRuntime


class ValidationStateTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_arguments_have_zero_accesses_and_never_execute_the_tool(self):
        calls = []

        def write_note(input_data: str, short_description: str):
            calls.append(input_data)
            return "written"

        server = FastMCP("argument-rejection-test")
        server.add_middleware(ToolValidationStateMiddleware())
        server.tool(wrap_tool(UnifiedAgentTool(write_note, stateful=True)))
        async with Client(server) as client:
            result = await client.call_tool("write_note", {"args": {"input_data": "[]", "short_description": "note"}},
                                            raise_on_error=False)
        self.assertTrue(result.is_error)
        self.assertEqual(calls, [])
        logical = result.meta["atsuite"]["logical_state"]
        self.assertTrue(logical["complete"])
        self.assertFalse(logical["tool_executed"])
        self.assertEqual(logical["accesses"], [])

    async def test_validation_error_inside_the_body_keeps_actual_state_reads_and_writes(self):
        class Box:
            def __init__(self):
                self.value = 0

        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {
            "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": temporary,
        }):
            runtime = StateRuntime()
            box = runtime.register_object("box", Box(), __name__, session_scoped=True)

            def change_then_fail(value: int):
                box.value = value
                TypeAdapter(int).validate_python("invalid")

            server = FastMCP("body-validation-test")
            server.add_middleware(ToolValidationStateMiddleware())
            server.tool(wrap_tool(UnifiedAgentTool(change_then_fail, stateful=True)))
            with patch("atsuite_sdk.state._RUNTIME", runtime):
                async with Client(server) as client:
                    result = await client.call_tool("change_then_fail", {"value": 7}, raise_on_error=False)
            self.assertTrue(result.is_error)
            self.assertEqual(box.value, 7)
            accesses = result.meta["atsuite"]["logical_state"]["accesses"]
            self.assertEqual({a["operation"] for a in accesses}, {"read", "write"})
            self.assertGreater(sum(a["bytes"] for a in accesses), 0)


if __name__ == "__main__":
    unittest.main()
