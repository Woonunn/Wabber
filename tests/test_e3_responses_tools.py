"""Check namespace translation without allowing generated-name repair."""

import copy
import unittest

from experiments.e3.responses_tools import FlatTools


class FlatToolTests(unittest.TestCase):
    def catalog(self):
        return {"tools": [{"type": "function", "name": "list_mcp_resources", "parameters": {}},
            {"type": "namespace", "name": "mcp__benchmark", "description": "Benchmark tools.", "tools": [
                {"type": "function", "name": "read_file", "description": "Read the file.",
                 "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]}]}

    def test_catalog_history_forced_choice_and_stream_items_roundtrip(self):
        payload = self.catalog()
        arguments = '{"path":"exact bytes preserved"}'
        native = {"type": "function_call", "name": "read_file", "namespace": "mcp__benchmark",
                  "id": "item_1", "call_id": "call_1", "arguments": arguments}
        result = {"type": "function_call_output", "call_id": "call_1", "output": "unchanged output"}
        payload.update(input=[copy.deepcopy(native), copy.deepcopy(result)],
                       tool_choice={"type": "function", "namespace": "mcp__benchmark", "name": "read_file"})
        mapper = FlatTools(payload)
        self.assertEqual([t["name"] for t in payload["tools"]], ["list_mcp_resources", "mcp__benchmark__read_file"])
        self.assertEqual(payload["tools"][1]["description"], "Benchmark tools.\n\nRead the file.")
        self.assertEqual(payload["input"][1], result)
        self.assertEqual(payload["input"][0]["arguments"], arguments)
        self.assertNotIn("namespace", payload["input"][0])
        self.assertEqual(payload["tool_choice"]["name"], "mcp__benchmark__read_file")
        for kind in ("response.output_item.added", "response.output_item.done", "response.completed"):
            event = {"type": kind, "item": copy.deepcopy(payload["input"][0]),
                     "response": {"output": [copy.deepcopy(payload["input"][0])]}}
            mapper.restore(event)
            self.assertEqual(event["item"], native)
            self.assertEqual(event["response"]["output"], [native])

    def test_unknown_names_and_harmony_tokens_are_never_repaired(self):
        mapper = FlatTools(self.catalog())
        for name in ("read_file", "mcp__benchmark__read_file<|channel|>commentary", "shell"):
            event = {"type": "function_call", "name": name, "arguments": "{}"}
            expected = copy.deepcopy(event)
            mapper.restore(event)
            self.assertEqual(event, expected)
        event = {"type": "function_call", "name": "mcp__benchmark__read_file", "namespace": "unknown"}
        expected = copy.deepcopy(event)
        mapper.restore(event)
        self.assertEqual(event, expected)

    def test_collisions_unsupported_types_and_undeclared_history_fail_closed(self):
        payload = self.catalog()
        payload["tools"].append({"type": "function", "name": "mcp__benchmark__read_file"})
        with self.assertRaisesRegex(ValueError, "colliding"):
            FlatTools(payload)
        payload = self.catalog()
        payload["tools"][1]["tools"][0]["type"] = "custom"
        with self.assertRaises(ValueError):
            FlatTools(payload)
        payload = self.catalog()
        payload["input"] = [{"type": "function_call", "name": "invented", "namespace": "mcp__benchmark"}]
        with self.assertRaisesRegex(ValueError, "absent"):
            FlatTools(payload)


if __name__ == "__main__":
    unittest.main()
