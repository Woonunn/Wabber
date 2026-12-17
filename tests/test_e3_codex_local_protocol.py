"""Run the actual Codex CLI against local MCP and fake inference, without API credentials."""

import asyncio
import json
import shutil
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from experiments.e3.codex_capture import run
from experiments.e3.omp_api_timing import TimingProxy


@unittest.skipUnless(shutil.which("codex"), "Native Codex CLI is not installed")
class LocalProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_namespace_tool_call_then_native_final_answer(self):
        from fastmcp import FastMCP
        import uvicorn

        observed, requests = [], []
        mcp = FastMCP("offline-protocol-test")

        @mcp.tool
        def check_number(value: int) -> str:
            """Record the supplied number in this local protocol test."""
            observed.append(value)
            return "checked " + str(value)

        class FakeInference(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(request)
                number = len(requests)
                response = {"id": f"resp_{number}", "object": "response", "created_at": int(time.time()),
                            "status": "in_progress", "model": "offline-model", "output": []}
                events = [{"type": "response.created", "response": dict(response)}]
                if number == 1:
                    item = {"id": "fc_1", "type": "function_call", "call_id": "call_1",
                            "name": "mcp__benchmark__check_number", "arguments": '{"value":7}', "status": "completed"}
                    events += [{"type": "response.output_item.added", "output_index": 0,
                                "item": {**item, "arguments": "", "status": "in_progress"}},
                               {"type": "response.function_call_arguments.delta", "output_index": 0,
                                "item_id": "fc_1", "delta": item["arguments"]},
                               {"type": "response.function_call_arguments.done", "output_index": 0,
                                "item_id": "fc_1", "arguments": item["arguments"]}]
                else:
                    part = {"type": "output_text", "text": "done", "annotations": []}
                    item = {"id": "msg_1", "type": "message", "role": "assistant",
                            "status": "completed", "content": [part]}
                    events += [{"type": "response.output_item.added", "output_index": 0,
                                "item": {**item, "content": [], "status": "in_progress"}},
                               {"type": "response.content_part.added", "output_index": 0,
                                "content_index": 0, "item_id": "msg_1", "part": {**part, "text": ""}},
                               {"type": "response.output_text.delta", "output_index": 0,
                                "content_index": 0, "item_id": "msg_1", "delta": "done"}]
                events.append({"type": "response.output_item.done", "output_index": 0, "item": item})
                response.update(status="completed", output=[item], usage={"input_tokens": 1, "output_tokens": 1,
                    "total_tokens": 2, "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0}})
                events.append({"type": "response.completed", "response": response})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in events:
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                    self.wfile.flush()

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            service = uvicorn.Server(uvicorn.Config(mcp.http_app(path="/mcp"), log_level="error"))
            thread = threading.Thread(target=service.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            inference = ThreadingHTTPServer(("127.0.0.1", 0), FakeInference)
            threading.Thread(target=inference.serve_forever, daemon=True).start()
            api = root / "api"
            api.mkdir()
            proxy = TimingProxy(api, f"http://127.0.0.1:{inference.server_port}/v1", "offline-model",
                                api_path="responses", flat_tool_namespaces=True)
            summary = None
            try:
                async with asyncio.timeout(10):
                    while not service.started:
                        await asyncio.sleep(.05)
                home = root / "codex-home"
                home.mkdir()
                manifest = root / "task.json"
                manifest.write_text(json.dumps({"tasks": [{"task_id": "offline", "tool_definitions": [{"name": "check_number"}]}]}))
                overrides = {"model_provider": '"offline"', "model_providers.offline.name": '"Local fake"',
                    "model_providers.offline.base_url": json.dumps(proxy.base_url),
                    "model_providers.offline.env_key": '"E3_OFFLINE_FAKE_KEY"',
                    "model_providers.offline.wire_api": '"responses"',
                    "model_providers.offline.requires_openai_auth": "false",
                    "model_providers.offline.supports_websockets": "false",
                    "model_providers.offline.request_max_retries": "0",
                    "model_providers.offline.stream_max_retries": "0"}
                with patch.dict("os.environ", {"CODEX_HOME": str(home), "E3_OFFLINE_FAKE_KEY": "not-a-real-key"}):
                    result = await run("offline", {"model": {"name": "offline-model", "codex_overrides": overrides},
                        "tool": {"endpoint": f"http://127.0.0.1:{port}"}, "session_timeout_s": 30},
                        root / "capture", manifest=manifest, workload="Retail",
                        prompt="Call the benchmark check_number tool with value 7, then finish.")
                self.assertEqual(result["task_status"], "agent_completed", result)
                self.assertEqual(observed, [7])
                self.assertEqual(result["successful_tool_calls"], 1)
                self.assertEqual(len(requests), 2)
                self.assertTrue(all(t["type"] != "namespace" for t in requests[0]["tools"]))
                history = [item for item in requests[1]["input"] if item.get("type") == "function_call"]
                self.assertEqual(history[-1]["name"], "mcp__benchmark__check_number")
                self.assertEqual(history[-1]["arguments"], '{"value":7}')
                self.assertEqual((root / "capture/answer.txt").read_text().strip(), "done")
                summary = await asyncio.to_thread(proxy.finish, True, 2)
                self.assertTrue(summary["complete"])
            finally:
                if summary is None:
                    await asyncio.to_thread(proxy.finish, False, 0)
                service.should_exit = True
                await asyncio.to_thread(thread.join, 10)
                await asyncio.to_thread(inference.shutdown)
                inference.server_close()


if __name__ == "__main__":
    unittest.main()
