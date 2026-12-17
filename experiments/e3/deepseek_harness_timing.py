"""Record native DeepSeek Messages streams in a separate local process."""

import argparse
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from experiments.e3.capture_model import write


def apply_event(row: dict, event: dict, received_ns: int) -> None:
    """Retain the native content and tool release boundary without credentials."""
    kind = event.get("type")
    if kind == "message_start":
        message = event["message"]
        row["response_metadata"] = {k: message[k] for k in ("id", "model", "usage") if k in message}
        row["content"] = []
    elif kind == "content_block_start":
        block = dict(event["content_block"])
        block["index"] = event["index"]
        row["content"].append(block)
    elif kind == "content_block_delta":
        block = next(b for b in row["content"] if b["index"] == event["index"])
        delta = event["delta"]
        for key in ("text", "thinking", "signature", "partial_json"):
            if key in delta:
                block[key] = block.get(key, "") + delta[key]
    elif kind == "content_block_stop":
        block = next(b for b in row["content"] if b["index"] == event["index"])
        block["released_ns"] = received_ns
        if block["type"] == "tool_use" and "partial_json" in block:
            block["input"] = json.loads(block.pop("partial_json"))
    elif kind == "message_delta":
        row["response_metadata"].update(event.get("delta", {}))
        row["response_metadata"].setdefault("usage", {}).update(event.get("usage", {}))
    elif kind == "message_stop":
        row["stream_complete"] = True
    elif kind == "error":
        row["provider_error"] = event.get("error")


def serve(output: Path) -> None:
    """Forward only the official Messages endpoint; drain each stream through EOF."""
    output.mkdir(parents=True, exist_ok=True)
    lock, calls = threading.Lock(), []

    def append(name, value):
        with (output / name).open("a") as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/anthropic/v1/messages":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64 * 1024**2:
                self.send_error(400)
                return
            body = self.rfile.read(length)
            payload = json.loads(body)
            if payload.get("model") != "deepseek-flash" or payload.get("stream") is not True:
                self.send_error(400, "Expected pinned streaming DeepSeek Flash")
                return
            # Only benchmark MCP tools are permitted; catch accidental native-tool enablement.
            names = [tool.get("name", "") for tool in payload.get("tools", [])]
            if not names or any(not name.startswith("mcp__benchmark__") for name in names):
                self.send_error(400, "Unexpected non-benchmark tool catalog")
                return
            row = {"api_call_id": uuid4().hex, "model": "deepseek-v4.1-flash", "warmup": False,
                   "source": "official_deepseek_messages_stream_proxy", "transport": "http_sse",
                   "started_ns": time.time_ns(), "ended_ns": None, "http_status": None,
                   "stream_complete": False, "content": [], "attempt": 1}
            with lock:
                row["round"] = len(calls) + 1
                calls.append(row)
                append("llm-api-events.jsonl", {"event": "start", **row})
                append("native-requests.jsonl", {"api_call_id": row["api_call_id"], "request": payload})
            connection = http.client.HTTPSConnection("api.deepseek.com", timeout=300)
            sent = False
            try:
                headers = {k: v for k, v in self.headers.items() if k.lower() not in
                           {"host", "connection", "accept-encoding", "transfer-encoding", "content-length"}}
                headers.update({"Accept-Encoding": "identity", "Content-Length": str(len(body))})
                connection.request("POST", "/anthropic/v1/messages", body, headers)
                response = connection.getresponse()
                row["http_status"] = response.status
                self.send_response(response.status)
                self.send_header("Content-Type", response.getheader("Content-Type", "text/event-stream"))
                self.send_header("Connection", "close")
                self.end_headers()
                sent = True
                pending = b""
                for_chunk = response.read1
                while chunk := for_chunk(65536):
                    if response.status >= 400:
                        row["error_response"] = (row.get("error_response", "") + chunk.decode(errors="replace"))[:8192]
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        continue
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        if line.startswith(b"data:"):
                            event = json.loads(line[5:])
                            apply_event(row, event, time.time_ns())
                    if not row.get("downstream_disconnected"):
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            row["downstream_disconnected"] = True
                if pending.strip():
                    raise ValueError("Unterminated SSE line")
            except Exception as exc:
                row["error_type"] = type(exc).__name__
                if not sent:
                    self.send_error(502, "Official API transport failure")
            finally:
                row["ended_ns"] = time.time_ns()
                row["duration_s"] = (row["ended_ns"] - row["started_ns"]) / 1e9
                row["termination"] = "stream_eof" if row["stream_complete"] else "incomplete"
                metadata = row.setdefault("response_metadata", {})
                metadata["actual_model"] = metadata.get("model")
                metadata["model"] = row["model"]
                metadata["status"] = "completed" if row["stream_complete"] else "incomplete"
                with lock:
                    append("llm-api-events.jsonl", {"event": "end", **row})
                    append("llm-api-calls.jsonl", row)
                connection.close()
                self.close_connection = True

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    write(output / "ready.json", {"base_url": f"http://127.0.0.1:{server.server_port}/anthropic"})
    server.serve_forever(poll_interval=0.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    serve(parser.parse_args().output.resolve())
