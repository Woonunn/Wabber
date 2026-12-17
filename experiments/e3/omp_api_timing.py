"""Time every upstream HTTP attempt through its full response stream."""

import http.client
import hashlib
import json
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from experiments.e3.codex_api_timing import union_seconds
from experiments.e3.responses_tools import FlatTools


class TimingProxy:
    """Loopback-only streaming relay; never save credentials or request bodies."""

    def __init__(self, output: Path, upstream: str, model: str, *, require_stream: bool = True,
                 api_path: str = "chat/completions", request_overrides: dict | None = None,
                 flat_tool_namespaces: bool = False, request_transform: Callable[[dict], None] | None = None):
        target = urlsplit(upstream)
        if target.scheme not in {"http", "https"} or target.username or target.query or target.fragment:
            raise ValueError("Invalid upstream API URL")
        if api_path not in {"chat/completions", "responses"}:
            raise ValueError("Unsupported API endpoint")
        if flat_tool_namespaces and (api_path != "responses" or not require_stream):
            raise ValueError("Namespace translation requires streaming Responses")
        self.output, self.calls, self.lock = output, [], threading.Lock()
        round_keys = {}
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/v1/" + api_path:
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 64 * 1024**2:
                    self.send_error(400)
                    return
                body = self.rfile.read(length)
                payload = json.loads(body)
                streaming = payload.get("stream", False)
                if (payload.get("model") != model or not isinstance(streaming, bool)
                        or (require_stream and not streaming)):
                    self.send_error(400, "Expected pinned streaming model")
                    return
                payload.update(request_overrides or {})
                try:
                    tool_map = FlatTools(payload) if flat_tool_namespaces else None
                    if request_transform:
                        request_transform(payload)
                except (KeyError, TypeError, ValueError):
                    self.send_error(400, "Invalid tool catalog or reference")
                    return
                body = json.dumps(payload).encode()
                request_key = hashlib.sha256(body).hexdigest()
                call = {"api_call_id": uuid.uuid4().hex, "trace_id": output.name,
                        "started_ns": time.time_ns(), "ended_ns": None, "model": model,
                        "warmup": False, "transport": "http_sse" if streaming else "http_json", "source": "upstream_http_stream_proxy",
                        "http_status": None, "stream_complete": False}
                with proxy.lock:
                    if request_key not in round_keys:
                        round_keys[request_key] = len(round_keys) + 1
                    call["round"] = round_keys[request_key]
                    call["attempt"] = 1 + sum(c["round"] == call["round"] for c in proxy.calls)
                    proxy.calls.append(call)
                    with (output / "llm-api-events.jsonl").open("a") as stream:
                        stream.write(json.dumps({"event": "start", **call}) + "\n")
                connection_type = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
                connection = connection_type(target.hostname, target.port, timeout=240)
                sent_headers = False
                def forward(data):
                    if call.get("downstream_disconnected"):
                        return
                    try:
                        self.wfile.write(data)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        # Codex can close after response.completed; still drain the upstream to EOF.
                        call["downstream_disconnected"] = True
                try:
                    headers = {k: v for k, v in self.headers.items()
                               if k.lower() not in {"host", "connection", "accept-encoding", "transfer-encoding", "content-length"}}
                    headers["Accept-Encoding"] = "identity"
                    headers["Content-Length"] = str(len(body))
                    connection.request("POST", target.path.rstrip("/") + "/" + api_path, body, headers)
                    response = connection.getresponse()
                    call["http_status"] = response.status
                    if response.getheader("Retry-After"):
                        call["retry_after"] = response.getheader("Retry-After")
                    self.send_response(response.status)
                    for name in ("Content-Type", "Retry-After", "X-Request-Id"):
                        if response.getheader(name):
                            self.send_header(name, response.getheader(name))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    sent_headers = True
                    tail, done, pending = b"", False, b""
                    translate = tool_map is not None and 200 <= response.status < 300
                    while chunk := response.read1(65536):
                        # Retain only the SSE completion marker, never response contents.
                        combined = tail + chunk
                        if api_path == "responses":
                            pending += chunk
                            while b"\n" in pending:
                                line, pending = pending.split(b"\n", 1)
                                if not line.startswith(b"data:"):
                                    if translate:
                                        forward(line + b"\n")
                                    continue
                                try:
                                    event = json.loads(line[5:])
                                except ValueError:
                                    if translate:
                                        forward(line + b"\n")
                                    continue
                                if event.get("type") == "response.completed":
                                    done = True
                                    completed = event.get("response", {})
                                    call["response_metadata"] = {k: completed[k] for k in
                                        ("id", "model", "provider", "usage", "status") if k in completed}
                                if translate:
                                    tool_map.restore(event)
                                    forward(b"data: " + json.dumps(event).encode() + b"\n")
                        else:
                            done = done or b"data: [DONE]" in combined
                        tail = combined[-32:]
                        if not translate:
                            forward(chunk)
                    if translate and pending:
                        forward(pending)
                    call["stream_complete"] = done if streaming and 200 <= response.status < 300 else True
                except Exception as exc:
                    call["error_type"] = type(exc).__name__
                    if not sent_headers:
                        self.send_error(502, "Upstream transport failure")
                finally:
                    call["ended_ns"] = time.time_ns()
                    connection.close()
                    call["termination"] = ("stream_eof" if call["stream_complete"]
                                           else call.get("error_type", "eof_without_completion_marker"))
                    call["duration_s"] = (call["ended_ns"] - call["started_ns"]) / 1e9
                    for key in ("started", "ended"):
                        call[key + "_utc"] = datetime.fromtimestamp(call[key + "_ns"] / 1e9, UTC).isoformat()
                    with proxy.lock:
                        with (output / "llm-api-events.jsonl").open("a") as stream:
                            stream.write(json.dumps({"event": "end", **call}) + "\n")
                    self.close_connection = True

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = False
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def finish(self, clean_exit: bool, expected_messages: int) -> dict:
        """Write all attempts, including retries; missing stream ends invalidate coverage."""
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        calls = sorted(self.calls, key=lambda c: c["started_ns"])
        successful = sum(c["stream_complete"] and c["http_status"] == 200 for c in calls)
        complete = (clean_exit and expected_messages > 0 and successful >= expected_messages
                    and all(c["ended_ns"] and c["stream_complete"] for c in calls))
        attempts_timed = bool(calls) and all(c["ended_ns"] >= c["started_ns"] > 0 for c in calls)
        summary = {"complete": complete, "generation_api_calls": len(calls),
                   "attempt_timing_complete": attempts_timed,
                   "attempt_duration_sum_s": sum(c["duration_s"] for c in calls) if attempts_timed else None,
                   "incomplete_response_streams": sum(not c["stream_complete"] for c in calls),
                   "recorded_model_responses": expected_messages, "successful_http_calls": successful,
                   "llm_api_total_s": sum(c["duration_s"] for c in calls) if complete else None,
                   "llm_api_wall_s": union_seconds([(c["started_ns"], c["ended_ns"]) for c in calls]) if complete else None,
                   "boundary": "Loopback relay upstream request start through full response EOF; includes network and relay overhead, every retry attempt included, backoff excluded; not GPU-only time"}
        (self.output / "llm-api-calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
        (self.output / "llm-api-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
