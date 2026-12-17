"""Receive native Codex OTLP in a separate process, outside tensor serialization's GIL."""

import argparse
import http.client
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from experiments.e3.codex_api_timing import ATTRIBUTES, summarize


def serve(output: Path) -> None:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == "/shutdown":
                self.send_response(200)
                self.end_headers()
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.path != "/v1/traces" or not 0 < size <= 32 * 1024**2:
                    raise ValueError("Invalid OTLP request")
                body = json.loads(self.rfile.read(size))
                spans = []
                for resource in body.get("resourceSpans", []):
                    for scope in resource.get("scopeSpans", []):
                        for raw in scope.get("spans", []):
                            span = {key: raw[key] for key in ("name", "traceId", "spanId", "startTimeUnixNano", "endTimeUnixNano")}
                            span.update(parentSpanId=raw.get("parentSpanId"), status=raw.get("status", {"code": 0}),
                                attributes={a["key"]: next(iter(a["value"].values())) for a in raw.get("attributes", []) if a["key"] in ATTRIBUTES})
                            spans.append(span)
                with lock, (output / "otel-spans.jsonl").open("a") as stream:
                    stream.write("".join(json.dumps(span) + "\n" for span in spans))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    self.wfile.write(b"{}")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # Saved spans still require complete per-response receipt checks at finalization.
            except Exception as exc:
                with lock, (output / "collector-errors.jsonl").open("a") as stream:
                    stream.write(json.dumps({"error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                try:
                    self.send_error(400)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    (output / "collector-ready.json").write_text(json.dumps({"port": server.server_port}))
    try:
        server.serve_forever(poll_interval=.05)
    finally:
        server.server_close()


class ProcessTimingCollector:
    """Keep the native timing contract and never export credentials or prompt bodies."""

    def __init__(self, output: Path):
        self.output = output
        self.log = (output / "collector.log").open("w")
        self.process = subprocess.Popen([sys.executable, "-m", "experiments.e3.codex_subscription_collector",
            "--output", str(output)], cwd=Path(__file__).resolve().parents[2], stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                self.port = json.loads((output / "collector-ready.json").read_text())["port"]
                return
            except (FileNotFoundError, json.JSONDecodeError):
                if self.process.poll() is not None:
                    break
                time.sleep(.02)
        self.process.terminate()
        self.process.wait()
        self.log.close()
        raise RuntimeError("Independent OTLP collector failed to start")

    def config(self) -> dict:
        return {"otel.exporter": '"none"', "otel.log_user_prompt": "false",
            "otel.trace_exporter": '{otlp-http={endpoint="http://127.0.0.1:' + str(self.port) + '/v1/traces",protocol="json"}}'}

    def finish(self, clean_exit: bool) -> dict:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request("POST", "/shutdown", b"")
            connection.getresponse().read()
            self.process.wait(timeout=10)
        finally:
            connection.close()
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait()
            self.log.close()
        def records(name):
            path = self.output / name
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        rollout = records("rollout.jsonl")
        contexts = [row["payload"] for row in rollout if row["type"] == "turn_context"]
        expected = None
        if contexts:
            expected = len({row["payload"]["response_id"] for row in rollout if row["type"] == "token_usage_record"
                            and row["payload"]["turn_id"] == contexts[-1]["turn_id"]})
        errors = records("collector-errors.jsonl")
        calls, report = summarize(records("otel-spans.jsonl"), expected, clean_exit and self.process.returncode == 0 and not errors)
        report.update(collector_process=True, collector_exit_code=self.process.returncode, collector_errors=errors)
        (self.output / "llm-api-calls.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
        (self.output / "llm-api-summary.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    serve(parser.parse_args().output)
