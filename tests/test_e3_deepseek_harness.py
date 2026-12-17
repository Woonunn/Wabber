"""Check native Messages assembly and exact tool/result correlation."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.e3.capture_deepseek_harness import decisions, rpc_measurements
from experiments.e3.deepseek_harness_timing import apply_event


def test_stream_assembles_split_tool_json_and_completion():
    row = {}
    apply_event(row, {"type": "message_start", "message": {"id": "r1", "model": "deepseek-flash"}}, 10)
    apply_event(row, {"type": "content_block_start", "index": 0,
        "content_block": {"type": "tool_use", "id": "c1", "name": "mcp__benchmark__read_file", "input": {}}}, 11)
    for part in ('{"path":', '"/tmp/a"}'):
        apply_event(row, {"type": "content_block_delta", "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": part}}, 12)
    apply_event(row, {"type": "content_block_stop", "index": 0}, 13)
    assert row["content"][0]["input"] == {"path": "/tmp/a"}
    assert row["content"][0]["released_ns"] == 13
    assert not row.get("stream_complete")
    apply_event(row, {"type": "message_stop"}, 14)
    assert row["stream_complete"] is True


def test_native_results_match_call_ids(tmp_path):
    (tmp_path / "dsh").mkdir()
    (tmp_path / "api").mkdir()
    native = [{"type": "tool/call", "time": 100, "data": {
        "callId": "c1", "name": "mcp__benchmark__read_file", "arguments": '{"path":"/a"}'}},
        {"type": "tool/result", "time": 120, "data": {"message": {
            "toolCallId": "c1", "content": [{"type": "text", "text": "abc"}]}}}]
    (tmp_path / "dsh/events.jsonl").write_text("".join(json.dumps({"event": {
        "method": "session.event", "params": {"event": e}}}) + "\n" for e in native))
    request = {"content": [{"type": "tool_use", "id": "c1", "name": "mcp__benchmark__read_file",
                            "input": {"path": "/a"}, "released_ns": 99}]}
    (tmp_path / "api/llm-api-calls.jsonl").write_text(json.dumps(request) + "\n")
    call = decisions(tmp_path)[0]["frozen_output"]["calls"][0]
    assert call["name"] == "read_file" and call["native_output"][0]["text"] == "abc"
    rpc = rpc_measurements(tmp_path, {"id": "t", "workload": "Filesystem"})[0]
    assert rpc["roundtrip_s"] == .02 and rpc["complete"]


class TestDeepSeekHarness(unittest.TestCase):
    def test_stream(self):
        test_stream_assembles_split_tool_json_and_completion()

    def test_call_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            test_native_results_match_call_ids(Path(directory))
