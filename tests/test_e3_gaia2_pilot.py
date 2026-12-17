"""Check snapshot accounting and restoration audits without model/API calls."""

import json

import pytest

from experiments.e3 import gaia2_pilot as pilot


def test_api_messages_matches_are_roles_and_rejects_lost_attachments():
    assert pilot.api_messages([{"role": "tool-call", "content": "call"},
                               {"role": "tool-response", "content": "result"}]) == [
        {"role": "assistant", "content": "call"}, {"role": "user", "content": "result"}]
    with pytest.raises(ValueError):
        pilot.api_messages([{"role": "user", "content": "image", "attachments": ["image"]}])


def test_tool_accesses_preserves_repeated_snapshots_and_undeclared_writes():
    before = {"Emails": {"bytes": 100, "sha256": "before"}}
    after = {"Emails": {"bytes": 100, "sha256": "after"}}
    read = pilot.tool_accesses(before, before, False, True)
    assert sum(a["bytes"] for a in read + read) == 200
    assert [a["operation"] for a in pilot.tool_accesses(before, after, False, True)] == ["read", "write"]
    assert [a["operation"] for a in pilot.tool_accesses(before, before, True, True)] == ["read", "write"]
    assert pilot.tool_accesses(before, after, True, False) == []


def test_roundtrip_rejects_loss_and_never_mutates_live_app(monkeypatch):
    monkeypatch.setattr(pilot, "encoded", lambda value: json.dumps(value).encode())

    class App:
        name = "Emails"

        def __init__(self, value=7):
            self.value = value

        def get_state(self):
            return {"value": self.value}

        def __deepcopy__(self, memo):
            raise AssertionError("Resource owners must be reconstructed, never copied")

        def load_state(self, state):
            self.value = state["value"] - 1

    live = App()
    result = pilot.roundtrip_audit([live])
    assert result[0]["json_roundtrip_equal"] is False
    assert live.value == 7


def test_verified_plan_rejects_changed_original_task(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "OUTPUT", tmp_path)
    task = tmp_path / "original.json"
    task.write_text('{"prompt":"original"}')
    source = tmp_path / "sources/execution-validation.parquet"
    source.parent.mkdir()
    source.write_bytes(b"sealed dataset")
    plan = {"files": {}, "tasks": [{"path": str(task), "sha256": pilot.checksum(task)}],
            "dataset": {"sha256": pilot.checksum(source)}}
    pilot.write(tmp_path / "plan.json", plan)
    pilot.write(tmp_path / "seal.json", {"plan_sha256": pilot.checksum(tmp_path / "plan.json")})
    assert pilot.verified_plan() == plan
    task.write_text('{"prompt":"modified"}')
    with pytest.raises(AssertionError):
        pilot.verified_plan()
