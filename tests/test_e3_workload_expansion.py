from contextlib import closing

import pytest
import requests

from experiments.e3 import capture_expansion as pilot
from experiments.e3.stateful import prepare_scientific


@pytest.fixture
def budget_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "REVISION", "v1")
    monkeypatch.setattr(pilot, "RUN", tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    return tmp_path


def test_followup_keeps_first_round_spending(budget_dir, tmp_path, monkeypatch):
    with closing(pilot.budget()) as db, db:
        db.execute("INSERT INTO calls VALUES ('first-round', ?, NULL)", (pilot.LIMIT,))
    monkeypatch.setattr(pilot, "FIRST_RUN", budget_dir)
    monkeypatch.setattr(pilot, "REVISION", "v2")
    monkeypatch.setattr(pilot, "RUN", tmp_path / "second-round")
    with pytest.raises(RuntimeError, match="budget reached"):
        pilot.inference("new-case", 0, [], [])


def test_unconfirmed_call_reserves_budget_and_blocks_next_call(budget_dir, monkeypatch):
    monkeypatch.setattr(pilot, "LIMIT", pilot.RESERVE)
    attempts = []

    def lost_response(*args, **kwargs):
        attempts.append(1)
        raise requests.Timeout()

    monkeypatch.setattr(pilot.requests, "post", lost_response)
    with pytest.raises(requests.Timeout):
        pilot.inference("case1", 0, [], [])
    with pytest.raises(RuntimeError, match="budget reached"):
        pilot.inference("case2", 0, [], [])
    assert attempts == [1]
    with closing(pilot.budget()) as db:
        assert db.execute("SELECT hold, usage FROM calls").fetchall() == [
            (pilot.RESERVE, None)
        ]


def test_confirmed_call_charges_conservative_token_cost(budget_dir, monkeypatch):
    class Response:
        status_code = 200

        def json(self):
            return {
                "model": pilot.MODEL,
                "id": "receipt",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
            }

    monkeypatch.setattr(pilot.requests, "post", lambda *args, **kwargs: Response())
    answer = pilot.inference("case", 0, [], [])
    assert answer["content"] == "ok"
    assert (budget_dir / "case/api-00.json").is_file()
    with closing(pilot.budget()) as db:
        assert db.execute(
            "SELECT hold FROM calls WHERE usage IS NOT NULL"
        ).fetchall() == [(50,)]


@pytest.mark.parametrize("seeds", [(), (1, 1), (-1,), (True,)])
def test_invalid_seeds_fail_before_writing(tmp_path, seeds):
    output = tmp_path / "science"
    with pytest.raises(ValueError, match="seeds"):
        prepare_scientific(output, [2], seeds=seeds)
    assert not output.exists()
