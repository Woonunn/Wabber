import pytest

from experiments.e3.expansion_replay import make_graph
from experiments.e3.expand_workloads import write


@pytest.mark.parametrize("native", [False, True])
def test_two_tools_in_one_turn_keep_only_provable_boundaries(tmp_path, native):
    calls = [
        {"id": "a", "function": {"name": "query", "arguments": "{}"}},
        {"id": "b", "function": {"name": "query", "arguments": "{}"}},
        {"id": "c", "function": {"name": "query", "arguments": "{}"}},
    ]
    turns = [calls[:2], calls[2:], []]
    tools = []
    for turn, group in enumerate(turns):
        receipt = {
            "D_s": 0.25,
            "response_id": str(turn),
            "finish_reason": "tool_calls" if group else "stop",
        }
        if native:
            receipt["response"] = {"choices": [{"message": {"tool_calls": group}}]}
        write(tmp_path / f"api-{turn:02}.json", receipt)
        for c in group:
            t = {"name": "query", "args": "{}", "logical_state": {"complete": True}}
            if native:
                t.update(
                    turn=turn,
                    call_id=c["id"],
                    result=["abc"],
                    started_ns=100,
                    ended_ns=200,
                )
            tools.append(t)
    write(tmp_path / "tools.json", tools)
    write(tmp_path / "result.json", {"answer": "[1]", "tool_calls": 3, "llm_calls": 3})
    g, _ = make_graph("test", tmp_path)
    assert g["measurement"]["exact_wait_placement"] is native
    assert g["measurement"]["candidate_D_s"] == 0.75
    if native:
        assert [n["type"] for n in g["nodes"]] == [
            "start",
            "llm",
            "tool_use",
            "tool_use",
            "llm",
            "tool_use",
            "llm",
            "end",
        ]
        tools[1]["call_id"] = "wrong"
        write(tmp_path / "tools.json", tools)
        with pytest.raises(AssertionError):
            make_graph("test", tmp_path)
    else:
        assert g["measurement"]["functional_only"]


def test_rejected_json_preserves_the_exact_parser_error():
    import json
    from experiments.e3.expansion_replay import trace_arguments

    raw = '{"path" "document.txt"}'
    with pytest.raises(json.JSONDecodeError) as failure:
        json.loads(raw)
    assert trace_arguments(
        {"args": raw, "result": {"tool_error": str(failure.value)}}
    ) == {"__atsuite_rejected_json__": raw}
    with pytest.raises(json.JSONDecodeError):
        trace_arguments({"args": raw, "result": {"tool_error": "different error"}})
