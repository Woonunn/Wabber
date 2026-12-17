"""Plot measured state demand against original LLM time for stateful E3 requests."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from atsuite.tracing.storage import read_text

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "results/e3-three-workloads/capture-index.json"
STATE = ROOT / "results/state-observation-fix/full-mcp"
SUPPLEMENT = ROOT / "results/e3-state-figure-measurements"
OUTPUT = ROOT / "figure/e3/state-vs-llm"
# Exact workload colors from Figure 3 of the supplied EuroSys submission.
COLORS = {
    "ClaudeCodeReview": "#9a158f",
    "ScientificComputation": "#8db8f2",
    "TravelPlanner": "#f3b6c1",
}


def state_totals(accesses: list[dict]) -> tuple[int, int]:
    """Sum every read and write, including repeated accesses to the same object."""
    totals = {"read": 0, "write": 0}
    for access in accesses:
        if access.get("operation") not in totals or type(access.get("bytes")) is not int or access["bytes"] < 0:
            raise ValueError(f"Invalid state access: {access}")
        totals[access["operation"]] += access["bytes"]
    return totals["read"], totals["write"]


def load_rows() -> list[dict]:
    """Pair original model timings with the corresponding measured Tool sequence."""
    index = json.loads(INDEX.read_text())
    census = {r["task"]: r for r in json.loads((STATE / "expected.json").read_text())}
    captures = {c["id"]: c for c in index["captures"]}
    assert len(captures) == len(index["requests"]) == 213
    assert Counter(c["workload"] for c in captures.values()) == dict.fromkeys(COLORS, 71)
    rows = []
    for request in index["requests"]:
        task = request["task"]
        capture = captures[task]
        observed = capture.get("state_observation")
        expected = ({"expected_stateful": observed["state_bytes"] > 0,
                     "tool_calls": observed["tool_calls"], "workload": capture["workload"]}
                    if observed is not None else census[task])
        if not expected["expected_stateful"]:
            continue
        original_path = Path(capture["trace"]) / "trace.json"
        original = json.loads(read_text(original_path))
        original_profile = json.loads(read_text(Path(capture["trace"]) / "workload_profile.json"))
        assert original["request_id"] == original_profile["request_id"], task
        execution_events_path = Path(capture["trace"]) / "events.jsonl"
        execution_events = [json.loads(line) for line in read_text(execution_events_path).splitlines()]
        original_tools = [s for s in original["spans"] if s["kind"] == "tool"]
        measured = None
        if observed is not None:
            state_path = Path(observed["state_trace"])
            state_trace = json.loads(read_text(state_path))
            assert state_trace["request_id"] == original["request_id"] == capture["live_request_id"], task
            measured_tools = [s for s in state_trace["spans"] if s["kind"] == "tool"]
            source, expected_bytes = observed["source"], observed["state_bytes"]
        elif original_profile["metrics"]["state_bytes"] is not None:
            state_path, measured_tools, source = original_path, original_tools, "original_capture"
            if original["request_id"] != capture["live_request_id"]:
                source = "environment_reference_tool_execution"
            expected_bytes = original_profile["metrics"]["state_bytes"]
        else:
            directory = next((p / task for p in (STATE, SUPPLEMENT) if (p / task / "result.json").exists()), None)
            if directory is None:
                raise FileNotFoundError(f"Missing complete state measurement for {task}")
            measured = json.loads((directory / "result.json").read_text())
            state_path = directory / "trace.json"
            state_trace = json.loads(read_text(state_path))
            assert state_trace["request_id"] == task, task
            measured_tools = [s for s in state_trace["spans"] if s["kind"] == "tool"]
            source, expected_bytes = "local_tool_replay", measured["state_bytes"]
            assert measured["classification_correct"] is True and measured["stateful"] is True, task
            assert measured["task"] == task and measured["workload"] == capture["workload"], task
            if capture["workload"] == "ScientificComputation":
                assert not measured["business_output_differences"], task
        expected_names = [e["tool_name"] for e in execution_events if e["kind"] == "tool"]
        assert Counter(expected_names) == Counter(s["name"] for s in measured_tools), task
        if measured is not None:
            assert expected_names == [s["name"] for s in measured_tools], task
        assert len(measured_tools) == expected["tool_calls"], task
        assert expected["workload"] == request["workload"] == capture["workload"], task
        accesses = []
        for tool in measured_tools:
            metadata = tool["metadata"]
            assert metadata["logical_state"]["complete"] is True, task
            accesses.extend(metadata["state_accesses"])
        if measured is not None:
            assert accesses == measured["state_accesses"], task
        read_bytes, write_bytes = state_totals(accesses)
        assert read_bytes + write_bytes == expected_bytes > 0, task
        if observed is not None:
            assert (read_bytes, write_bytes) == (observed["read_bytes"], observed["write_bytes"]), task
        llm_path = Path(capture["original_live_trace"]) / "events.jsonl"
        events = execution_events if llm_path == execution_events_path else [
            json.loads(line) for line in read_text(llm_path).splitlines()
        ]
        llms = [event for event in events if event["kind"] == "llm"]
        assert all(event["request_id"] == capture["live_request_id"] for event in llms), task
        assert all(event["source"] == "live_official_api" for event in llms), task
        durations = [event["duration_s"] for event in llms]
        assert durations == [s["duration_s"] for s in original["spans"] if s["kind"] == "llm"], task
        assert durations and all(math.isfinite(d) and d >= 0 for d in durations), task
        llm_s = sum(durations)
        assert llm_s > 0 and math.isclose(llm_s, original_profile["metrics"]["llm_idle_s"], rel_tol=1e-12), task
        rows.append({
            "arrival_id": request["arrival_id"], "task": task, "workload": request["workload"],
            "D_llm_s": llm_s, "S_read_bytes": read_bytes, "S_write_bytes": write_bytes,
            "S_total_bytes": read_bytes + write_bytes, "S_total_MiB": (read_bytes + write_bytes) / 2**20,
            "tool_calls": len(measured_tools), "llm_calls": len(durations),
            "original_business_success": capture["business_success"],
            "replay_business_output_differences": len(measured["business_output_differences"]) if measured else 0,
            "rebound_artifact_references": len(measured.get("rebound_artifact_references", [])) if measured else 0,
            "S_source": source, "live_llm_events": str(llm_path),
            "original_trace": str(original_path), "state_trace": str(state_path),
        })
    assert len(rows) == len({r["arrival_id"] for r in rows}) == 184
    assert Counter(r["workload"] for r in rows) == {
        "ClaudeCodeReview": 71, "ScientificComputation": 71, "TravelPlanner": 42,
    }
    return rows


def plot_rows(rows: list[dict], output: Path, *, estimated: bool = False) -> None:
    """Render positive-state requests with the established workload colors."""
    output.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8,
        "axes.linewidth": 0.65, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(6.8, 4.15))
        fig.subplots_adjust(left=0.13, right=0.985, bottom=0.15, top=0.84)
        for workload, color in COLORS.items():
            selected = [r for r in rows if r["workload"] == workload]
            ax.scatter(
                [r["D_llm_s"] for r in selected], [r["S_total_MiB"] for r in selected],
                s=25, color=color, edgecolors="#444444", linewidths=0.35, alpha=0.85,
                label=f"{workload} ({len(selected)})", zorder=3,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$D$: Estimated total LLM time (s)" if estimated else r"$D$: Total LLM time (s)")
        ax.set_ylabel(r"$S$: State reads + writes (MiB)")
        ax.grid(which="major", color="#d9d9d9", linewidth=0.5, linestyle=":")
        ax.set_axisbelow(True)
        ax.tick_params(which="both", direction="out", length=3)
        ax.tick_params(which="minor", length=1.5)
        ax.margins(x=0.07, y=0.09)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=2, frameon=False,
                  columnspacing=1.8, handletextpad=0.5, borderaxespad=0)
        assert sum(len(collection.get_offsets()) for collection in ax.collections) == len(rows)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(output / f"state_vs_llm.{suffix}", dpi=360)
        plt.close(fig)


def main() -> None:
    """Export the 184-point figure, its exact data, and measurement provenance."""
    assert state_totals([
        {"operation": "read", "bytes": 7}, {"operation": "write", "bytes": 11},
        {"operation": "read", "bytes": 7},
    ]) == (14, 11)
    assert state_totals([]) == (0, 0)
    rows = load_rows()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_rows(rows, OUTPUT)
    summary = {
        "requests": 213, "plotted": len(rows), "excluded_stateless": 213 - len(rows),
        "workloads": dict(Counter(r["workload"] for r in rows)), "colors": COLORS,
        "S": "Sum of all logical Tool state read bytes and write bytes, counting repeated accesses; MiB = bytes / 2**20.",
        "D": "Sum of original live_official_api LLM event durations, including recorded retries; seconds. Each event request ID matches the indexed live request ID, and durations agree with the trace spans.",
        "state_sources": dict(Counter(r["S_source"] for r in rows)), "llm_source": str(INDEX),
        "index_sha256": hashlib.sha256(INDEX.read_bytes()).hexdigest(),
        "style_reference": "/root/ATSuite EuroSys Submission.pdf, Figure 3, page 3",
        "style_reference_sha256": hashlib.sha256(Path('/root/ATSuite EuroSys Submission.pdf').read_bytes()).hexdigest(),
        "axes": "Both axes logarithmic; all 184 positive-S requests are plotted without jitter or aggregation.",
        "limits": [
            "S for new requests uses live Tool observations, with two separately verified preexecution rejections; retained requests use recorded observations or existing local replay measurements. D always uses original live Capture events.",
            "S describes logical serialized state demand, not physical MCP object-storage traffic or peak resident state.",
            "Replayed state/artifact signatures may differ from the original Capture; replay-sourced S records actual replay bytes, not recovered original-run bytes.",
            "LLM duration includes API response generation and network wait; isolated internal reasoning time is unavailable.",
            "Original business failures are retained; output differences and rebound artifact references are disclosed per row.",
        ],
        "replay_business_output_differences": sum(r["replay_business_output_differences"] for r in rows),
        "original_business_failures": sum(not r["original_business_success"] for r in rows),
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
