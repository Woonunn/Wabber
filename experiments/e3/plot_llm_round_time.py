"""Plot each stateful request's mean LLM time per sequential/parallel round."""

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from atsuite.tracing.storage import read_text
from experiments.e3.plot_state_vs_llm import COLORS, INDEX, OUTPUT as STATE_FIGURE, ROOT

OUTPUT = ROOT / "figure/e3/llm-round-time"


def thinking_round_durations(calls: list[dict]) -> list[float]:
    """Count overlapping calls as one round, taking its longest call duration."""
    if not calls:
        raise ValueError("A request must contain at least one measured LLM call")
    intervals = []
    for call in calls:
        start = datetime.fromisoformat(call["started_utc"])
        end = datetime.fromisoformat(call["ended_utc"])
        duration = call["duration_s"]
        if (start.tzinfo is None or end.tzinfo is None or end < start
                or isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or duration < 0):
            raise ValueError("Invalid LLM call timing")
        intervals.append((start, end, duration))
    rounds, group_end = [], None
    # shortcut: interval overlap identifies batches; use explicit batch IDs for asynchronous pipelines.
    for start, end, duration in sorted(intervals):
        if group_end is not None and start < group_end:
            rounds[-1] = max(rounds[-1], duration)
        else:
            rounds.append(duration)
        group_end = max(group_end, end) if group_end is not None else end
    return rounds


def load_rows() -> list[dict]:
    """Read original live model calls, retaining the preceding figure's selection."""
    index = json.loads(INDEX.read_text())
    captures = {c["id"]: c for c in index["captures"]}
    with (STATE_FIGURE / "requests.csv").open() as stream:
        previous = {r["arrival_id"]: r for r in csv.DictReader(stream)}
    assert len(previous) == 184 and len(captures) == len(index["requests"]) == 213
    rows = []
    for request in index["requests"]:
        capture = captures[request["task"]]
        assert capture["workload"] == request["workload"]
        path = Path(capture["original_live_trace"]) / "events.jsonl"
        calls = [event for line in read_text(path).splitlines()
                 if (event := json.loads(line))["kind"] == "llm"]
        assert all(c["request_id"] == capture["live_request_id"]
                   and c["source"] == "live_official_api" for c in calls), request["task"]
        durations = thinking_round_durations(calls)
        assert sum(durations) > 0, request["task"]
        raw_total = sum(c["duration_s"] for c in calls)
        is_stateful = request["arrival_id"] in previous
        if is_stateful:
            old = previous[request["arrival_id"]]
            assert old["task"] == request["task"]
            assert int(old["llm_calls"]) == len(calls)
            assert math.isclose(float(old["D_llm_s"]), raw_total, rel_tol=1e-12)
        rows.append({
            "arrival_id": request["arrival_id"], "task": request["task"],
            "workload": request["workload"], "stateful_plotted": is_stateful,
            "llm_calls": len(calls), "thinking_rounds": len(durations),
            "raw_llm_total_s": raw_total, "round_total_s": sum(durations),
            "mean_round_s": sum(durations) / len(durations),
            "api_attempts": sum(c.get("attempts", 1) for c in calls),
            "live_request_id": capture["live_request_id"],
            "live_llm_events": str(path if path.exists() else Path(str(path) + ".gz")),
        })
    assert len(rows) == len({r["arrival_id"] for r in rows}) == 213
    assert Counter(r["workload"] for r in rows if r["stateful_plotted"]) == {
        "ClaudeCodeReview": 71, "ScientificComputation": 71, "TravelPlanner": 42,
    }
    return rows


def plot_rows(plotted: list[dict], output: Path, *, estimated: bool = False) -> None:
    """Render stateful per-request means with the established workload colors."""
    output.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8,
        "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(6.8, 4.15))
        fig.subplots_adjust(left=0.13, right=0.985, bottom=0.15, top=0.84)
        for column, (workload, color) in enumerate(COLORS.items()):
            selected = [r for r in plotted if r["workload"] == workload]
            offsets = [0.4 * (i / max(len(selected) - 1, 1) - 0.5) for i in range(len(selected))]
            ax.scatter([column + offset for offset in offsets], [r["mean_round_s"] for r in selected],
                       s=25, color=color, edgecolors="#444444", linewidths=0.35, alpha=0.85,
                       label=f"{workload} ({len(selected)})", zorder=3)
        ax.set_xticks(range(3), ["CR", "SC", "TP"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel("Workload")
        ax.set_ylabel("Estimated mean LLM time per round (s)" if estimated else "Mean LLM time per round (s)")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.grid(axis="y", which="major", color="#d9d9d9", linewidth=0.5, linestyle=":")
        ax.set_axisbelow(True)
        ax.margins(y=0.09)
        lower, upper = ax.get_ylim()
        ax.set_yticks([value for value in [1, 2, 5, 10, 20, 50, 100] if lower <= value <= upper])
        ax.set_ylim(lower, upper)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=2, frameon=False,
                  columnspacing=1.8, handletextpad=0.5, borderaxespad=0)
        assert sum(len(c.get_offsets()) for c in ax.collections) == len(plotted)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(output / f"llm_round_time.{suffix}", dpi=360)
        plt.close(fig)


def main() -> None:
    """Export a workload-grouped scatter plot and all per-request statistics."""
    def example(start: float, end: float) -> dict:
        return {"started_utc": datetime.fromtimestamp(start, UTC).isoformat(),
                "ended_utc": datetime.fromtimestamp(end, UTC).isoformat(),
                "duration_s": end - start}

    serial = thinking_round_durations([example(i * 14, i * 14 + 12.5) for i in range(8)])
    assert len(serial) == 8 and sum(serial) / len(serial) == 12.5
    assert thinking_round_durations([example(0, 8), example(0, 10), example(11, 15)]) == [10, 4]
    assert thinking_round_durations([example(0, 8), example(8, 10)]) == [8, 2]
    rows = load_rows()
    plotted = [r for r in rows if r["stateful_plotted"]]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_rows(plotted, OUTPUT)
    provenance = {
        "requests": len(rows), "plotted_stateful_requests": len(plotted), "excluded_stateless": len(rows) - len(plotted),
        "workloads_plotted": dict(Counter(r["workload"] for r in plotted)), "colors": COLORS,
        "metric": "sum(maximum call duration in each parallel round) / number of rounds; seconds",
        "round_detection": "Overlapping original UTC call intervals form a parallel round; touching intervals are sequential.",
        "requests_with_parallel_llm_calls": sum(r["llm_calls"] > r["thinking_rounds"] for r in rows),
        "total_llm_calls": sum(r["llm_calls"] for r in rows),
        "total_thinking_rounds": sum(r["thinking_rounds"] for r in rows),
        "total_api_attempts": sum(r["api_attempts"] for r in rows),
        "retries": "API retries remain within their logical decision round; its duration already includes retries and backoff.",
        "axes": "Categorical workload x axis with deterministic horizontal spreading for visibility; logarithmic seconds per round y axis.",
        "source_index": str(INDEX), "index_sha256": hashlib.sha256(INDEX.read_bytes()).hexdigest(),
        "limits": ["LLM time includes response generation and network wait, not isolated internal reasoning time.",
                   "Overlapping asynchronous pipelines would require explicit batch IDs rather than interval grouping."],
        "cloud_calls": 0, "model_calls": 0,
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
