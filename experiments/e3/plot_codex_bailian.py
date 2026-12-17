"""Audit native easy-142 captures and export measured LLM/state/tool figures."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from atsuite.tracing.storage import read_text
from experiments.e3.capture_model import write
from experiments.e3.codex_bailian_capture import OUTPUT, ROOT, load_plan
from experiments.e3.manifest import digest
from experiments.e3.plot_state_vs_llm import state_totals

FIGURE = ROOT / "figure/e3/codex-qwen35-27b-easy-142"
COLORS = {"Filesystem": "#8db8f2", "Retail": "#df8baa"}


def events(path: Path) -> list[dict]:
    """Read the original plain or compressed records without duplicating archives."""
    if not path.exists() and not Path(str(path) + ".gz").exists():
        return []
    return [json.loads(line) for line in read_text(path).splitlines()]


def tool_measurements(records: list[dict], task: dict) -> tuple[list, list, bool]:
    """Match SDK execution boundaries to state observations; missing bytes stay unknown."""
    backend = {e["key"]: e for e in records if e["kind"] == "tool"}
    clocks = [e for e in records if e["kind"] == "tool_timing"]
    assert len(backend) == sum(e["kind"] == "tool" for e in records)
    assert len({e["key"] for e in clocks}) == len(clocks)
    coverage = set(backend) == {e["key"] for e in clocks if e["category"] == "backend_tool"}
    rows, accesses = [], []
    for clock in clocks:
        assert math.isfinite(clock["duration_s"]) and clock["duration_s"] >= 0
        record = backend.get(clock["key"])
        logical = record.get("logical_state", {}) if record else {}
        known = bool(logical.get("complete"))
        if clock["category"] == "backend_tool":
            coverage = coverage and known
        current = logical.get("accesses", [])
        reads, writes = state_totals(current)
        accesses.extend({"task": task["id"], "tool_call_key": clock["key"], **a} for a in current)
        rows.append({"task": task["id"], "workload": task["workload"], "key": clock["key"],
            "tool": clock["tool_name"], "category": clock["category"], "started_ns": clock["started_ns"],
            "ended_ns": clock["ended_ns"], "duration_s": clock["duration_s"],
            "sdk_observed_duration_s": record.get("duration_s") if record else None,
            "state_observation_s": logical.get("observation_s"), "state_complete": known if record else None,
            "S_read_bytes": reads if known else None, "S_write_bytes": writes if known else None,
            "error": (record.get("error") if record else None) or clock["error_type"]})
    return rows, accesses, coverage


def rpc_measurements(folder: Path, task: dict) -> list[dict]:
    """Retain all native MCP roundtrips, including calls rejected before SDK execution."""
    rows = []
    for path in sorted(folder.glob("codex/rounds/*/timed-events.jsonl")):
        starts = {}
        for timed in events(path):
            event = timed["event"]
            item = event.get("item", {})
            if item.get("type") != "mcp_tool_call":
                continue
            assert item["server"] == "benchmark"
            if event["type"] == "item.started":
                starts[item["id"]] = timed["received_ns"]
            elif event["type"] == "item.completed":
                start = starts.pop(item["id"], None)
                end = timed["received_ns"]
                rows.append({"task": task["id"], "workload": task["workload"], "native_turn": path.parent.name,
                    "item_id": item["id"], "tool": item["tool"], "started_ns": start, "ended_ns": end,
                    "roundtrip_s": (end - start) / 1e9 if start is not None else None,
                    "complete": start is not None and end >= start, "status": item["status"]})
        for identity, start in starts.items():
            rows.append({"task": task["id"], "workload": task["workload"], "native_turn": path.parent.name,
                "item_id": identity, "tool": None, "started_ns": start, "ended_ns": None,
                "roundtrip_s": None, "complete": False, "status": "incomplete"})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Keep heterogeneous error metadata out of the flat measurement tables."""
    with path.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def collect(output: Path) -> tuple[list[dict], dict]:
    """Cross-check task, HTTP, tool and state ledgers before computing any means."""
    plan = load_plan(output)
    rows, attempts, rounds, tools, rpcs, accesses, customers, customer_llms = [], [], [], [], [], [], [], []
    evidence = {}
    for task in plan["tasks"]:
        folder = output / "formal" / task["id"]
        receipt = folder / "probe-result.json"
        if not receipt.exists():
            continue
        row = json.loads(receipt.read_text())
        assert row["id"] == task["id"] and row["workload"] == task["workload"] and row["model"] == plan["model"]
        assert row["plan_sha256"] == digest(output / "plan.json")
        calls = events(folder / "api/llm-api-calls.jsonl")
        boundaries = events(folder / "api/llm-api-events.jsonl")
        assert len(calls) == row["api_calls"]
        starts = {e["api_call_id"]: e for e in boundaries if e["event"] == "start"}
        ends = {e["api_call_id"]: e for e in boundaries if e["event"] == "end"}
        assert {c["api_call_id"] for c in calls} == starts.keys() == ends.keys()
        assert len(boundaries) == len(calls) * 2
        grouped = defaultdict(list)
        for call in calls:
            identity = call["api_call_id"]
            assert call["started_ns"] == starts[identity]["started_ns"] and call["ended_ns"] == ends[identity]["ended_ns"]
            assert call["ended_ns"] >= call["started_ns"] > 0 and math.isfinite(call["duration_s"])
            assert math.isclose(call["duration_s"], (call["ended_ns"] - call["started_ns"]) / 1e9, rel_tol=1e-12)
            metadata = call.get("response_metadata", {})
            assert metadata.get("model", plan["model"]) == plan["model"]
            usage = metadata.get("usage", {})
            attempts.append({"task": task["id"], "workload": task["workload"], "api_call_id": identity,
                "round": call["round"], "attempt": call["attempt"], "started_ns": call["started_ns"],
                "ended_ns": call["ended_ns"], "duration_s": call["duration_s"], "http_status": call["http_status"],
                "stream_complete": call["stream_complete"], "response_id": metadata.get("id"),
                "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                "reasoning_tokens": usage.get("output_tokens_details", {}).get("reasoning_tokens")})
            grouped[call["round"]].append(call)
        total = sum(call["duration_s"] for call in calls)
        if calls:
            assert math.isclose(total, row["D_api_s"], abs_tol=1e-8)
        for number, current in sorted(grouped.items()):
            rounds.append({"task": task["id"], "workload": task["workload"], "round": number,
                "api_attempts": len(current), "duration_s": sum(c["duration_s"] for c in current),
                "started_ns": min(c["started_ns"] for c in current), "ended_ns": max(c["ended_ns"] for c in current),
                "responses_complete": all(c["stream_complete"] for c in current)})
        recorded = events(folder / "trace/events.jsonl")
        current_tools, current_accesses, state_complete = tool_measurements(recorded, task)
        native = rpc_measurements(folder, task)
        native_names = Counter(r["tool"] for r in native)
        observed_names = Counter(r["tool"] for r in current_tools)
        state_complete = state_complete and native_names == observed_names and all(r["complete"] for r in native)
        observed_read, observed_write = state_totals(current_accesses)
        assert observed_read == row["S_read_bytes"] and observed_write == row["S_write_bytes"]
        assert sum(e["kind"] == "tool" for e in recorded) == row["tool_calls"]
        backend = [r for r in current_tools if r["category"] == "backend_tool"]
        current_customer = [{"task": task["id"], "workload": task["workload"],
            **{k: event[k] for k in ("started_ns", "ended_ns", "duration_s", "model_invoked", "error_type")}}
            for event in recorded if event["kind"] == "customer_timing"]
        for event in events(folder / "user-trace/events.jsonl"):
            if event["kind"] in ("llm", "llm_error"):
                customer_llms.append({"task": task["id"], "kind": event["kind"], "iteration": event.get("iteration"),
                    "model": event.get("actual_model", event.get("requested_model")), "response_id": event.get("response_id"),
                    "duration_s": event.get("duration_s"), "attempts": event.get("attempts", event.get("attempt")),
                    "started_utc": event.get("started_utc"), "ended_utc": event.get("ended_utc"),
                    "error_type": event.get("error_type")})
        rows.append({"task": task["id"], "workload": task["workload"], "passed": row["success"],
            "capture_complete": bool(row["D_complete"] and state_complete and calls and row["error"] is None),
            "state_complete": state_complete, "llm_calls": len(calls), "llm_rounds": len(grouped),
            "D_llm_s": total if calls else None, "mean_round_s": total / len(grouped) if grouped else None,
            "S_read_bytes": observed_read if state_complete else None, "S_write_bytes": observed_write if state_complete else None,
            "S_total_MiB": (observed_read + observed_write) / 2**20 if state_complete else None,
            "observed_state_bytes_lower_bound": observed_read + observed_write,
            "max_single_state_access_bytes": max((a["bytes"] for a in current_accesses), default=0),
            "backend_tool_calls": len(backend), "backend_tool_total_s": sum(r["duration_s"] for r in backend),
            "customer_total_s": sum(r["duration_s"] for r in current_customer), "native_mcp_calls": len(native),
            "error": json.dumps(row["error"]), "receipt": str(receipt)})
        tools.extend(current_tools)
        rpcs.extend(native)
        accesses.extend(current_accesses)
        customers.extend(current_customer)
        for path in [receipt, folder / "api/llm-api-calls.jsonl", folder / "api/llm-api-events.jsonl",
                     folder / "trace/events.jsonl", *folder.glob("codex/rounds/*/timed-events.jsonl")]:
            actual = path if path.exists() else Path(str(path) + ".gz")
            if actual.exists():
                evidence[str(actual)] = digest(actual)
    assert len({r["api_call_id"] for r in attempts}) == len(attempts)
    for name, values in (("requests", rows), ("llm-api-calls", attempts), ("llm-rounds", rounds),
                         ("tool-execution-times", tools), ("tool-rpc-times", rpcs),
                         ("customer-times", customers), ("customer-llm-events", customer_llms)):
        write_csv(output / (name + ".csv"), values)
    with (output / "state-accesses.jsonl").open("w") as stream:
        for access in accesses:
            stream.write(json.dumps(access) + "\n")
    summary = {"planned": 142, "completed": len(rows), "passed": sum(r["passed"] for r in rows),
        "capture_complete": sum(r["capture_complete"] for r in rows), "api_attempts": len(attempts),
        "llm_rounds": len(rounds), "backend_tool_calls": sum(r["backend_tool_calls"] for r in rows),
        "backend_tool_total_s": sum(r["backend_tool_total_s"] for r in rows), "native_mcp_calls": len(rpcs),
        "state_bytes": sum(r["observed_state_bytes_lower_bound"] for r in rows),
        "by_workload": {w: {"completed": sum(r["workload"] == w for r in rows),
            "passed": sum(r["workload"] == w and r["passed"] for r in rows),
            "capture_complete": sum(r["workload"] == w and r["capture_complete"] for r in rows)} for w in COLORS},
        "measurement": plan["measurement"], "source_plan_sha256": digest(output / "plan.json"),
        "evidence_sha256": evidence, "analysis_source_sha256": digest(Path(__file__)),
        "customer_llm_event_boundary": "Client-observed durations; successful events may include prior retry/backoff. Kept separate from candidate request timings."}
    write(output / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("evidence_sha256", "measurement")}), flush=True)
    return rows, summary


def plot(rows: list[dict], summary: dict, output: Path) -> None:
    """Draw one point per complete task; retain business failures and disclose exclusions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    if len(rows) != 142:
        raise ValueError("Finish all 142 task attempts before drawing final figures")
    output.mkdir(parents=True, exist_ok=True)
    complete = [r for r in rows if r["capture_complete"]]
    stateful = [r for r in complete if r["S_total_MiB"] > 0 and r["D_llm_s"] > 0]
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10,
             "axes.linewidth": .65, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        for name, selected in (("llm_round_time", complete), ("state_vs_llm", stateful)):
            fig, ax = plt.subplots(figsize=(6.8, 4.15))
            fig.subplots_adjust(left=.14, right=.98, bottom=.16, top=.83)
            handles = []
            for column, (workload, color) in enumerate(COLORS.items()):
                group = [r for r in selected if r["workload"] == workload]
                for index, row in enumerate(group):
                    x = column + .4 * (index / max(len(group) - 1, 1) - .5) if name == "llm_round_time" else row["D_llm_s"]
                    y = row["mean_round_s"] if name == "llm_round_time" else row["S_total_MiB"]
                    ax.scatter(x, y, s=25, color=color, marker="o" if row["passed"] else "x", linewidths=.5,
                               alpha=.85, zorder=3)
                handles.append(Line2D([], [], marker="o", color=color, linestyle="none", label=f"{workload} ({len(group)})"))
            if any(not r["passed"] for r in selected):
                handles.append(Line2D([], [], marker="x", color="#444444", linestyle="none", label="Business check failed"))
            if name == "llm_round_time":
                ax.set_xticks(range(2), list(COLORS))
                ax.set_xlim(-.5, 1.5)
                ax.set_xlabel("Workload")
                ax.set_ylabel("Mean LLM API time per round (s)")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            else:
                ax.set_xscale("log")
                ax.set_xlabel(r"$D$: Total LLM API time (s)")
                ax.set_ylabel(r"$S$: Cumulative state reads + writes (MiB)")
            ax.set_yscale("log")
            ax.grid(which="major", color="#d9d9d9", linewidth=.5, linestyle=":")
            ax.set_axisbelow(True)
            ax.margins(y=.1)
            ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=2, frameon=False, fontsize=8)
            assert sum(len(c.get_offsets()) for c in ax.collections) == len(selected)
            for suffix in ("png", "pdf", "svg"):
                fig.savefig(output / f"{name}.{suffix}", dpi=360)
            plt.close(fig)
    write(output / "provenance.json", {"generated_utc": datetime.now(UTC).isoformat(),
        "requests": len(rows), "plotted": {"llm_round_time": len(complete), "state_vs_llm": len(stateful)},
        "excluded_incomplete_captures": len(rows) - len(complete), "excluded_zero_state": len(complete) - len(stateful),
        "business_failures_retained": sum(not r["passed"] for r in complete),
        "measurement": summary["measurement"], "colors": COLORS,
        "analysis_source_sha256": digest(Path(__file__)), "model_calls_for_plotting": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=FIGURE)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    measured, summary = collect(args.source.resolve())
    if args.plot:
        plot(measured, summary, args.output.resolve())
