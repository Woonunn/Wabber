"""Audit the paired selection pilot and draw 27 conditions as nine S–D panels."""

import csv
import hashlib
import itertools
import json
import math
import runpy
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from atsuite.tracing.storage import read_text, trace_path
from experiments.e3.factorial_selection import HARNESSES, MODELS, OUTPUT, load_plan
from experiments.e3.plot_state_vs_llm import state_totals
from experiments.e3.codex_api_timing import union_seconds

FIGURE = Path(__file__).resolve().parents[2] / "figure/e3/factorial-selection"
WORKLOADS = ["Filesystem", "Retail", "ScientificComputation"]
COLORS = dict(zip(HARNESSES, ["#4267ac", "#dd8a24", "#9a3e83"]))


def summary(rows: list[dict]) -> dict:
    """Describe log widths without treating tiny samples as a population distribution."""
    valid = [r for r in rows if r["D_complete"] and r["D_api_s"] > 0 and r["S_total_MiB"] > 0]
    result = {"n": len(rows), "plottable": len(valid),
              "business_pass": sum(r["validation"]["ok"] for r in rows),
              "errors": sum(r["error"] is not None for r in rows)}
    for key in ("D_api_s", "S_total_MiB"):
        values = [r[key] for r in valid]
        if values:
            result[key] = {"min": min(values), "max": max(values), "median": statistics.median(values),
                           "geomean": statistics.geometric_mean(values),
                           "log10_width": math.log10(max(values) / min(values))}
    return result


def near(a: dict, b: dict, factor: float = 2) -> bool:
    """Test symmetric proximity in both log coordinates, independent of plotting aspect ratio."""
    if any(r[k] is None or r[k] <= 0 for r in (a, b) for k in ("D_api_s", "S_total_MiB")):
        return False
    return all(max(a[k], b[k]) / min(a[k], b[k]) <= factor for k in ("D_api_s", "S_total_MiB"))


def main() -> None:
    """Verify every point against raw observations and retain all attempted conditions."""
    plan = load_plan()
    models = [config['name'] for config in plan['models']]
    plan_sha = hashlib.sha256((OUTPUT / "plan.json").read_bytes()).hexdigest()
    policy_path = OUTPUT / "recovery-policy.json"
    recovery_cases, retry_eligible = {}, None
    if policy_path.exists():
        policy = json.loads(policy_path.read_text())
        assert policy["plan_sha256"] == plan_sha
        script = OUTPUT / "guarded_retries.py"
        assert hashlib.sha256(script.read_bytes()).hexdigest() == policy["script_sha256"]
        retry_eligible = runpy.run_path(str(script))["eligible"]
        recovery_cases = {c["cell"]["id"]: c for c in policy["cases"]}
    rows = []
    for cell in plan["cells"]:
        folder = OUTPUT / "capture" / cell["id"]
        if not (folder / "result.json").exists():
            continue
        row = json.loads((folder / "result.json").read_text())
        assert row["plan_sha256"] == plan_sha, cell["id"]
        assert all(row[k] == value for k, value in cell.items()), cell["id"]
        tool_log = folder / "trace/events.jsonl"
        if trace_path(tool_log).exists():
            events = [json.loads(line) for line in read_text(tool_log).splitlines()]
        else:
            assert row["tool_calls"] == 0, cell["id"]
            events = []
        if cell["harness"] in {"langgraph", "openai_agents"} and (folder / "http-responses.jsonl").exists():
            responses = [e["response"] for e in map(json.loads, (folder / "http-responses.jsonl").read_text().splitlines())
                         if e["status"] == 200]
        elif cell["harness"] == "omp" and (folder / "omp/events.jsonl").exists():
            responses = []
            for line in (folder / "omp/events.jsonl").read_text().splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    assert row["error"], cell["id"]
                    break
                if event.get("type") == "message_end" and event.get("message", {}).get("role") == "assistant":
                    responses.append(event["message"])
        else:
            responses = []
        actual_models = sorted({r["model"] for r in responses if r.get("model")})
        if actual_models:
            assert actual_models == [row["model"]], (cell["id"], actual_models)
        row["actual_models"] = actual_models
        row["reported_providers"] = sorted({r["provider"] for r in responses if r.get("provider")})
        observed = [e for e in events if e["kind"] == "tool"]
        assert len(observed) == row["tool_calls"], cell["id"]
        assert all(e["logical_state"]["complete"] for e in observed), cell["id"]
        reads, writes = state_totals([a for e in observed for a in e["logical_state"]["accesses"]])
        assert reads == row["S_read_bytes"] and writes == row["S_write_bytes"], cell["id"]
        assert row["S_total_bytes"] == reads + writes and row["S_total_MiB"] == (reads + writes) / 2**20
        timing_folder = folder / "omp" if cell["harness"] == "omp" else folder
        calls_path = timing_folder / "llm-api-calls.jsonl"
        calls = []
        if calls_path.exists():
            calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
            assert all(c["model"] == row["model"] for c in calls), cell["id"]
            assert len(calls) == row["api_calls"], cell["id"]
            if row["D_complete"]:
                assert calls and all(c["ended_ns"] >= c["started_ns"] for c in calls), cell["id"]
                assert math.isclose(sum(c["duration_s"] for c in calls), row["D_api_s"], abs_tol=1e-8), cell["id"]
        else:
            assert row["api_calls"] == 0 and not row["D_complete"], cell["id"]
        row["attempts"], row["recovery_history"] = 1, []
        for archived in sorted((OUTPUT / "attempt-history" / cell["id"]).glob("*")):
            assert cell["id"] in recovery_cases and retry_eligible is not None
            assert recovery_cases[cell["id"]]["cell"] == cell
            receipt = archived / "result.json"
            assert hashlib.sha256(receipt.read_bytes()).hexdigest() == recovery_cases[cell["id"]]["receipt_sha256"]
            before = json.loads(receipt.read_text())
            assert before["plan_sha256"] == plan_sha
            old_api = archived / ("omp/llm-api-calls.jsonl" if cell["harness"] == "omp" else "llm-api-calls.jsonl")
            prior_calls = [json.loads(line) for line in old_api.read_text().splitlines()] if old_api.exists() else []
            assert retry_eligible(before, prior_calls), cell["id"]
            old_tools = archived / "trace/events.jsonl"
            if trace_path(old_tools).exists():
                assert not any(e["kind"] == "tool" for e in map(json.loads, read_text(old_tools).splitlines()))
            assert all(c["model"] == row["model"] for c in prior_calls)
            if prior_calls:
                assert before["D_complete"] and math.isclose(sum(c["duration_s"] for c in prior_calls), before["D_api_s"], abs_tol=1e-8)
            prior_d = before["D_api_s"] or 0
            if row["D_complete"]:
                row["D_api_s"] += prior_d
            calls.extend(prior_calls)
            row["api_calls"] += before["api_calls"]
            row["api_complete"] = row["api_complete"] and all(c["stream_complete"] for c in prior_calls)
            row["D_wall_s"] = union_seconds([(c["started_ns"], c["ended_ns"]) for c in calls]) if row["D_complete"] else None
            row["attempts"] += 1
            row["recovery_history"].append({"receipt": str(receipt), "error": before["error"],
                                             "D_api_s": prior_d, "api_calls": before["api_calls"]})
        rows.append(row)
    FIGURE.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No captured observations")
    with (FIGURE / "points.csv").open("w") as stream:
        fields = ["id", "harness", "model", "task", "workload", "D_api_s", "D_wall_s", "D_complete",
                  "S_total_MiB", "S_read_bytes", "S_write_bytes", "tool_calls", "api_calls", "attempts", "passed", "error"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {k: row[k] for k in fields if k in row}
            record["passed"], record["error"] = row["validation"]["ok"], json.dumps(row["error"])
            writer.writerow(record)
    groups = {w: summary([r for r in rows if r["workload"] == w]) for w in WORKLOADS}
    conditional = []
    for h, m in itertools.product(HARNESSES, models):
        subset = [r for r in rows if r["harness"] == h and r["model"] == m]
        for a, b in itertools.combinations(WORKLOADS, 2):
            left, right = [[r for r in subset if r["workload"] == w] for w in (a, b)]
            conditional.append({"harness": h, "model": m, "workloads": [a, b], "n": [len(left), len(right)],
                                "pairs_within_factor2_both_axes": sum(near(x, y) for x in left for y in right),
                                "validated_n": [sum(r["validation"]["ok"] and r["error"] is None for r in group)
                                                for group in (left, right)],
                                "validated_pairs_within_factor2_both_axes": sum(near(x, y) for x in left for y in right
                                    if x["validation"]["ok"] and y["validation"]["ok"]
                                    and x["error"] is None and y["error"] is None)})
    report = {"planned": len(plan["cells"]), "observed": len(rows), "conditions_observed": len({
        (r["harness"], r["model"], r["workload"]) for r in rows}), "business_pass": sum(r["validation"]["ok"] for r in rows),
        "conditions_with_timed_agent": len({(r["harness"], r["model"], r["workload"])
                                           for r in rows if r["D_complete"] and r["api_calls"] > 0}),
        "conditions_with_business_pass": len({(r["harness"], r["model"], r["workload"])
                                             for r in rows if r["validation"]["ok"]}),
        "recorded_attempts": sum(r["attempts"] for r in rows),
        "guarded_recoveries": [{"id": r["id"], "original_attempts": r["recovery_history"]} for r in rows if r["attempts"] > 1],
        "failures_before_agent_api": [r["id"] for r in rows if r["error"] and r["api_calls"] == 0],
        "D_complete": sum(r["D_complete"] for r in rows), "api_complete": sum(r["api_complete"] for r in rows),
        "attempts_by_status": dict(Counter(("error" if r["error"] else "passed" if r["validation"]["ok"] else "business_failure") for r in rows)),
        "workloads": groups, "models": {m: summary([r for r in rows if r["model"] == m]) for m in models},
        "task_profiles": {t["id"]: summary([r for r in rows if r["task"] == t["id"]]) for t in plan["tasks"]},
        "validated_workloads": {w: summary([r for r in rows if r["workload"] == w and r["validation"]["ok"]
                                             and r["error"] is None]) for w in WORKLOADS},
        "scientific_modes": "Report the original light input and large inverse problem separately; a pooled "
                            "geometric center lies between their two state bands and is not a cluster center.",
        "harnesses": {h: summary([r for r in rows if r["harness"] == h]) for h in HARNESSES},
        "conditional_workload_proximity": conditional,
        "D": plan["D"], "S": plan["S"], "limitation": plan["sample"],
        "capture_provenance": [{"id": r["id"], "actual_models": r["actual_models"],
                                "reported_providers": r["reported_providers"]} for r in rows],
        "excluded_debug_campaigns": [str(p) for p in sorted(OUTPUT.glob("preflight-*/EXCLUSION.json"))],
        "unplottable": [r["id"] for r in rows if not (r["D_complete"] and r["D_api_s"] > 0 and r["S_total_MiB"] > 0)]}
    (FIGURE / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    valid = [r for r in rows if r["id"] not in report["unplottable"]]
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(len(models), 3, figsize=(11, 2.6 * len(models)), sharex=True, sharey=True, squeeze=False)
        for i, model in enumerate(models):
            for j, workload in enumerate(WORKLOADS):
                ax = axes[i, j]
                for harness in HARNESSES:
                    selected = [r for r in valid if r["model"] == model and r["workload"] == workload and r["harness"] == harness]
                    for good in (True, False):
                        points = [r for r in selected if (r["validation"]["ok"] and r["error"] is None) == good]
                        ax.scatter([r["D_api_s"] for r in points], [r["S_total_MiB"] for r in points],
                                   c=COLORS[harness], marker="o" if good else "x", s=42, alpha=.8,
                                   label=harness if i == j == 0 and good else None)
                ax.set(xscale="log", yscale="log")
                ax.grid(True, which="major", linestyle=":", alpha=.4)
                attempted = [r for r in rows if r["model"] == model and r["workload"] == workload]
                plotted = [r for r in valid if r["model"] == model and r["workload"] == workload]
                ax.text(.98, .03, f"plotted {len(plotted)}/{len(attempted)}; pass {sum(r['validation']['ok'] for r in attempted)}",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#555555")
                if i == 0:
                    ax.set_title(workload)
                if j == 0:
                    config = next(c for c in plan['models'] if c['name'] == model)
                    sizes = plan['model_sizes'][model]
                    provider = ','.join(config['extra_body']['provider']['only'])
                    ax.set_ylabel(f"{model.split('/')[-1]}\n{sizes['total_B']}B / {sizes['active_B']}B active\n{provider}", labelpad=12)
        if valid:
            axes[0, 0].set_xlim(min(r["D_api_s"] for r in valid) / 1.4, max(r["D_api_s"] for r in valid) * 1.4)
            axes[0, 0].set_ylim(min(r["S_total_MiB"] for r in valid) / 1.8, max(r["S_total_MiB"] for r in valid) * 1.8)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker="o", linestyle="", color=COLORS[h], label=h) for h in HARNESSES]
        handles.append(Line2D([], [], marker="x", linestyle="", color="black", label="failure (retained)"))
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
        fig.supxlabel("D: cumulative LLM API call duration (s)", fontsize=11)
        fig.supylabel("S: cumulative logical state reads + writes (MiB)", fontsize=11)
        fig.tight_layout(rect=(.025, .025, 1, .955))
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(FIGURE / ("factorial_sd." + suffix), dpi=240)
        plt.close(fig)
    print(json.dumps({k: report[k] for k in ("observed", "business_pass", "D_complete", "api_complete", "workloads")}))


if __name__ == "__main__":
    main()
