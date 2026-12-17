"""Plot successful registered traces: python -m experiments.e3.plot_trace_state_vs_llm."""

import argparse
import csv
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3.manifest import digest
from experiments.e3.plot_state_vs_llm import state_totals

ROOT = Path(__file__).resolve().parents[2]
COLORS = {"Filesystem": "#8db8f2", "Retail": "#df8baa", "ScientificComputation": "#9a158f"}
LABELS = {"Filesystem": "Filesystem", "Retail": "Retail", "ScientificComputation": "Scientific computation"}


def local_path(base: Path, relative: str) -> Path:
    """Keep catalog references inside their declared collection."""
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(base.resolve()):
        raise ValueError("Trace reference escapes its collection: " + relative)
    return path


def load_rows(catalog: Path, harness: str, model: str, dataset: str | None = None,
              *, include_business_failures: bool = False) -> tuple[list[dict], list[dict], dict]:
    """Use original API durations/state accesses, with the recorded final verdict."""
    document = json.loads(catalog.read_text())
    rows, excluded, evidence, seen_runs = [], [], {str(catalog.resolve()): digest(catalog)}, set()
    selected = [r for r in document["runs"] if r["harness"] == harness and r["model"] == model
                and (r.get("dataset") == dataset if dataset is not None else
                     r.get("default_selection", True) and not r.get("composed_from_existing_runs") and not r.get("archived"))]
    if not selected:
        raise ValueError("No registered traces for the selected harness/model")
    for entry in selected:
        manifest_path = local_path(catalog.parent, entry["manifest"])
        if manifest_path in seen_runs:
            raise ValueError("Duplicate run in trace catalog")
        seen_runs.add(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        assert manifest["harness"] == harness and manifest["model"] == model
        run = manifest_path.parent
        index = local_path(run, manifest["attempt_index"])
        evidence.update({str(p): digest(p) for p in [manifest_path, index]})
        seen_tasks = set()
        for line in index.read_text().splitlines():
            row = json.loads(line)
            if entry.get("selected_workloads") and row["workload"] not in entry["selected_workloads"]:
                continue
            assert row["task"] not in seen_tasks, "Duplicate task in one run"
            seen_tasks.add(row["task"])
            if row["workload"] == "Retail" and row["task"].startswith("retail-easy-"):
                raise ValueError("Legacy easy Retail is retired; use the matched retail-official tasks")
            if type(row["business_passed"]) is not bool or type(row["capture_complete"]) is not bool:
                raise ValueError("Trace success/completeness flags must be booleans")
            origin = {"task": row["task"], "workload": row["workload"], "run": entry["manifest"]}
            replacement = manifest.get("selected_replacements", {}).get(row["task"])
            selected_retry = row.get("retry_round", 0) != 0 and replacement is not None
            if selected_retry:
                assert replacement.get("user_authorized") is True and row.get("selected_replacement") is True
                assert replacement["retry_round"] == row["retry_round"]
                source = local_path(run, replacement["original_receipt"])
                repeat = local_path(run, replacement["replacement_receipt"])
                active = local_path(run, row["directory"]) / "source-result.json"
                assert source != repeat and active != source
                assert digest(source) == replacement["original_receipt_sha256"]
                assert digest(repeat) == digest(active) == replacement["replacement_receipt_sha256"]
                original, repeated = [json.loads(p.read_text()) for p in (source, repeat)]
                assert original["id"] == repeated["id"] == row["task"]
                assert original["success"] is False and repeated["success"] is True
                evidence.update({str(p): digest(p) for p in (source, repeat)})
            reason = ("retry" if row.get("retry_round", 0) != 0 and not selected_retry else
                      "business_failed" if not row["business_passed"] and not include_business_failures else
                      "capture_incomplete" if not row["capture_complete"] else
                      "atg_not_exported" if row.get("atg_exported") is False else None)
            if reason:
                excluded.append({**origin, "reason": reason})
                continue
            folder = local_path(run, row["directory"])
            files = [folder / name for name in ["trace.atg.json", "replay.json", "source-result.json", "llm-requests.jsonl"]]
            graph, spec, receipt = [json.loads(p.read_text()) for p in files[:3]]
            calls = [json.loads(value) for value in files[3].read_text().splitlines()]
            source_model = row.get("source_model", model)
            if source_model != model and not (manifest.get("composed_from_existing_runs")
                    and source_model in manifest.get("source_models", [])):
                raise ValueError("Undeclared source model in composed trace collection")
            assert spec["task"] == receipt["id"] == row["task"]
            assert spec["harness"] == receipt["harness"] == harness and spec["model"] == receipt["model"] == source_model
            assert spec["workload"] == receipt["workload"] == row["workload"]
            assert receipt["D_complete"] is True
            original_failure = not row["business_passed"]
            reviewed = receipt["success"] is False and not original_failure
            if original_failure:
                assert include_business_failures and receipt["success"] is False
                assert spec["original_business_passed"] is False and receipt["error"] is None
            elif reviewed:
                review = spec.get("grading_review", {})
                assert spec.get("effective_business_passed") is True
                assert review.get("effective_business_passed") is True and review.get("tool_outputs_match") is True
                assert review.get("model_calls") == 0 and review["source_receipt_sha256"] == digest(files[2])
                assert receipt["error"]["message"] == "No reported or successfully stored solution"
                assert review["tool_calls_replayed"] == receipt["tool_calls"]
            else:
                assert receipt["success"] is True and receipt["validation"]["ok"] is True and receipt["error"] is None
                assert spec["original_business_passed"] is True
            assert len(calls) == receipt["api_calls"] == graph["measurement"]["candidate_api_calls"]
            for call in calls:
                assert call["model"] == source_model and call["stream_complete"] is True
                if call.get("transport") == "responses_websocket":
                    assert call["http_status"] is None and call.get("native_completion_verified") is True
                    assert call["status"].get("code", 0) == 0 and call["warmup"] is False
                else:
                    assert call["http_status"] == 200
                assert math.isfinite(call["duration_s"]) and call["duration_s"] >= 0
            total = sum(c["duration_s"] for c in calls)
            assert math.isclose(total, receipt["D_api_s"], abs_tol=1e-8)
            assert math.isclose(total, graph["measurement"]["candidate_D_s"], abs_tol=1e-8)
            assert math.isclose(total, spec["measurement"]["candidate_D_s"], abs_tol=1e-8)
            assert math.isclose(total, sum(n["time"] / 1000 for n in graph["nodes"] if n["type"] == "llm"), abs_tol=1e-8)
            indexed_time = row.get("D_llm_s", row.get("candidate_D_s"))
            if indexed_time is not None:
                assert math.isclose(total, indexed_time, abs_tol=1e-8)
            tools = [n for n in graph["nodes"] if n["type"] == "tool_use"]
            assert len(tools) == receipt["tool_calls"]
            accesses = []
            for tool in tools:
                state = tool["metadata"].get("logical_state", {})
                if state.get("complete") is not True:
                    raise ValueError("Missing complete state measurements: " + row["task"])
                accesses.extend(state["accesses"])
            reads, writes = state_totals(accesses)
            assert reads == receipt["S_read_bytes"] and writes == receipt["S_write_bytes"]
            if "S_read_bytes" in row:
                assert reads == row["S_read_bytes"] and writes == row["S_write_bytes"]
            evidence.update({str(p): digest(p) for p in files})
            if total <= 0 or reads + writes <= 0:
                excluded.append({**origin, "reason": "nonpositive_log_axis_value"})
                continue
            rows.append({**origin, "harness": harness, "model": model, "business_passed": row["business_passed"],
                "source_model": source_model, "source_provider": row.get("source_provider", manifest.get("provider")),
                "capture_complete": True, "grading_basis": "original_business_failure" if original_failure else
                    "answer_parser_compatibility_review" if reviewed else
                    "user_authorized_replacement" if selected_retry else "original_validation",
                "retry_round": row.get("retry_round", 0), "selected_replacement": selected_retry,
                "D_llm_s": total, "S_read_bytes": reads, "S_write_bytes": writes,
                "S_total_MiB": (reads + writes) / 2**20, "candidate_api_calls": len(calls),
                "tool_calls": len(tools), "directory": str(folder)})
    return rows, excluded, evidence


def plot(rows: list[dict], output: Path, harness: str, model: str) -> None:
    """Plot one unchanged point per successful trace, without jitter or aggregation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator

    if not rows:
        raise ValueError("No successful positive-valued traces to plot")
    if not all(r["business_passed"] and r["capture_complete"] for r in rows):
        raise ValueError("Failed or incomplete traces cannot be plotted")
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10,
             "axes.linewidth": .7, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        fig.subplots_adjust(left=.14, right=.98, bottom=.16, top=.82)
        for workload in dict.fromkeys(r["workload"] for r in rows):
            group = [r for r in rows if r["workload"] == workload]
            ax.scatter([r["D_llm_s"] for r in group], [r["S_total_MiB"] for r in group],
                s=24, color=COLORS.get(workload, "#666666"), edgecolors="white", linewidths=.35,
                alpha=.85, label=f"{LABELS.get(workload, workload)} ({len(group)})", zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(min(r["D_llm_s"] for r in rows) * .9, max(r["D_llm_s"] for r in rows) * 1.1)
        ax.set_ylim(min(r["S_total_MiB"] for r in rows) * .65, max(r["S_total_MiB"] for r in rows) * 1.7)
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 3, 5]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[]))
        ax.set_xlabel(r"$D$: Total LLM API time (s, log scale)")
        ax.set_ylabel(r"$S$: Cumulative logical state reads + writes (MiB)")
        ax.grid(which="major", color="#d5d5d5", linewidth=.55, linestyle=":")
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=3, frameon=False, fontsize=8)
        fig.suptitle(f"{harness.title()} + {model} — successful traces", fontsize=11, y=.98)
        assert sum(len(c.get_offsets()) for c in ax.collections) == len(rows)
        for suffix in ["png", "pdf", "svg"]:
            fig.savefig(output / ("state_vs_llm." + suffix), dpi=360)
        plt.close(fig)


def run(catalog: Path, output: Path, harness: str, model: str, dataset: str | None = None) -> dict:
    """Write the plotted data and provenance alongside reproducible figure artifacts."""
    rows, excluded, evidence = load_rows(catalog, harness, model, dataset)
    plot(rows, output, harness, model)
    for name, values in [("plotted-traces.csv", rows), ("excluded-traces.csv", excluded)]:
        with (output / name).open("w", newline="") as stream:
            if values:
                writer = csv.DictWriter(stream, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
    report = {"generated_utc": datetime.now(UTC).isoformat(), "harness": harness, "model": model, "dataset": dataset,
        "indexed": len(rows) + len(excluded), "plotted": len(rows), "workloads": dict(Counter(r["workload"] for r in rows)),
        "excluded": dict(Counter(r["reason"] for r in excluded)),
        "grading_reviews_included": sum(r["grading_basis"] == "answer_parser_compatibility_review" for r in rows),
        "grading_policy": "Use verified final business verdicts. Exclude unselected retries; accept explicit user-authorized replacements with hashed original/replacement receipts. D and S come from the selected capture, never review execution.",
        "D": "Sum of candidate API response durations through EOF, excluding tools/customer waits. Not pure GPU thinking time.",
        "S": "Cumulative SDK logical state reads plus writes, including repeated accesses; MiB = bytes / 2^20. Not peak RAM or physical MCP/cloud storage traffic.",
        "axes": "Both logarithmic; no jitter or aggregation; failed traces are omitted.", "colors": COLORS,
        "source_sha256": evidence, "script_sha256": digest(Path(__file__)), "model_calls_for_plotting": 0}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    svg = (output / "state_vs_llm.svg").read_text()
    svg = svg[svg.index("<svg"):]
    note = f"仅展示 {len(rows)} 条成功 trace；排除 {sum(r['reason'] == 'business_failed' for r in excluded)} 条失败。科学计算包含 {report['grading_reviews_included']} 条已通过兼容复核的记录。"
    html = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>'
        'body{margin:0;color:var(--foreground);font-family:var(--font-sans)}'
        'svg{display:block;width:100%;height:auto}'
        'p{font-size:13px;line-height:1.6;color:var(--muted-foreground)}'
        '</style></head><body>' + svg + '<p>' + note + '</p>'
        '<p>S 为累计逻辑读写量；D 为原始 LLM API 总耗时。双轴均为对数刻度。</p></body></html>'
    )
    (output / "state_vs_llm.html").write_text(html)
    print(json.dumps({k: v for k, v in report.items() if k != "source_sha256"}, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "traces/catalog.json")
    parser.add_argument("--harness", default="codex")
    parser.add_argument("--model")
    parser.add_argument("--dataset")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = json.loads(args.catalog.read_text())
    model = args.model or document.get("active_model", "qwen3.5-27b")
    dataset = args.dataset or (document.get("active_dataset") if args.model is None else None)
    destination = args.output or ROOT / "figure/e3/trace-state-vs-llm" / args.harness / model / (dataset or "historical")
    run(args.catalog.resolve(), destination.resolve(), args.harness, model, dataset)
