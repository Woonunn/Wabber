"""Overlay successful traces; use --compare-harnesses for the two DeepSeek runs."""

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import COLORS, LABELS, ROOT, load_rows

MODELS = {"qwen3.5-27b": "Qwen3.5-27B", "deepseek-v4.1-flash": "DeepSeek V4.1 Flash"}
OUTPUT = ROOT / "figure/e3/trace-state-vs-llm/codex/qwen35-27b-vs-deepseek-v41-flash"


def run(*, compare_harnesses: bool = False) -> dict:
    """Keep successful measured captures, including explicitly selected replacements."""
    series = [("codex", model, label) for model, label in MODELS.items()]
    output = OUTPUT
    title = "Codex: Qwen3.5-27B vs DeepSeek V4.1 Flash"
    footer = "Successful original attempts only · log–log axes · no jitter or aggregation"
    if compare_harnesses:
        series = [(name, "deepseek-v4.1-flash", label) for name, label in
                  (("codex", "Codex"), ("deepseek-harness", "DeepSeek Harness"))]
        output = ROOT / "figure/e3/trace-state-vs-llm/deepseek-v41-flash/codex-vs-deepseek-harness"
        title = "DeepSeek V4.1 Flash: Codex vs DeepSeek Harness"
        footer = "Successful captures only · log–log axes · DeepSeek Harness includes 1 selected replacement"
    rows, excluded, sources = [], [], {}
    for harness, model, _ in series:
        selected, omitted, evidence = load_rows(ROOT / "traces/catalog.json", harness, model)
        rows.extend(selected)
        excluded.extend({"harness": harness, "model": model, **row} for row in omitted)
        sources.update(evidence)
    assert rows and all(r["business_passed"] and r["capture_complete"] for r in rows)
    assert len({(r["harness"], r["model"], r["task"]) for r in rows}) == len(rows), "Duplicate configuration/task points"
    if compare_harnesses:
        cohorts = [{r["task"] for r in rows if r["harness"] == harness} for harness, _, _ in series]
        assert len(rows) == 426 and len(cohorts[0]) == 213 and cohorts[0] == cohorts[1]
        assert sum(r["selected_replacement"] for r in rows) == 1
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10,
             "axes.linewidth": .7, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(7.6, 5.4))
        fig.subplots_adjust(left=.14, right=.98, bottom=.16, top=.77)
        for number, (harness, model, _) in enumerate(series):
            for workload, color in COLORS.items():
                group = [r for r in rows if r["harness"] == harness and r["model"] == model and r["workload"] == workload]
                first = number == 0
                ax.scatter([r["D_llm_s"] for r in group], [r["S_total_MiB"] for r in group],
                    marker="o" if first else "^", s=24 if first else 32,
                    facecolors=color if first else "none", edgecolors="white" if first else color,
                    linewidths=.35 if first else .85, alpha=.8 if first else .95, zorder=3 if first else 4)
        assert sum(len(c.get_offsets()) for c in ax.collections) == len(rows)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(min(r["D_llm_s"] for r in rows) * .85, max(r["D_llm_s"] for r in rows) * 1.15)
        ax.set_ylim(min(r["S_total_MiB"] for r in rows) * .6, max(r["S_total_MiB"] for r in rows) * 1.7)
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 3, 5]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$D$: Total LLM API time (s)")
        ax.set_ylabel(r"$S$: Cumulative logical state reads + writes (MiB)")
        ax.grid(which="major", color="#d5d5d5", linewidth=.55, linestyle=":")
        ax.set_axisbelow(True)
        workloads = [Line2D([], [], color=color, marker="s", linestyle="none", markersize=6,
                            label=LABELS[name]) for name, color in COLORS.items()]
        legend = ax.legend(handles=workloads, loc="lower center", bbox_to_anchor=(.5, 1.14),
                           ncol=3, frameon=False, fontsize=8)
        ax.add_artist(legend)
        models = [Line2D([], [], color="#444444", marker="o" if number == 0 else "^",
                         markerfacecolor="#444444" if number == 0 else "none",
                         linestyle="none", markersize=6,
                         label=f"{label} ({sum(r['harness'] == harness and r['model'] == model for r in rows)})")
                  for number, (harness, model, label) in enumerate(series)]
        ax.legend(handles=models, loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False, fontsize=8)
        fig.suptitle(title, fontsize=11, y=.98)
        fig.text(.5, .025, footer,
                 ha="center", fontsize=7, color="#555555")
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output / ("state_vs_llm." + extension), dpi=360)
        plt.close(fig)
    for name, values in [("plotted-traces.csv", rows), ("excluded-traces.csv", excluded)]:
        with (output / name).open("w", newline="") as stream:
            if values:
                writer = csv.DictWriter(stream, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
    report = {"generated_utc": datetime.now(UTC).isoformat(), "plotted": len(rows),
        "by_model": {model: {"plotted": sum(r["model"] == model for r in rows),
            "workloads": dict(Counter(r["workload"] for r in rows if r["model"] == model)),
            "excluded": dict(Counter(r["reason"] for r in excluded if r["model"] == model))}
            for model in dict.fromkeys(model for _, model, _ in series)},
        "reviewed_qwen_scientific_successes": sum(r["grading_basis"] == "answer_parser_compatibility_review" for r in rows),
        "selection": "Successful complete original attempts per model; failures and task retries excluded. All successful DeepSeek tasks included, including six whose Qwen attempts failed. Not a paired-only cohort.",
        "D": "Original sum of candidate API durations through EOF, excluding tool and customer time.",
        "S": "Original cumulative SDK logical state reads plus writes, including repeated accesses; MiB=bytes/2^20.",
        "comparison_limit": "Concurrency differs: Qwen easy142=4, scientific71=2; DeepSeek initial4=2 then maximum8, with scientific limit2. Model speed comparisons must account for this difference.",
        "source_sha256": sources, "script_sha256": digest(Path(__file__)), "model_calls_for_plotting": 0}
    if compare_harnesses:
        report.pop("by_model")
        report.pop("reviewed_qwen_scientific_successes")
        report.update(model="deepseek-v4.1-flash", by_harness={harness: {
            "plotted": sum(r["harness"] == harness for r in rows),
            "workloads": dict(Counter(r["workload"] for r in rows if r["harness"] == harness)),
            "selected_replacements": sum(r["harness"] == harness and r["selected_replacement"] for r in rows),
            "excluded": dict(Counter(r["reason"] for r in excluded if r["harness"] == harness))}
            for harness, _, _ in series},
            selection="Same 213 tasks per harness, all successful and complete; one authorized Retail replacement for DeepSeek Harness. No duplicate attempts or failed original interruption plotted.",
            comparison_limit="Codex used Bailian Responses; DeepSeek Harness used official DeepSeek Messages. Harness, protocol, provider, capture time, and backend model revision can affect D. This comparison does not isolate harness overhead. Both batches used maximum8/scientific2 after their initial checks.")
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    svg = (output / "state_vs_llm.svg").read_text()
    svg = svg[svg.index("<svg"):]
    if compare_harnesses:
        note = (f'<p>共 {len(rows)} 个点：Codex 213 条，DeepSeek Harness 213 条；每组均包含三个 workload 各 71 条。'
                '实心圆：Codex；空心三角：DeepSeek Harness。包含用户指定补跑的 retail-easy-065，首次断流记录不绘制。</p>'
                '<p>D 为候选 LLM API 总耗时（含服务端、网络等等待），不含工具和用户模拟；S 为累计逻辑状态读写量。'
                'Codex 使用百炼 Responses API，DeepSeek Harness 使用官方 Messages API；差异不能单独归因于 harness。</p>')
    else:
        note = (f'<p>共 {len(rows)} 条成功 trace：Qwen {report["by_model"]["qwen3.5-27b"]["plotted"]} 条，'
                f'DeepSeek {report["by_model"]["deepseek-v4.1-flash"]["plotted"]} 条。'
                f'已排除 {sum(r["reason"] == "business_failed" for r in excluded)} 条失败及所有重试记录。'
                f'Qwen 科学计算包含 {report["reviewed_qwen_scientific_successes"]} 条答案解析兼容复核通过的记录。</p>'
                '<p>D 为原始 LLM API 总耗时；S 为累计逻辑状态读写量。两批并发配置不同，速度比较需考虑此差异。</p>')
    html = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>'
        'body{margin:0;color:var(--foreground);font-family:var(--font-sans)}'
        'svg{display:block;width:100%;height:auto}p{font-size:13px;line-height:1.6;color:var(--muted-foreground)}'
        '</style></head><body>' + svg + note +
        '</body></html>')
    (output / "state_vs_llm.html").write_text(html)
    print(json.dumps({k: v for k, v in report.items() if k != "source_sha256"}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-harnesses", action="store_true")
    args = parser.parse_args()
    run(compare_harnesses=args.compare_harnesses)
