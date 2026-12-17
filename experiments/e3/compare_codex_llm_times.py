"""Compare native Sol-high and retained Qwen/DeepSeek LLM times on shared successes."""

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import ROOT, load_rows

MODELS = {"qwen3.5-27b": "Qwen3.5-27B", "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
          "gpt-6.1-sol": "GPT-6.1 Sol · high"}
WORKLOADS = ("Filesystem", "Retail", "ScientificComputation")
COLORS = ("#7aa9df", "#ce7b9c", "#8b3898")
OUTPUT = ROOT / "figure/e3/llm-time-comparison/codex/qwen-deepseek-sol-high"


def paired_ratio(values: list[float]) -> dict:
    """Bootstrap over shared tasks; predeclare a 20% practical difference threshold."""
    if not values:
        return {"tasks": 0, "median_ratio": None, "ci95": None, "clearly_longer": None}
    ratios = np.asarray(values)
    assert np.isfinite(ratios).all() and (ratios > 0).all()
    median = float(np.median(ratios))
    if len(values) < 10:
        return {"tasks": len(values), "median_ratio": median, "ci95": None, "clearly_longer": None}
    samples = np.random.default_rng(20261108).choice(ratios, size=(2000, len(ratios)), replace=True)
    low, high = np.quantile(np.median(samples, axis=1), [.025, .975])
    return {"tasks": len(values), "median_ratio": median, "ci95": [float(low), float(high)],
            "clearly_longer": bool(median >= 1.2 and low > 1)}


def run() -> dict:
    """Use one common successful task cohort per workload; never pair unrelated rounds."""
    rows, excluded, evidence = {}, {}, {}
    for model in MODELS:
        selected, omitted, hashes = load_rows(ROOT / "traces/catalog.json", "codex", model)
        assert len({r["task"] for r in selected}) == len(selected)
        rows[model] = {r["task"]: r for r in selected}
        excluded[model] = len(omitted)
        evidence.update(hashes)
    data, metrics, ratios, plotted = {}, {}, {}, []
    for workload in WORKLOADS:
        common = set.intersection(*[{task for task, row in rows[model].items() if row["workload"] == workload} for model in MODELS])
        data[workload], metrics[workload], ratios[workload] = {}, {}, {}
        for model in MODELS:
            group = [rows[model][task] for task in sorted(common)]
            durations = [call["duration_s"] for row in group
                         for call in map(json.loads, (Path(row["directory"]) / "llm-requests.jsonl").read_text().splitlines())]
            totals = [row["D_llm_s"] for row in group]
            data[workload][model] = {"rounds": durations, "tasks": totals}
            metrics[workload][model] = {"tasks": len(group), "llm_requests": len(durations),
                "round_mean_s": float(np.mean(durations)) if durations else None,
                "round_median_s": float(np.median(durations)) if durations else None,
                "round_p90_s": float(np.quantile(durations, .9)) if durations else None,
                "task_D_median_s": float(np.median(totals)) if totals else None,
                "task_llm_calls_median": float(np.median([row["candidate_api_calls"] for row in group])) if group else None}
            plotted.extend({"model": model, "workload": workload, "task": row["task"], "D_llm_s": row["D_llm_s"],
                "llm_calls": row["candidate_api_calls"], "task_mean_round_s": row["D_llm_s"] / row["candidate_api_calls"]}
                for row in group)
        for baseline in ("qwen3.5-27b", "deepseek-v4.1-flash"):
            task_ratios, round_ratios = [], []
            for task in sorted(common):
                target, reference = rows["gpt-6.1-sol"][task], rows[baseline][task]
                ratio = target["D_llm_s"] / reference["D_llm_s"]
                task_ratios.append(ratio)
                round_ratios.append(ratio * reference["candidate_api_calls"] / target["candidate_api_calls"])
            ratios[workload][baseline] = {"task_D": paired_ratio(task_ratios), "task_mean_round": paired_ratio(round_ratios)}
    assert plotted, "No shared successful tasks yet"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
        fig.subplots_adjust(left=.12, right=.98, top=.83, bottom=.15, hspace=.15)
        for ax, key, label in zip(axes, ("rounds", "tasks"), ("LLM request time (s)", "Task total LLM time (s)")):
            for i, workload in enumerate(WORKLOADS):
                for j, (model, color) in enumerate(zip(MODELS, COLORS)):
                    values = data[workload][model][key]
                    if values:
                        ax.boxplot([values], positions=[i * 4 + j], widths=.65, patch_artist=True, manage_ticks=False,
                            whis=(5, 95), showfliers=False, boxprops={"facecolor": color, "alpha": .75},
                            medianprops={"color": "#222222", "linewidth": 1.2})
            ax.set_yscale("log")
            ax.set_ylabel(label)
            ax.grid(axis="y", color="#dddddd", linestyle=":", linewidth=.6)
        axes[-1].set_xticks([1, 5, 9], ["Filesystem", "Retail", "Scientific computation"])
        fig.suptitle("Codex: LLM request time and task LLM total", fontsize=12, y=.98)
        fig.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(COLORS, MODELS.values())],
                   loc="upper center", bbox_to_anchor=(.5, .94), ncol=3, frameon=False, fontsize=8)
        fig.text(.5, .035, "Shared successful tasks · log y axes · boxes: Q1–median–Q3 · whiskers: P5–P95",
                 ha="center", fontsize=8, color="#555555")
        for extension in ("png", "pdf", "svg"):
            fig.savefig(OUTPUT / ("llm_time_comparison." + extension), dpi=300)
        plt.close(fig)
    with (OUTPUT / "paired-tasks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plotted[0]))
        writer.writeheader()
        writer.writerows(plotted)
    report = {"generated_utc": datetime.now(UTC).isoformat(), "models": MODELS, "metrics": metrics,
        "paired_sol_ratios": ratios, "successful_available": {model: len(values) for model, values in rows.items()},
        "excluded": excluded, "selection": "Intersection of successful complete original tasks across all three models, separately per workload. Task retries excluded; same native benchmark MCP tools and graders.",
        "clearly_longer_definition": "At least ten shared tasks, median paired ratio >= 1.2 and bootstrap 95% lower bound > 1. Bootstrap resamples tasks, not repeated model runs. This is descriptive, not an isolated causal effect of model or reasoning effort.",
        "measurement": "LLM request lifetime through response completion; includes generation, client/network/service latency. Excludes tools/customer simulation and native WebSocket warmup. Not pure GPU thinking time.",
        "limits": "Qwen/DeepSeek use HTTP streaming relays; subscribed Sol uses native WebSocket spans. Concurrency, transport, sampling defaults and reasoning implementations differ. Per-round distributions contain different model-chosen calls.",
        "source_sha256": evidence, "analysis_sha256": digest(Path(__file__)), "model_calls_for_analysis": 0}
    (OUTPUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    svg = (OUTPUT / "llm_time_comparison.svg").read_text()
    svg = svg[svg.index("<svg"):]
    counts = "、".join(f"{workload} {metrics[workload]['gpt-6.1-sol']['tasks']} 条" for workload in WORKLOADS)
    html = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>'
        'body{margin:0;color:var(--foreground);font-family:var(--font-sans)}svg{display:block;width:100%;height:auto}'
        'p{font-size:13px;line-height:1.6;color:var(--muted-foreground)}</style></head><body>' + svg +
        '<p>共同成功任务：' + counts + '。上图为单轮请求时间，下图为每条任务的 LLM 总时间；工具和客户等待均排除。</p>'
        '<p>包含网络和服务端等待。三批并发、传输方式及默认采样参数不同，请结合这些差异解读。</p></body></html>')
    (OUTPUT / "llm_time_comparison.html").write_text(html)
    print(json.dumps({"successful_available": report["successful_available"], "metrics": metrics, "paired_sol_ratios": ratios}, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    run()
