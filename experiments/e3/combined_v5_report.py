"""Report the seven strategies on the same ordered requests, with Wabber highlighted."""

import json
from collections import Counter
from decimal import Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.e3.compare_four_platforms import PROVIDERS, write_csv
from experiments.e3.manifest import digest

LABELS = {
    "ali_fc": "Aliyun FC",
    "ali_agentrun": "Aliyun AgentRun¹",
    "aws_lambda": "AWS Lambda",
    "aws_agentcore": "AWS AgentCore",
    "wabber": "Wabber",
    "random": "Uniform random",
    "oracle": "Per-request minimum",
}
COLORS = {
    "ali_fc": "#187456",
    "ali_agentrun": "#5A67A8",
    "aws_lambda": "#BD802B",
    "aws_agentcore": "#698B98",
    "wabber": "#B32C41",
    "random": "#756459",
    "oracle": "#273849",
}
STYLES = {
    "ali_fc": "--",
    "ali_agentrun": (0, (5, 2, 1, 2)),
    "aws_lambda": "-",
    "aws_agentcore": "-",
    "wabber": "-",
    "random": (0, (4, 3)),
    "oracle": ":",
}


def draw(folder, series):
    fig, (ax, zoom) = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.35),
        gridspec_kw={"width_ratios": [1.55, 1]},
        layout="constrained",
    )
    x = range(len(series) + 1)
    for panel, keys in [
        (ax, LABELS),
        (zoom, ["ali_fc", "ali_agentrun", "wabber", "oracle"]),
    ]:
        for key in keys:
            values = [0.0] + [float(row[key + "_cny"]) for row in series]
            panel.plot(
                x,
                values,
                color=COLORS[key],
                linestyle=STYLES[key],
                linewidth=3.4 if key == "wabber" else 1.7,
                zorder=5 if key == "wabber" else 2,
                label=LABELS[key],
            )
        panel.set(
            xlabel="Requests in arrival order", xlim=(0, len(series)), ylim=(0, None)
        )
        panel.grid(axis="y", alpha=0.18)
        panel.spines[["top", "right"]].set_visible(False)
    ax.set(title="All seven strategies", ylabel="Cumulative cost (CNY)")
    zoom.set(title="Wabber, Aliyun baselines and lower bound")
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(handles, labels, loc="upper left", frameon=False, fontsize=9)
    for txt in legend.get_texts():
        if txt.get_text() == "Wabber":
            txt.set_weight("bold")
            txt.set_color(COLORS["wabber"])
    fig.suptitle(
        f"Cold start across {len(series)} requests", fontsize=16, fontweight="bold"
    )
    fig.supxlabel(
        "¹ Aliyun FC exclusive MCP Session configuration. Costs from matched cloud usage. Wabber includes metered retrieval cost.",
        fontsize=9,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(folder / f"cumulative_cost.{ext}", dpi=195)
    plt.close(fig)


def report(folder, detail, series, policy, plan):
    totals = {
        k: sum((Decimal(r[k + "_cost_cny"]) for r in detail), Decimal(0))
        for k in LABELS
    }
    assert len(detail) == len(series) == len({r["arrival_id"] for r in detail}) == 742
    for k, v in totals.items():
        assert v == Decimal(series[-1][k + "_cny"])
    for row in detail:
        costs = {p: Decimal(row[p + "_cost_cny"]) for p in PROVIDERS}
        assert (
            costs[row["oracle_provider"]]
            == min(costs.values())
            == Decimal(row["oracle_cost_cny"])
        )
        assert costs[row["random_provider"]] == Decimal(row["random_cost_cny"])
        assert costs[row["selected_platform"]] + Decimal(
            row["routing_model_cost_cny"]
        ) == Decimal(row["wabber_cost_cny"])
    best = min(PROVIDERS, key=totals.get)
    comparisons = [
        {
            "strategy": k,
            "total_cny": str(v),
            "mean_request_cny": str(v / len(detail)),
            "above_oracle_cny": str(v - totals["oracle"]),
            "saving_vs_seeded_random_pct": round(
                100 * float(1 - v / totals["random"]), 3
            ),
        }
        for k, v in totals.items()
    ]
    write_csv(folder / "comparison.csv", comparisons)
    groups = []
    for field in ("cohort", "workload"):
        for value in sorted({r[field] for r in detail}):
            group = [r for r in detail if r[field] == value]
            groups.append(
                {
                    "group_by": field,
                    "group": value,
                    "requests": len(group),
                    **{
                        k + "_cny": str(sum(Decimal(r[k + "_cost_cny"]) for r in group))
                        for k in LABELS
                    },
                }
            )
    write_csv(folder / "groups.csv", groups)
    totals_by_choice = Counter(r["selected_platform"] for r in detail)
    complete = all(r["routing_cost_complete"] for r in detail)
    summary = {
        "requests": len(detail),
        "initial_history": 0,
        "passes": 1,
        "arrival_seed": 9,
        "random_seed": 9,
        "duration_ms": plan["duration_ms"],
        "policy": policy,
        "task_model_calls": 0,
        "cloud_tool_invocations": 0,
        "original_requests": sum(r["cohort"] == "original" for r in detail),
        "expanded_requests": sum(r["cohort"] == "expansion" for r in detail),
        "strategies": comparisons,
        "best_fixed": best,
        "wabber_selected": dict(totals_by_choice),
        "oracle_matches": sum(
            Decimal(r["cost_cny"]) == Decimal(r["oracle_cost_cny"]) for r in detail
        ),
        "explorations": sum(r["explored"] for r in detail),
        "above_oracle_on_explorations_cny": str(
            sum(
                (
                    Decimal(r["wabber_cost_cny"]) - Decimal(r["oracle_cost_cny"])
                    for r in detail
                    if r["explored"]
                ),
                Decimal(0),
            )
        ),
        "retrieval_cost_complete": complete,
        "retrieval_errors": dict(
            Counter(r["retrieval_error"] for r in detail if r["retrieval_error"])
        ),
        "retrieval_configured_cost_cny": str(
            sum(Decimal(r["routing_model_cost_cny"]) for r in detail)
        ),
        "mean_uniform_random_total_cny": str(sum(totals[p] for p in PROVIDERS) / 4),
        "wabber_saving_vs_best_fixed_pct": 100
        * float(1 - totals["wabber"] / totals[best]),
        "cumulative_cost_table_sha256": digest(folder / "cumulative_cost.csv"),
    }
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    draw(folder, series)
    fixed_difference = totals["wabber"] - totals[best]
    matches = summary["oracle_matches"]
    overall_status = "高于" if fixed_difference >= 0 else "低于"
    explanation = [
        "# Wabber 冷启动费用对比",
        "",
        (
            f"同一批 742 道题只跑一遍。Wabber 合计 ¥{totals['wabber']:.4f}，"
            f"{overall_status}最佳固定平台 {LABELS[best]} ¥{abs(fixed_difference):.4f}。"
            f"它有 {matches} 次选中当题最低价。"
        ),
        "",
        "| 策略 | 742 道合计（元） |",
        "| --- | ---: |",
        *(f"| {LABELS[k]} | {v:.4f} |" for k, v in totals.items()),
        "",
        "![累计费用曲线](cumulative_cost.png)",
        "",
        (
            f"Wabber 有 {summary['explorations']} 次选择被策略标为主动探索。"
            f"这些请求比各自最低价合计多花 ¥{Decimal(summary['above_oracle_on_explorations_cny']):.4f}，"
            f"全部 742 道与逐题最低价的总差额为 ¥{totals['wabber'] - totals['oracle']:.4f}。"
            "关掉探索会改变后续能学到的经验。"
        ),
        "",
        "## 这些数字怎样得出",
        "",
        (
            "本轮沿用 v5 封存题单。旧实验的 406 次包含两种执行框架各做同一批 203 道题。"
            "本轮每题只计一次，原集使用 Codex 的 203 条 trace，扩展集使用 539 条 direct-chat trace。"
            "每题都有四个平台分别跑过的用量和费用，共 2,968 格。只使用匹配 trace 的成功记录。"
        ),
        "",
        (
            "所有策略使用同一个打乱顺序（种子 9），沿用上一轮的到达间隔。"
            "Wabber 一开始没有任何已完成请求。选平台前可以看题目和可用工具，"
            "收到所选平台的完成反馈后才学习该次结果。其他平台的价格只在事后评分时使用。"
            "策略沿用现有配置，目标为费用，探索率为 0.35。"
        ),
        "",
        (
            f"均匀随机一栏是种子 9 的一次抽签结果。若重复很多次，按四平台等概率计算的期望总额为 "
            f"¥{Decimal(summary['mean_uniform_random_total_cny']):.4f}。"
            "理论最低价让每道题都选这一次执行中最便宜的平台。"
        ),
        "",
        (
            "费用按原生用量、归档单价和汇率折为人民币。账号折扣、免费额度和未分摊项目按源表口径处理。"
            "阿里 AgentRun 沿用历史 FC 独占 MCP Session 配置。FaaS 按工具调用恢复和同步状态，"
            "MCP Session 在会话内保留状态。本轮复用了这些云执行记录。"
        ),
        "",
        (
            f"Wabber 本轮的检索费用按仓库配置计为 ¥{summary['retrieval_configured_cost_cny']}。"
            "程序使用真实检索调用的耗时来安排反馈可用的时刻，假设云用量在任务结束时即可取得。"
            "复跑时服务响应速度的变化可能影响后续选择。"
        ),
        "",
        (
            "从仓库根目录执行 `python -m experiments.e3.replay_combined_v5 --output <新目录>` 可以复跑。"
            "需要实验环境和已配置的检索服务。逐题核对可直接查看下列文件。"
        ),
        "",
        (
            "[合并费用表](merged-measurements.csv) · [逐题选择及费用](requests.csv) · "
            "[任务类型分项](groups.csv) · [累计费用](cumulative_cost.csv) · [结果摘要](summary.json) · "
            "[输入哈希](input-seal.json)"
        ),
    ]
    (folder / "REPORT.md").write_text("\n".join(explanation) + "\n")
