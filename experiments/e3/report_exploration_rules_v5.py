"""Score the five isolated Wabber replays, including within-family payback."""

import json
from collections import defaultdict
from decimal import Decimal
from itertools import accumulate
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.test_exploration_rules_v5 import OUTPUT, STRATEGIES

NAMES = {
    "current": "Current Wabber",
    "payback": "1  Payback before first probe",
    "pending": "2  Wait for outstanding probe",
    "retry": "3  Recheck expensive arms",
    "combined": "All three rules",
}
COLORS = {
    "current": "#374151",
    "payback": "#2478ac",
    "pending": "#6f62aa",
    "retry": "#b67622",
    "combined": "#a7233d",
}
D = Decimal


def recovery(differences):
    """Index after which cumulative savings remain positive through the last sample."""
    balances = list(accumulate(differences))
    final = balances[-1]
    if all(value == 0 for value in differences):
        return {
            "status": "tied",
            "request": None,
            "following_n": 0,
            "following_savings_per_1000_cny": None,
        }
    if final <= 0:
        return {
            "status": "no_positive_finish",
            "request": None,
            "following_n": 0,
            "following_savings_per_1000_cny": None,
        }
    start = max((i for i, value in enumerate(balances, 1) if value <= 0), default=0) + 1
    following = differences[start:]
    return {
        "status": "recovered"
        if min(balances[:start]) < 0
        else "ahead_without_prior_deficit",
        "request": start,
        "following_n": len(following),
        "following_savings_per_1000_cny": str(1000 * sum(following) / len(following))
        if following
        else None,
    }


def stress_summary():
    """Equal-weight families and seeds; the last 1,000 visits use held-out IDs."""
    data = []
    for seed, suffix in [(9, ""), (17, "-seed17"), (31, "-seed31")]:
        result = v5.table(OUTPUT / f"stress-payback{suffix}.csv")
        splits = v5.table(OUTPUT / f"stress-splits{suffix}.csv")
        by_family = defaultdict(lambda: defaultdict(set))
        for row in splits:
            by_family[row["family"]][row["source"]].add(row["task"])
        assert len(by_family) == 15
        for r in result:
            ids = by_family[r["family"]]
            assert not (ids["first_1200"] & ids["last_1000"])
            assert len(ids["first_1200"]) == int(r["train_ids"])
            assert len(ids["last_1000"]) == int(r["heldout_ids"])
            data.append({**r, "seed": seed})
    v5.four.write_csv(OUTPUT / "stress-all-runs.csv", data)
    summaries = []
    for target in ("current", "fc"):
        for k in STRATEGIES:
            group = [r for r in data if r["against"] == target and r["strategy"] == k]
            assert len(group) == len({(r["seed"], r["family"]) for r in group}) == 45
            heldout = [D(r["heldout_1000_saved_cny"]) for r in group]
            recovered = [int(r["request"]) for r in group if r["status"] == "recovered"]
            seed_means = [
                sum(D(r["heldout_1000_saved_cny"]) for r in group if r["seed"] == seed)
                / 15
                for seed in (9, 17, 31)
            ]
            summaries.append(
                {
                    "strategy": k,
                    "against": target,
                    "streams": len(group),
                    "mean_first_1200_saved_cny": sum(
                        D(r["first_1200_saved_cny"]) for r in group
                    )
                    / 45,
                    "mean_heldout_1000_saved_cny": sum(heldout) / 45,
                    "min_seed_mean_cny": min(seed_means),
                    "max_seed_mean_cny": max(seed_means),
                    "heldout_wins": sum(v > 0 for v in heldout),
                    "heldout_ties": sum(v == 0 for v in heldout),
                    "heldout_losses": sum(v < 0 for v in heldout),
                    "caught_up_after_deficit": len(recovered),
                    "median_catchup_request_among_recovered": median(recovered)
                    if recovered
                    else None,
                    "ahead_without_deficit": sum(
                        r["status"] == "ahead_without_prior_deficit" for r in group
                    ),
                    "equal_throughout": sum(r["status"] == "tied" for r in group),
                    "no_positive_finish": sum(
                        r["status"] == "no_positive_finish" for r in group
                    ),
                }
            )
    v5.four.write_csv(OUTPUT / "stress-summary.csv", summaries)
    return summaries


def write_notes(comparison, stress):
    labels = {
        "current": "现有 Wabber",
        "payback": "① 首探算回本",
        "pending": "② 等同类反馈",
        "retry": "③ 昂贵平台择期复试",
        "combined": "三条一起",
    }
    lines = [
        "# 三条探索规则的配对回放",
        "",
        "金额为人民币，正的节省额表示比同组对照便宜。",
        "",
        "## 742 道题的完整 Wabber 回放",
        "",
        "| 策略 | 总费用 | 相对现有 Wabber 节省 | 平台选择不同的请求 | 命中当题最低价 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in comparison:
        lines.append(
            f"| {labels[r['strategy']]} | {r['total_cny']:.5f} | {r['saved_vs_current_cny']:+.5f} | {r['different_choices']} | {r['oracle_hits']} |"
        )
    lines.extend(
        [
            "",
            "![五组累计费用及差额](cost-comparison.png)",
            "",
            (
                "每组从空历史开始，依次接收 v5 的 203 道原题和 539 道扩展题混排后的同一条流。"
                "执行时只学习已完成、已选平台的回执；按相同题目固定上一轮实测的路由耗时，所选云平台的执行时间取该平台的实测值。"
                "相同检索输入可复用已有模型输出。平台未入围时跳过其数值预测，保留其候选资格及探索计数处理。"
                "原策略的 742 项派发和逐题费用已逐项对齐归档记录。费用沿用平台原生用量折算口径和归档的零检索单价。"
            ),
            "",
            "## 规则的实验定义",
            "",
            (
                "① 按部署工具和执行框架、模型、控制配置，以及到达时已知的输入字节数、文件数和规模提示分组。"
                "规模按 2 的幂分箱。用过去一小时的同类到达次数估计下一小时的机会。"
                "首次探索比较可能收益乘次数与试错代价。缺少可比价格时，按试错多花一单、每单可能省半单计算，需先见到两笔同类到达。"
                "可信的历史预测存在时使用其价格和随样本数收窄的不确定范围。"
            ),
            "",
            (
                "② 直接使用 Wabber 的兼容性、规模与在途反馈判断。候选平台有同类结果未回时暂停对它的探索；其他可用平台仍可试。"
                "所有平台都在等结果时，可用的默认平台继续承接正常流量。"
            ),
            "",
            (
                "③ 对每个平台和同类输入保存已回账单。中位数贵于当前参考平台时，等待的同类到达数随价差和重复贵的观测增加。"
                "具体等待数取价格比（最多 8）乘以每次重复确认后的 2 倍退避，最多 1,024 次。到期恢复抽取资格。"
                "新配置、新价格版本或一小时窗口到期时，把新证据与旧证据区分开。742 道主实验的云费率固定。"
            ),
            "",
            "## 高流量压力测试",
            "",
            (
                "这部分单独测试探索选择器。对四个平台的价格预测统一采用该组已完成的本平台费用中位数，模拟弹性容量。"
                "每个任务族每秒到达一笔，工具耗时、路由延迟和费用来自实测记录。"
                "取至少有 20 道不同题的 15 个组，以种子 9、17、31 分别打乱题目，形成 45 条流。"
                "每条流的前 1,200 次从三分之二的题目中有放回抽取，后 1,000 次只从其余题目抽取，继续接收反馈。"
                "各策略用相同的抽签顺序和到达时间。每个组和每个种子等权。每条流的最后一段包含至少 7 道独立题 ID。"
            ),
            "",
            "| 策略 | 前 1,200 次平均节省（元） | 留出 1,000 次平均节省（元） | 后段省 / 平 / 贵的流数 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for r in stress:
        if r["against"] == "current":
            lines.append(
                f"| {labels[r['strategy']]} | {r['mean_first_1200_saved_cny']:+.5f} | {r['mean_heldout_1000_saved_cny']:+.5f} | {r['heldout_wins']} / {r['heldout_ties']} / {r['heldout_losses']} |"
            )
    lines.extend(
        [
            "",
            (
                "回本按同一条流中的累计费用计算。曾落后、后来直到该流结束都保持严格领先，才记作追回早期投入。"
                "从未落后的领先、持平以及到结束仍未领先分别记录。短流里折算的每千次均值附有分母；压力测试的留出段实际执行了 1,000 次模拟派发。"
            ),
            "",
            "[742 道逐题对照](paired-requests.csv) · [按任务族回本](groups-payback.csv) · [压力测试汇总](stress-summary.csv) · [45 条流明细](stress-all-runs.csv)",
            "",
            (
                "主实验入口为 `experiments.e3.test_exploration_rules_v5`，按五个策略名分别执行。"
                "压力测试入口为 `experiments.e3.stress_exploration_rules_v5 --seed N`，最终由 `experiments.e3.report_exploration_rules_v5` 核验、汇总和绘图。"
            ),
        ]
    )
    scenario_rows = v5.table(OUTPUT / "synthetic-price-change.csv")
    assert len(scenario_rows) == 300
    early = {
        (r["seed"], r["strategy"]): r["early_b_probes"]
        for r in scenario_rows
        if r["scenario"] == "stable"
    }
    assert all(
        early[r["seed"], r["strategy"]] == r["early_b_probes"] for r in scenario_rows
    )
    lines.extend(
        [
            "",
            "## 价格变化的机制验证",
            "",
            (
                "这组数字是人为设定的例子。A 每次 0.01 元，B 起初 0.04 元，两者反馈都延迟 10 秒。"
                "第 1,201 笔起设置两种场景：B 维持原价，或静默降到 0.005 元。各策略只从已选平台得到反馈。"
                "两种场景使用同一组 30 个种子。此处仍使用压力测试的同类费用中位数估计器。"
            ),
            "",
            "| 策略 | 维持原价时后 1,000 笔（元） | 降价时后 1,000 笔（元） | 降价后试到 B 的流数 | 首次发现的请求序号中位数 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in STRATEGIES:
        group = [r for r in scenario_rows if r["strategy"] == name]
        costs = {
            key: sum(D(r["last_1000_cny"]) for r in group if r["scenario"] == key) / 30
            for key in ("stable", "unannounced_drop")
        }
        first = [
            int(r["first_b_after_boundary"])
            for r in group
            if r["scenario"] == "unannounced_drop" and r["first_b_after_boundary"]
        ]
        lines.append(
            f"| {labels[name]} | {costs['stable']:.4f} | {costs['unannounced_drop']:.4f} | {len(first)} / 30 | {median(first) if first else '—'} |"
        )
    lines.extend(["", "[机制测试逐次实验](synthetic-price-change.csv)"])
    (OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n")


def figure(rows, folder=OUTPUT, *, promoted_payback=False):
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(12, 4.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    names = {**NAMES, "current": "Previous Wabber", "payback": "Wabber (payback)"} if promoted_payback else NAMES
    highlight = "payback" if promoted_payback else "combined"
    for k in STRATEGIES:
        values = [0, *accumulate(float(r[k + "_cny"]) for r in rows)]
        a.plot(
            range(len(values)),
            values,
            color=COLORS[k],
            label=names[k],
            lw=3.1 if k == highlight else 1.8,
            ls=":" if k == "pending" else "--" if k == "current" else "-",
            zorder=4 if k == "pending" else 3 if k == highlight else 2,
        )
        if k != "current":
            savings = [
                0,
                *accumulate(float(r["current_cny"] - r[k + "_cny"]) for r in rows),
            ]
            b.plot(
                range(len(savings)),
                savings,
                color=COLORS[k],
                lw=3 if k == highlight else 1.7,
                ls=":" if k == "pending" else "-",
            )
    b.axhline(0, color="#555", linewidth=0.7, zorder=0)
    for axis in (a, b):
        axis.set(xlabel="Requests in arrival order", xlim=(0, len(rows)))
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    a.set(title="Cumulative cost", ylabel="CNY")
    b.set(title=f"Savings over {names['current']}", ylabel="CNY saved")
    a.legend(frameon=False, fontsize=8)
    fig.savefig(folder / "cost-comparison.png", dpi=180)
    plt.close(fig)


def report():
    bank = {r["task"]: r for r in v5.table(v5.OUT / "requests.csv")}
    data = {k: v5.table(OUTPUT / k / "requests.csv") for k in STRATEGIES}
    for k, run in data.items():
        assert [r["task"] for r in run] == list(bank) and len(run) == 742
        assert all(
            r["success"] == "True"
            and r["routing_cost_complete"] == "True"
            and not r["retrieval_error"]
            for r in run
        )
        observed = {}
        for line in (OUTPUT / k / "completions.jsonl").open():
            c = json.loads(line)
            observed[c["arrival_id"]] = c
        with (OUTPUT / k / "decisions.jsonl").open() as stream:
            for d, r in zip(map(json.loads, stream), run, strict=True):
                rid = r["task"]
                assert (
                    d["request_id"] == rid
                    and d["selected"] == observed[rid]["provider"]
                )
                assert all(
                    observed[hit]["available_ns"] <= d["decision_ns"]
                    and observed[hit]["provider"] == c["key"]
                    for c in d["candidates"]
                    for hit in c["cost_training_ids"]
                )
                assert D(r["cost_cny"]) == D(
                    bank[rid][r["selected_platform"] + "_cost_cny"]
                )
                if k == "current":
                    assert r["selected_provider"] == bank[rid]["selected_pool"]
                    assert r["explored"] == bank[rid]["explored"] and D(
                        r["cost_cny"]
                    ) == D(bank[rid]["cost_cny"])
                if k in ("pending", "combined") and r["explored"] == "True":
                    assert int(r["pending_at_selected"]) == 0
    rows = []
    for i, rid in enumerate(bank):
        orig = bank[rid]
        row = {
            "index": i + 1,
            "task": rid,
            "workload": orig["workload"],
            "cohort": orig["cohort"],
            "family": data["current"][i]["family"],
            "fc_cny": D(orig["ali_fc_cost_cny"]),
            "oracle_cny": D(orig["oracle_cost_cny"]),
        }
        for k, runs in data.items():
            r = runs[i]
            assert r["family"] == row["family"]
            row.update(
                {
                    k + "_cny": D(r["cost_cny"]) + D(r["routing_model_cost_cny"]),
                    k + "_platform": r["selected_platform"],
                }
            )
        rows.append(row)
    v5.four.write_csv(OUTPUT / "paired-requests.csv", rows)
    comparison = []
    for k, run in data.items():
        changes = sum(r[k + "_platform"] != r["current_platform"] for r in rows)
        exploratory = [r for r in run if r["explored"] == "True"]
        total = sum(r[k + "_cny"] for r in rows)
        gaps = [r["current_cny"] - r[k + "_cny"] for r in rows]
        comparison.append(
            {
                "strategy": k,
                "total_cny": total,
                "saved_vs_current_cny": sum(gaps),
                "saving_pct": 100 * sum(gaps) / sum(r["current_cny"] for r in rows),
                "different_choices": changes,
                "explores": len(exploratory),
                "explore_gap_to_oracle": sum(
                    D(r["cost_cny"]) - D(bank[r["task"]]["oracle_cost_cny"])
                    for r in exploratory
                ),
                "oracle_hits": sum(r[k + "_cny"] == r["oracle_cny"] for r in rows),
                **recovery(gaps),
            }
        )
    v5.four.write_csv(OUTPUT / "comparison.csv", comparison)
    groups = []
    for field in ("workload", "cohort", "family"):
        buckets = defaultdict(list)
        for r in rows:
            buckets[r[field]].append(r)
        for name, members in sorted(buckets.items()):
            for k in STRATEGIES:
                for target in ("current", "fc"):
                    gaps = [r[target + "_cny"] - r[k + "_cny"] for r in members]
                    groups.append(
                        {
                            "grouping": field,
                            "name": name,
                            "workload": ",".join(
                                sorted({r["workload"] for r in members})
                            ),
                            "requests": len(members),
                            "strategy": k,
                            "against": target,
                            "cost_cny": sum(r[k + "_cny"] for r in members),
                            "saved_cny": sum(gaps),
                            **recovery(gaps),
                        }
                    )
    v5.four.write_csv(OUTPUT / "groups-payback.csv", groups)
    figure(rows)
    write_notes(comparison, stress_summary())
    sources = [
        v5.OUT / name
        for name in (
            "input-seal.json",
            "merged-measurements.csv",
            "arrival-plan.json",
            "requests.csv",
            "decisions.jsonl",
        )
    ]
    outputs = [
        OUTPUT / k / filename
        for k in STRATEGIES
        for filename in ("requests.csv", "decisions.jsonl", "completions.jsonl")
    ]
    outputs.extend(OUTPUT.glob("*.csv"))
    sources.extend(
        Path(__file__).parent / filename
        for filename in (
            "exploration_rules.py",
            "test_exploration_rules_v5.py",
            "stress_exploration_rules_v5.py",
            "report_exploration_rules_v5.py",
            "check_repricing_rules_v5.py",
        )
    )
    audit = {
        "requests_per_arm": len(rows),
        "independent_router_runs": len(STRATEGIES),
        "replicated_original_selections": len(rows),
        "strict_pending_exploration_violations": 0,
        "complete_cost_feedback_and_causal_training_verified": True,
        "stress_seeds": [9, 17, 31],
        "synthetic_price_change_seeds": list(range(30)),
        "sha256": {
            str(p.relative_to(v5.ROOT)): v5.digest(p) for p in sources + outputs
        },
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        "tested",
        len(rows),
        "requests per policy and",
        len({r["family"] for r in rows}),
        "families",
    )
    for item in comparison:
        print(item)


if __name__ == "__main__":
    report()
