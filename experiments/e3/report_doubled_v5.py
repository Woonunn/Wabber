"""Audit and score a paired, globally shuffled 1,484-arrival Wabber replay."""

import argparse
import json
import random
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.combined_v5_report import draw
from experiments.e3.replay_doubled_v5 import OUT, STRATEGIES
from experiments.e3.report_exploration_rules_v5 import figure, recovery

D = Decimal


def repeat_figure(folder, comparison):
    """Compare the same 742 tasks on their first and second appearances."""
    from matplotlib import pyplot as plt

    dynamic = [r for r in comparison if r["strategy"] in STRATEGIES]
    names = [
        "Previous Wabber",
        "Wabber (payback)",
        "2  Wait for feedback",
        "3  Retry",
        "All three",
    ]
    fig, axis = plt.subplots(figsize=(9, 4.4), layout="constrained")
    for offset, field, label, color in [
        (-0.19, "first_cny", "First appearance", "#506d86"),
        (0.19, "second_cny", "Second appearance", "#b32c41"),
    ]:
        bars = axis.bar(
            [i + offset for i in range(len(names))],
            [float(r[field]) for r in dynamic],
            width=0.36,
            label=label,
            color=color,
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set(
        xticks=range(len(names)),
        xticklabels=names,
        ylabel="Total cost of 742 requests (CNY)",
        title="Same tasks, first and second appearances in one shuffled stream",
    )
    axis.margins(y=0.2)
    axis.legend(frameon=False, loc="upper right", ncols=2)
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "repeat-costs.png", dpi=180)
    plt.close(fig)


def report(folder=OUT):
    plan = v5.read_json(folder / "arrival-plan.json")
    schedule = plan["requests"]
    counts = Counter(r["task"] for r in schedule)
    assert len(counts) == 742 and set(counts.values()) == {2} and len(schedule) == 1484
    assert len({r["arrival_id"] for r in schedule}) == len(schedule)
    shuffled = sorted(counts) * 2
    random.Random(plan["seed"]).shuffle(shuffled)
    assert shuffled == [r["task"] for r in schedule]
    archive = {r["task"]: r for r in v5.table(v5.OUT / "merged-measurements.csv")}
    overhead = {
        r["task"]: float(r["routing_latency_s"])
        for r in v5.table(v5.OUT / "requests.csv")
    }
    rng = random.Random(v5.SEED)
    rows = []
    seen = Counter()
    for i, r in enumerate(schedule, 1):
        task = r["task"]
        seen[task] += 1
        assert seen[task] == r["occurrence"]
        source = archive[task]
        prices = {k: D(source[k + "_cny"]) for k in v5.four.PROVIDERS}
        rand = rng.choice(v5.four.PROVIDERS)
        rows.append(
            {
                "index": i,
                "arrival_id": r["arrival_id"],
                "task": task,
                "occurrence": seen[task],
                "relative_arrival_ms": r["relative_arrival_ms"],
                "cohort": source["cohort"],
                "workload": r["workload"],
                "trace_sha256": source["trace_sha256"],
                **{k + "_cny": v for k, v in prices.items()},
                "random_platform": rand,
                "random_cny": prices[rand],
                "oracle_cny": min(prices.values()),
            }
        )
    checks = {}
    for name in STRATEGIES:
        measured = v5.table(folder / name / "requests.csv")
        with (folder / name / "completions.jsonl").open() as f:
            done = {r["arrival_id"]: r for l in f if (r := json.loads(l))}
        prior = {}
        training = 0
        with (folder / name / "decisions.jsonl").open() as f:
            for decision, r, row in zip(
                map(json.loads, f), measured, rows, strict=True
            ):
                rid = row["arrival_id"]
                assert (
                    rid == r["arrival_id"] == decision["request_id"]
                    and row["task"] == r["task"]
                )
                key = r["selected_provider"]
                platform = r["selected_platform"]
                assert (
                    done[rid]["provider"] == key == decision["selected"]
                    and done[rid]["success"]
                )
                assert (
                    r["success"] == "True"
                    and r["routing_cost_complete"] == "True"
                    and not r["retrieval_error"]
                )
                assert r["selected_provider"].startswith(platform + "__")
                assert (
                    D(r["cost_cny"])
                    == D(done[rid]["cost_cny"])
                    == row[platform + "_cny"]
                )
                stamp = decision["decision_ns"]
                assert stamp == 1_000_000_000 + int(
                    D(row["relative_arrival_ms"]) * 1_000_000
                )
                route = overhead[row["task"]]
                exec_time = float(archive[row["task"]][platform + "_latency_s"])
                assert route == float(r["routing_latency_s"]) and exec_time == float(
                    r["selected_measured_latency_s"]
                )
                assert (
                    done[rid]["available_ns"]
                    == stamp + max(1, round((route + exec_time) * 1e9)) + 1
                )
                assert all(
                    done[k]["available_ns"] < stamp for k in decision["history_ids"]
                )
                assert all(
                    done[k]["available_ns"] < stamp and done[k]["provider"] == c["key"]
                    for c in decision["candidates"]
                    for k in c["cost_training_ids"]
                )
                training += sum(
                    len(c["cost_training_ids"]) for c in decision["candidates"]
                )
                prev = prior.get(row["task"])
                visible = prev is not None and done[prev]["available_ns"] < stamp
                in_training = prev is not None and any(
                    prev in c["cost_training_ids"] for c in decision["candidates"]
                )
                if in_training:
                    assert visible
                if name in ("pending", "combined") and r["explored"] == "True":
                    assert int(r["pending_at_selected"]) == 0
                row.update(
                    {
                        name + "_platform": platform,
                        name + "_cny": D(r["cost_cny"])
                        + D(r["routing_model_cost_cny"]),
                        name + "_explored": r["explored"] == "True",
                        name + "_previous_feedback_ready": visible,
                        name + "_previous_in_training": in_training,
                    }
                )
                prior[row["task"]] = rid
        assert len(done) == 1484 and len(prior) == 742
        checks[name] = training
    keys = (*STRATEGIES, *v5.four.PROVIDERS, "random", "oracle")
    comparison = []
    for name in keys:
        c = name + "_cny"
        total = sum(r[c] for r in rows)
        cost = [sum(r[c] for r in rows if r["occurrence"] == j) for j in (1, 2)]
        assert sum(cost) == total
        first = {r["task"]: r[c] for r in rows if r["occurrence"] == 1}
        paired = [first[r["task"]] - r[c] for r in rows if r["occurrence"] == 2]
        assert sum(paired) == cost[0] - cost[1]
        gaps = [r["current_cny"] - r[c] for r in rows]
        comparison.append(
            {
                "strategy": name,
                "total_cny": total,
                "first_cny": cost[0],
                "second_cny": cost[1],
                "second_saving_fraction": 1 - cost[1] / cost[0],
                "second_cheaper_tasks": sum(v > 0 for v in paired),
                "second_equal_tasks": sum(v == 0 for v in paired),
                "second_costlier_tasks": sum(v < 0 for v in paired),
                "saved_vs_current_cny": sum(gaps),
                "first_saved_vs_current_cny": sum(
                    r["current_cny"] - r[c] for r in rows if r["occurrence"] == 1
                ),
                "second_saved_vs_current_cny": sum(
                    r["current_cny"] - r[c] for r in rows if r["occurrence"] == 2
                ),
                "first_explorations": sum(
                    r[name + "_explored"] for r in rows if r["occurrence"] == 1
                )
                if name in STRATEGIES
                else None,
                "second_explorations": sum(
                    r[name + "_explored"] for r in rows if r["occurrence"] == 2
                )
                if name in STRATEGIES
                else None,
                "oracle_hits": sum(r[c] == r["oracle_cny"] for r in rows),
                "first_oracle_hits": sum(
                    r[c] == r["oracle_cny"] for r in rows if r["occurrence"] == 1
                ),
                "second_oracle_hits": sum(
                    r[c] == r["oracle_cny"] for r in rows if r["occurrence"] == 2
                ),
                "explorations": sum(r[name + "_explored"] for r in rows)
                if name in STRATEGIES
                else None,
                "prior_bill_available": sum(
                    r[name + "_previous_feedback_ready"] for r in rows
                )
                if name in STRATEGIES
                else None,
                "prior_bill_in_candidate_training": sum(
                    r[name + "_previous_in_training"] for r in rows
                )
                if name in STRATEGIES
                else None,
                **recovery(gaps),
            }
        )
    groups = []
    for field in ("workload", "cohort"):
        members = defaultdict(list)
        for r in rows:
            members[r[field]].append(r)
        for group, items in sorted(members.items()):
            for name in STRATEGIES:
                groups.append(
                    {
                        "grouping": field,
                        "name": group,
                        "strategy": name,
                        "arrivals": len(items),
                        "first_cny": sum(
                            r[name + "_cny"] for r in items if r["occurrence"] == 1
                        ),
                        "second_cny": sum(
                            r[name + "_cny"] for r in items if r["occurrence"] == 2
                        ),
                        "saved_vs_current_cny": sum(
                            r["current_cny"] - r[name + "_cny"] for r in items
                        ),
                    }
                )
    v5.four.write_csv(folder / "comparison.csv", comparison)
    v5.four.write_csv(folder / "paired-requests.csv", rows)
    v5.four.write_csv(folder / "groups.csv", groups)
    first_rows = {r["task"]: r for r in rows if r["occurrence"] == 1}
    pairs = []
    for second in rows:
        if second["occurrence"] != 2:
            continue
        first = first_rows[second["task"]]
        pair = {
            "task": second["task"],
            "workload": second["workload"],
            "first_index": first["index"],
            "second_index": second["index"],
            "gap_s": (
                D(second["relative_arrival_ms"]) - D(first["relative_arrival_ms"])
            )
            / 1000,
        }
        for k in STRATEGIES:
            pair.update(
                {
                    k + "_first_platform": first[k + "_platform"],
                    k + "_second_platform": second[k + "_platform"],
                    k + "_first_cny": first[k + "_cny"],
                    k + "_second_cny": second[k + "_cny"],
                    k + "_saved_cny": first[k + "_cny"] - second[k + "_cny"],
                    k + "_first_feedback_ready": second[k + "_previous_feedback_ready"],
                }
            )
        pairs.append(pair)
    assert len(pairs) == 742
    v5.four.write_csv(folder / "task-pairs.csv", pairs)
    repeat_figure(folder, comparison)
    figure(rows, folder, promoted_payback=True)
    cumulative = dict.fromkeys(keys, D(0))
    series = []
    for row in rows:
        for k in keys:
            cumulative[k] += row[k + "_cny"]
        series.append(
            {
                "index": row["index"],
                "arrival_id": row["arrival_id"],
                **{k + "_cny": v for k, v in cumulative.items()},
                "wabber_cny": cumulative["payback"],
            }
        )
    v5.four.write_csv(folder / "cumulative_cost.csv", series)
    draw(folder, series)
    files = [
        "arrival-plan.json",
        "paired-requests.csv",
        "comparison.csv",
        "groups.csv",
        "task-pairs.csv",
        "cumulative_cost.csv",
    ]
    files.extend(
        f"{name}/{f}"
        for name in STRATEGIES
        for f in ("requests.csv", "decisions.jsonl", "completions.jsonl")
    )
    if (folder / "executed-source/local-cache-runner.py").is_file():
        files.append("executed-source/local-cache-runner.py")
    audit = {
        "arrivals": 1484,
        "distinct_tasks": len(counts),
        "copies_per_task": 2,
        "median_arrival_gap_s": str(median(r["gap_s"] for r in pairs)),
        "pairs_more_than_one_hour_apart": sum(r["gap_s"] > 3600 for r in pairs),
        "seed": plan["seed"],
        "first_half_repeats": sum(r["occurrence"] == 2 for r in rows[:742]),
        "causal_cost_training_ids_checked": checks,
        "source_matrix_sha256": v5.digest(v5.OUT / "merged-measurements.csv"),
        "base_input_seal_sha256": v5.digest(v5.OUT / "input-seal.json"),
        "retrieval_config_sha256": v5.digest(v5.RETRIEVAL),
        "experiment_sources": {
            name: v5.digest(v5.ROOT / "experiments/e3" / name)
            for name in (
                "replay_doubled_v5.py",
                "report_doubled_v5.py",
                "test_exploration_rules_v5.py",
                "exploration_rules.py",
                "replay_routing.py",
                "replay_combined_v5.py",
            )
        },
        "sha256": {f: v5.digest(folder / f) for f in files},
    }
    existing = folder / "audit.json"
    if existing.exists():
        archived = json.loads(existing.read_text())
        raw = [
            f"{k}/{f}"
            for k in STRATEGIES
            for f in ("requests.csv", "decisions.jsonl", "completions.jsonl")
        ]
        if all(archived["sha256"].get(f) == audit["sha256"][f] for f in raw):
            audit["experiment_sources"] = archived["experiment_sources"]
    audit["wabber_plotted_arm"] = "payback"
    audit["report_source_sha256"] = v5.digest(Path(__file__))
    (folder / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    labels = {
        "current": "旧版 Wabber",
        "payback": "Wabber（首探前算回本）",
        "pending": "② 等同类反馈",
        "retry": "③ 择期复试",
        "combined": "三条一起",
        "ali_fc": "固定阿里 FC",
        "ali_agentrun": "固定阿里 AgentRun",
        "aws_lambda": "固定 AWS Lambda",
        "aws_agentcore": "固定 AWS AgentCore",
        "random": "均匀随机",
        "oracle": "逐题最低价",
    }
    lines = [
        "# 每题出现两次的 Wabber 回放",
        "",
        (
            "742 道独立题，各复制一次，统一用种子 9 打乱。五种动态策略分别从空历史开始，连续学习。"
            "首次和再次按同一道题的到达先后统计，两栏各 742 笔。金额单位为元。"
        ),
        "",
        "| 策略 | 首次出现 | 再次出现 | 总费用 | 比旧版 Wabber 省 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in comparison:
        lines.append(
            f"| {labels[r['strategy']]} | {r['first_cny']:.4f} | {r['second_cny']:.4f} | {r['total_cny']:.4f} | {r['saved_vs_current_cny']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "![首次与再次遇到同一批题](repeat-costs.png)",
            "[探索规则累计费用](cost-comparison.png)",
            "[Wabber 与四个固定平台、随机选择及理论最低价的累计费用](cumulative_cost.png)",
            "",
            (
                "每次到达使用独立请求 ID。保持历史到达间隔与负载强度。"
                "每道题两次使用同一条 trace、同一平台的既有实测费用和耗时。每组只在所选平台执行完成后学习它的结果。"
                "沿用 742 题实验的逐题路由耗时、汇率、计价和探索参数。阿里 AgentRun 沿用 FC 独占 MCP Session 配置。"
            ),
            "",
            (
                "第二次到达时可能已有相同题及其他相似题的反馈。两次的费用差反映这条重复流中历史积累的综合效果。"
                "逐题明细标明上一次账单是否及时返回，以及是否进入本次任一候选平台的费用训练样本。"
            ),
            "",
            "复跑入口为 `python -m experiments.e3.replay_doubled_v5 策略名 --output 新目录`。五个策略名为 current、payback、pending、retry、combined。核验与绘图使用 `python -m experiments.e3.report_doubled_v5 --output 该目录`。",
            "",
            "[两次平台及费用并排查看](task-pairs.csv) · [逐请求费用与反馈](paired-requests.csv) · [分任务类型](groups.csv) · [对照表](comparison.csv) · [到达顺序](arrival-plan.json) · [核验记录](audit.json)",
        ]
    )
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    for result in report(parser.parse_args().output):
        print(result)
