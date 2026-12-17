"""Compare four fixed platforms, seeded uniform random routing and current Wabber."""

import argparse
import copy
import csv
import json
import math
import random
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from atsuite.provider_model import ProviderModel
from atsuite.routing import OnlineRouter
from atsuite.workload import WorkloadModel
from atsuite.workload.descriptor import fingerprint
from experiments.e3 import replay_codex_routing as codex
from experiments.e3.manifest import digest
from experiments.e3.replay_routing import ROOT, read_json, replay

PROVIDERS = ("ali_fc", "ali_agentrun", "aws_lambda", "aws_agentcore")
LABELS = {"ali_fc": "Aliyun FC", "ali_agentrun": "Aliyun AgentRun",
          "aws_lambda": "AWS Lambda", "aws_agentcore": "AWS AgentCore",
          "random": "Random (uniform)", "wabber": "Wabber"}
INITIAL = codex.PREVIOUS / "aws-deepseek-3008-20261110"
SUPPLEMENT = codex.PREVIOUS / "aws-deepseek-remaining-20261110"


def load_inputs(args: argparse.Namespace) -> tuple:
    """Keep measured environments separate, including both AWS accounts/memories."""
    plan, config, outcomes, context = codex.load_inputs(args)
    supplement = read_json(SUPPLEMENT / "selection.json")
    new_tasks = {r["task"] for r in supplement["rows"]}
    paths = [INITIAL / "deployments.json", SUPPLEMENT / "deployments.json"]
    aws_deployments = [read_json(p) for p in paths]
    context["source_sha256"].update({str(p): digest(p) for p in paths + [SUPPLEMENT / "selection.json"]})
    fx = read_json(SUPPLEMENT / "summary.json")["fx"]
    context["source_sha256"][str(SUPPLEMENT / "summary.json")] = digest(SUPPLEMENT / "summary.json")
    selected = {r["task"] for r in plan["requests"]}
    measured = {}
    for cloud in args.cloud:
        path = cloud.resolve() / "formal/priced-four-platform.json"
        context["source_sha256"][str(path)] = digest(path)
        for row in read_json(path)["records"]:
            if row["model"] != context["model"] or row["task"] not in selected:
                continue
            key = row["task"], row["provider"]
            if key in measured:
                raise ValueError("Duplicate four-platform outcome: " + str(key))
            measured[key] = row
    if set(measured) != {(t, p) for t in selected for p in PROVIDERS}:
        raise ValueError("Every selected trace needs all four measured outcomes")
    pools, eligible, fallbacks, platform_pool = {}, {}, {}, {}
    tariffs_path = ROOT / "experiments/exp1/configs/stage6-tariffs.json"
    tariffs = read_json(tariffs_path)
    context["source_sha256"][str(tariffs_path)] = digest(tariffs_path)
    for request in plan["requests"]:
        task, workload = request["task"], request["workload"]
        base = outcomes[task, "ali_fc"]
        eligible[task] = []
        for provider in PROVIDERS:
            record = measured[task, provider]
            cost = codex.validate_measurement(base, record)
            if provider.startswith("ali_"):
                deployment = config["native_elasticity"][provider][workload]
                assert cost == outcomes[task, provider]["cost"]
            else:
                deployment = aws_deployments[int(task in new_tasks)][workload + ":" + provider]
                if record["cost"]["fx"] != fx:
                    raise ValueError("AWS evidence uses inconsistent currency conversion")
            pool_key = provider + "__" + workload.lower() + "__" + fingerprint(deployment)[:12]
            card = copy.deepcopy(tariffs[provider])
            card["session_tail_s"] = 0
            if provider.startswith("ali_"):
                card["free_disk_gb"] = 10
            pools[pool_key] = {"provider": provider, "environment": fingerprint(deployment),
                "resources": {k: deployment[k] for k in ("cpu", "memory_mb", "disk_mb")},
                "instances": None, "sessions_per_instance": 1 if provider in {"ali_agentrun", "aws_agentcore"} else None,
                "invocations_per_instance": 1 if provider in {"ali_fc", "aws_lambda"} else None,
                "billing": card}
            eligible[task].append(pool_key)
            platform_pool[task, provider] = pool_key
            native_lines = record["cost"].get("native_lines", record["cost"]["lines"])
            native_cost = Decimal(str(record["cost"].get("total_usd", cost)))
            currency = "USD" if provider.startswith("aws_") else "CNY"
            if (not native_cost.is_finite() or native_cost < 0 or any(l["currency"] != currency for l in native_lines)
                    or not math.isclose(float(native_cost), sum(l["amount"] for l in native_lines), abs_tol=1e-12)):
                raise ValueError("Native feedback currency/total does not match its provider")
            outcome = {**record, "cost": cost, "cost_components": record["cost"]["lines"],
                "native_cost": native_cost, "native_currency": currency, "native_cost_components": native_lines,
                "cost_evidence": str((codex.RETAIL if workload == "Retail" else codex.PREVIOUS) / "formal/priced-four-platform.json")}
            outcomes[task, provider] = outcome
            outcomes[task, pool_key] = outcome
        fallbacks[task] = platform_pool[task, "ali_fc"]
    return plan, outcomes, context, pools, eligible, fallbacks, platform_pool, fx


def build_router(pools: dict, descriptors: dict, retrieval: dict, fx: dict) -> OnlineRouter:
    """Apply the current policy unchanged to the measured deployment pools."""
    policy = read_json(ROOT / "results/e3-two-arm/initial-final/config.json")["routing"]
    bounds = {key: {"timeout_s": 900, "currency": pool["billing"]["currency"],
        "tools": sorted({t for d in descriptors.values() for t in d["tools"]}),
        "evidence": "Matched successful native replay and explicit Session/snapshot release"}
        for key, pool in pools.items()}
    return OnlineRouter(WorkloadModel(retrieval_config=retrieval), ProviderModel(minimum_samples=3), pools,
        dict.fromkeys(pools, 64), default_pool=None, execution_bounds=bounds, fx=fx, enable_context_routing=True,
        **{k: copy.deepcopy(policy[k]) for k in ("cost_weight", "latency_weight", "exploration")})


def append_shuffled_pass(plan: dict, outcomes: dict, context: dict, eligible: dict,
                         fallback: dict, seed: int) -> dict:
    """Repeat the same tasks with new request IDs and an uninterrupted feedback clock."""
    original = plan["requests"]
    if len({r["arrival_id"] for r in original}) != len(original):
        raise ValueError("First pass requires unique arrival IDs")
    shuffled = list(original)
    random.Random(seed).shuffle(shuffled)
    duration = Decimal(str(plan["duration_ms"]))
    requests = [{**r, "pass_index": 1, "request_in_pass": i} for i, r in enumerate(original, 1)]
    for i, (request, slot) in enumerate(zip(shuffled, original), 1):
        source_id = request["arrival_id"]
        rid = "pass-2--" + source_id
        if rid in context["descriptors"]:
            raise ValueError("Repeated request ID conflicts with original input")
        requests.append({**request, "arrival_id": rid, "pass_index": 2, "request_in_pass": i,
            "relative_arrival_ms": str(duration + Decimal(str(slot["relative_arrival_ms"])))})
        context["descriptors"][rid] = copy.deepcopy(context["descriptors"][source_id])
        eligible[rid] = list(eligible[source_id])
        fallback[rid] = fallback[source_id]
        for key in [*PROVIDERS, *eligible[source_id]]:
            outcomes[rid, key] = outcomes[source_id, key]
    return {**plan, "requests": requests, "duration_ms": float(duration * 2),
            "passes": 2, "pass_boundary_request": len(original), "repeat_seed": seed,
            "second_pass_start_ms": str(duration), "feedback_reset_between_passes": False}


def compare(rows: list[dict], outcomes: dict, pools: dict, seed: int) -> tuple[list, dict, list]:
    """Use an independent seeded draw; never choose random arms by their cost."""
    rng = random.Random(seed)
    totals = dict.fromkeys(LABELS, Decimal(0))
    series, per_request = [], []
    choices = {s: Counter() for s in LABELS}
    workload_costs = {s: Counter() for s in LABELS}
    for row in rows:
        task, workload = row["arrival_id"], row["workload"]
        random_provider = rng.choice(PROVIDERS)
        actual_provider = pools[row["selected_provider"]]["provider"]
        costs = {p: outcomes[task, p]["cost"] for p in PROVIDERS}
        assert Decimal(row["cost_cny"]) == costs[actual_provider]
        costs.update(random=costs[random_provider], wabber=Decimal(row["cost_cny"]) + Decimal(row["routing_model_cost_cny"]))
        point = {"request_index": row["request_index"], "arrival_id": task,
                 "task": row.get("task", task), "workload": workload}
        point.update({k: row[k] for k in ("pass_index", "request_in_pass") if k in row})
        for strategy, cost in costs.items():
            totals[strategy] += cost
            workload_costs[strategy][workload] += cost
            choices[strategy][strategy if strategy in PROVIDERS else random_provider if strategy == "random" else actual_provider] += 1
            point[strategy + "_cny"] = str(totals[strategy])
        series.append(point)
        per_request.append({**row, "selected_pool": row["selected_provider"], "selected_platform": actual_provider,
                            "random_provider": random_provider, **{s + "_cost_cny": str(c) for s, c in costs.items()}})
    random_total = totals["random"]
    routing_complete = all(row.get("routing_cost_complete", True) for row in rows)
    table = [{"strategy": s, "label": LABELS[s], "requests": len(rows),
        **{w + "_cny": str(workload_costs[s][w]) for w in codex.WORKLOADS},
        "total_cny": str(totals[s]), "mean_request_cny": str(totals[s] / len(rows)),
        "cost_complete": routing_complete if s == "wabber" else True,
        "saving_vs_random_pct": float((1 - totals[s] / random_total) * 100)
            if random_total and (s != "wabber" or routing_complete) else None,
        "selected_providers": dict(choices[s])} for s in LABELS]
    return series, {"strategies": table, "random_seed": seed}, per_request


def verify(rows: list[dict], output: Path, eligible: dict) -> None:
    """Audit causal labels and retrieval history independently of final totals."""
    completed = {r["arrival_id"]: r["available_ns"] for line in (output / "completions.jsonl").read_text().splitlines()
                 if (r := json.loads(line))}
    decisions = [json.loads(line) for line in (output / "decisions.jsonl").read_text().splitlines()]
    assert len(rows) == len(completed) == len(decisions)
    for decision in decisions:
        assert decision["selected"] in eligible[decision["request_id"]]
        assert all(completed[rid] <= decision["decision_ns"] for rid in decision["history_ids"])
        assert all(completed[rid] <= decision["decision_ns"] for c in decision["candidates"] for rid in c["cost_training_ids"])
    for row in rows:
        assert row["success"]


def write_csv(path: Path, rows: list[dict]) -> None:
    """Keep decimal money values intact in machine-readable artifacts."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(output: Path, series: list, summary: dict, *, draw_table: bool = True) -> None:
    """Export the six cost curves and a publication-ready comparison table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = summary["strategies"]
    write_csv(output / "cumulative_cost.csv", series)
    if draw_table:
        write_csv(output / "comparison.csv", [{k: v for k, v in r.items() if k != "selected_providers"} for r in table])
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for strategy, label in LABELS.items():
        if strategy == "wabber" and not summary.get("retrieval_cost_complete", True):
            label += " (known cost)"
        values = [0] + [float(r[strategy + "_cny"]) for r in series]
        ax.plot(range(len(values)), values, label=f"{label}: {values[-1]:.4f}",
                linewidth=2.5 if strategy == "wabber" else 1.7, linestyle="--" if strategy == "random" else "-")
    ax.set(xlabel="Request arrival order", ylabel="Cumulative cost (CNY)", xlim=(0, len(series)), ylim=(0, None))
    if summary.get("passes", 1) == 2:
        ax.axvline(summary["pass_boundary_request"], color="0.45", linestyle=":", linewidth=1.2)
        for x, label in [(.25, "Pass 1: original order"), (.75, "Pass 2: shuffled order; history retained")]:
            ax.text(x, 1.02, label, transform=ax.transAxes, ha="center", fontsize=9)
    ax.grid(alpha=.2)
    if not summary.get("retrieval_cost_complete", True):
        fig.supxlabel("Retrieval accounting incomplete for one or more requests; known costs shown", fontsize=8)
    ax.legend(frameon=False, fontsize=9)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / ("cumulative_cost." + suffix), dpi=220)
    plt.close(fig)
    svg = (output / "cumulative_cost.svg").read_text()
    if not draw_table:
        (output / "comparison.html").write_text('<!doctype html><html><head><meta charset="utf-8">'
            '<style>body{margin:0}svg{width:100%;height:auto}</style></head><body>' + svg[svg.index("<svg"):] + '</body></html>')
        (output / "REPORT.md").write_text("\n".join(summary["limits"]) + "\n")
        return
    headers = ["Strategy", "Filesystem", "Retail", "Scientific", "Total CNY", "Saving vs Random"]
    cells = [[r["label"], *[f"{Decimal(r[w + '_cny']):.6f}" for w in codex.WORKLOADS],
              f"{Decimal(r['total_cny']):.6f}", f"{r['saving_vs_random_pct']:.2f}%" if r['saving_vs_random_pct'] is not None else "N/A"] for r in table]
    fig, ax = plt.subplots(figsize=(13, 2.9), layout="constrained")
    ax.axis("off")
    chart = ax.table(cellText=cells, colLabels=headers, loc="center", cellLoc="center", colWidths=[.2, .15, .15, .15, .15, .2])
    chart.auto_set_font_size(False)
    chart.set_fontsize(10)
    chart.scale(1, 1.8)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / ("comparison_table." + suffix), dpi=220, bbox_inches="tight")
    plt.close(fig)
    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md.extend("| " + " | ".join(r) + " |" for r in cells)
    (output / "REPORT.md").write_text("\n".join(md) + "\n\n" + "\n".join(summary["limits"]) + "\n")
    svg = (output / "cumulative_cost.svg").read_text()
    table_svg = (output / "comparison_table.svg").read_text()
    (output / "comparison.html").write_text('<!doctype html><html><head><meta charset="utf-8"><style>svg{width:100%;height:auto}</style></head><body>'
        + svg[svg.index("<svg"):] + table_svg[table_svg.index("<svg"):] + '</body></html>')


def main() -> None:
    """Run local policy replay with frozen cloud measurements and current retrieval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / ("e3-four-platform-routing-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")))
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--random-seed", type=int, default=9)
    parser.add_argument("--feedback-mode", choices=["measured", "rounds"], default="measured")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeat-seed", type=int, help="Append one shuffled pass, retaining history and giving each arrival a new ID")
    parser.add_argument("--no-table", action="store_true", help="Only draw cumulative curves; omit table artifacts")
    parser.add_argument("--validate-only", action="store_true")
    custom = parser.parse_args()
    argv = ["--model", custom.model, "--seed", str(custom.seed), "--output", str(custom.output), "--feedback-mode", custom.feedback_mode]
    if custom.limit is not None:
        argv.extend(["--limit", str(custom.limit)])
    args = codex.parse_args(argv)
    load_dotenv(ROOT / ".env")
    plan, outcomes, context, pools, eligible, fallback, platform_pool, fx = load_inputs(args)
    if custom.repeat_seed is not None:
        plan = append_shuffled_pass(plan, outcomes, context, eligible, fallback, custom.repeat_seed)
    retrieval = read_json(args.retrieval)
    if retrieval["currency"] != "CNY":
        raise ValueError("Retrieval cost must be in the comparison currency CNY")
    sources = [Path(__file__), ROOT / "experiments/e3/replay_routing.py", Path(codex.__file__), args.retrieval,
               ROOT / "results/e3-two-arm/initial-final/config.json"]
    for folder in ("routing", "workload", "provider_model"):
        sources.extend((ROOT / "atsuite" / folder).glob("*.py"))
    seal = {**context["source_sha256"], **{str(p): digest(p) for p in sources}}
    if custom.validate_only:
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        router = build_router(pools, context["descriptors"], retrieval, fx)
        assert not router.workload.samples and not router.provider.samples
        started = time.perf_counter()
        rows = replay(plan, context["descriptors"], outcomes, router, lambda r: context["traces"][r["task"]],
            args.output, feedback_mode=args.feedback_mode, providers=tuple(pools), eligible_pools=eligible, fallback_pools=fallback)
        assert len(rows) == len(router.completed) == len(plan["requests"]) and not router.active
        verify(rows, args.output, eligible)
        series, summary, per_request = compare(rows, outcomes, pools, custom.random_seed)
        write_csv(args.output / "requests.csv", per_request)
        summary.update(model=context["model"], datasets=context["datasets"], requests=len(rows),
            arrival_seed=args.seed, feedback_mode=args.feedback_mode, initial_history=0,
            unique_tasks=len({r["task"] for r in per_request}), measured_pairs=len({r["task"] for r in per_request}) * 4,
            measurement_lookups=len(rows) * 4, passes=plan.get("passes", 1),
            repeat_seed=custom.repeat_seed, pass_boundary_request=plan.get("pass_boundary_request"),
            feedback_reset_between_passes=False,
            policy={"cost_weight": router.cost_weight, "latency_weight": router.latency_weight, "exploration": router.exploration.config},
            retrieval_cost_cny=rows[-1]["cumulative_routing_model_cost_cny"],
            retrieval_cost_complete=all(r["routing_cost_complete"] for r in rows),
            retrieval_errors=dict(Counter(r["retrieval_error"] for r in rows if r["retrieval_error"])),
            elapsed_local_s=time.perf_counter() - started, cloud_tool_invocations=0, task_model_calls=0, fx=fx,
            limits=["Local policy replay of measured costs/latencies; no new dynamic cloud execution or invoice verification.",
                "Same seeded arrival order and measured-delay feedback; only completed selected-arm labels enter Wabber.",
                "Uniform random draws once per request over four providers; the displayed random run uses a fixed seed.",
                "AWS has two measured account/configuration cohorts: 179 Lambda tasks at 3008 MB and 24 at 6144 MB; AgentCore resources remain unknown/managed.",
                "Each arrival admits its four measured deployment pools only; no unmeasured configuration is priced.",
                "Provider feedback retains native USD/CNY; routing objectives and plots convert via the archived FX reference.",
                "Logs' delivery delay is not simulated. Excludes task LLM APIs, shared Aliyun idle/minimum fees, network, logs and registry; retrieval is charged at configured rates."])
        summary["pass_summaries"] = {str(p): {"requests": len(group := [r for r in per_request if r.get("pass_index", 1) == p]),
            "costs_cny": {s: str(sum((Decimal(r[s + "_cost_cny"]) for r in group), Decimal(0))) for s in LABELS},
            "selected_providers": dict(Counter(r["selected_platform"] for r in group)),
            "history_samples_at_first_arrival": group[0]["history_samples"]}
            for p in range(1, summary["passes"] + 1)}
        (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        report(args.output, series, summary, draw_table=not custom.no_table)
    for name, value in [("plan.json", plan), ("pools.json", pools), ("contexts.json", context["descriptors"]),
                        ("eligible-pools.json", eligible), ("source-seal.json", seal)]:
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "validated_only": custom.validate_only,
        "requests": len(plan["requests"]), "pools": len(pools)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
