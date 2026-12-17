"""Replay recorded Codex traces with the current router and compare fixed providers.

Run from the repository root with python -m experiments.e3.replay_codex_routing --help.
Only context retrieval makes network calls; tool execution and prices use sealed evidence.
"""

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

from atsuite.workload.context import describe_request
from atsuite.workload.descriptor import compatibility_key, fingerprint
from atsuite.workload.profile import extract_profile
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows, local_path
from experiments.e3.replay_routing import PROVIDERS, ROOT, build_router, read_json, replay

PREVIOUS = ROOT / "results/e3-codex-cloud-success-20261109"
RETAIL = ROOT / "results/e3-codex-cloud-retail-new-20261109"
WORKLOADS = ("Filesystem", "Retail", "ScientificComputation")
BASELINES = {
    "ali_fc": ("fc_cost_cny", "cumulative_fc_cost_cny", "Fixed FC"),
    "ali_agentrun": ("agentrun_cost_cny", "cumulative_agentrun_cost_cny", "Fixed MCP Session"),
}


def canonical_trace(outcome: dict) -> dict:
    """Recover logical demand from sealed ATG spans, without inventing CPU usage."""
    graph = read_json(Path(outcome["directory"]) / "trace.atg.json")
    nodes = {str(n["id"]): n for n in graph["nodes"]}
    parents = {key: [] for key in nodes}
    for key, node in nodes.items():
        for edge in node["edge_to"]:
            parents[str(edge["id"])].append(key)

    def dependencies(key: str) -> list[str]:
        result = set()
        for parent in parents[key]:
            if nodes[parent]["type"] in {"tool_use", "llm"}:
                result.add(parent)
            else:
                result.update(dependencies(parent))
        return sorted(result)

    spans = []
    for key, node in nodes.items():
        if node["type"] not in {"tool_use", "llm"}:
            continue
        metadata = copy.deepcopy(node["metadata"])
        if node["type"] == "tool_use":
            assert metadata["logical_state"]["complete"]
            metadata["state_accesses"] = metadata["logical_state"]["accesses"]
        spans.append({"id": key, "kind": "tool" if node["type"] == "tool_use" else "llm",
            "name": node["name"], "dependencies": dependencies(key),
            "start_ns": metadata["source_started_ns"], "end_ns": metadata["source_ended_ns"],
            "duration_s": node["time"] / 1000,
            "status": "error" if metadata.get("captured_error") else "ok", "metadata": metadata})
    start, end = min(s["start_ns"] for s in spans), max(s["end_ns"] for s in spans)
    harness = outcome.get("harness", "codex")
    spans.append({"id": "session", "kind": "session", "name": harness,
                  "start_ns": start, "end_ns": end, "duration_s": (end - start) / 1e9,
                  "status": "ok", "metadata": {}})
    trace = {"schema_version": 1, "request_id": outcome["task"], "session_id": outcome["task"],
             "source": f"sealed_{harness}_atg_logical_demand; matched_native_cost_and_latency", "spans": spans}
    profile = extract_profile(trace)
    assert profile["status"] == "success"
    assert math.isclose(profile["metrics"]["llm_idle_s"], outcome["D_llm_s"], abs_tol=1e-8)
    assert profile["metrics"]["state_bytes"] == outcome["S_read_bytes"] + outcome["S_write_bytes"]
    assert sum(profile["workflow"]["tool_calls"].values()) == outcome["tool_calls"]
    return trace


def select_rows(catalog_path: Path, model: str | None, datasets: list[str] | None,
                workloads: list[str], seed: int, limit: int | None) -> tuple[list, list, dict, str]:
    """Select recorded model executions; never relabel traces to another model."""
    catalog = read_json(catalog_path)
    model = model or catalog["active_model"]
    if datasets is None and model == catalog.get("active_model"):
        datasets = [catalog["active_dataset"]]
    rows, excluded, evidence = [], [], {}
    for dataset in datasets or [None]:
        selected, omitted, files = load_rows(catalog_path, "codex", model, dataset)
        rows.extend(r for r in selected if r["workload"] in workloads)
        excluded.extend(r for r in omitted if r["workload"] in workloads)
        evidence.update(files)
    if not rows:
        raise ValueError(f"No eligible traces for model {model!r} and workloads {workloads}")
    if len({r["task"] for r in rows}) != len(rows):
        raise ValueError("Selected datasets contain duplicate task IDs; choose non-overlapping datasets")
    rows.sort(key=lambda row: row["task"])
    random.Random(seed).shuffle(rows)
    return rows[:limit], excluded, evidence, model


def validate_measurement(row: dict, measured: dict) -> Decimal:
    """Reject incomplete, mismatched or unpriced native outcomes before routing."""
    cost = measured["cost"]
    if (measured["model"], measured["task"], measured["workload"]) != (row["model"], row["task"], row["workload"]):
        raise ValueError("Native outcome belongs to a different model/task/workload")
    if measured["success"] is not True or measured["skip_waits"] is not False or cost["missing"]:
        raise ValueError(f"Incomplete native outcome: {row['task']}/{measured['provider']}")
    amount = Decimal(str(cost["total_cny"]))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Native cost must be finite and nonnegative")
    lines = [Decimal(str(line["amount"])) for line in cost["lines"]]
    if (not lines or any(line["currency"] != "CNY" for line in cost["lines"])
            or any(not value.is_finite() or value < 0 for value in lines)
            or not math.isclose(float(sum(lines)), float(amount), rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError("Native cost lines must completely account for the CNY total")
    if not math.isfinite(measured["latency_s"]) or measured["latency_s"] < 0:
        raise ValueError("Native latency must be finite and nonnegative")
    if (measured["tool_calls"] != row["tool_calls"]
            or not math.isclose(measured["D_llm_s"], row["D_llm_s"], abs_tol=1e-8)
            or (measured["S_read_bytes"], measured["S_write_bytes"]) != (row["S_read_bytes"], row["S_write_bytes"])):
        raise ValueError(f"Native outcome uses different trace measurements: {row['task']}")
    if digest(Path(measured["directory"]) / "trace.atg.json") != digest(Path(row["directory"]) / "trace.atg.json"):
        raise ValueError(f"Native outcome uses a different ATG: {row['task']}")
    return amount


def load_inputs(args: argparse.Namespace) -> tuple[dict, dict, dict, dict]:
    """Join selected traces to exact native outcomes; missing pairs fail closed."""
    rows, excluded, evidence, model = select_rows(
        args.catalog, args.model, args.datasets, args.workloads, args.seed, args.limit)
    selected_ids = {row["task"] for row in rows}
    cloud_rows, deployments = {}, {}
    for cloud in args.cloud:
        cloud = cloud.resolve()
        path = cloud / "formal/priced.json"
        evidence[str(path)] = digest(path)
        evidence[str(cloud / "deployments.json")] = digest(cloud / "deployments.json")
        deployments[cloud] = read_json(cloud / "deployments.json")
        for record in read_json(path)["records"]:
            if record["model"] != model or record["task"] not in selected_ids or record["provider"] not in PROVIDERS:
                continue
            key = (record["task"], record["provider"])
            if key in cloud_rows:
                raise ValueError(f"Duplicate native outcome for {key}; select one evidence cohort with --cloud")
            cloud_rows[key] = (record, cloud)
    missing = sorted((task, provider) for task in selected_ids for provider in PROVIDERS
                     if (task, provider) not in cloud_rows)
    if missing:
        raise ValueError(f"Missing {len(missing)} native outcomes; first: {missing[0]}. Supply matching --cloud evidence.")

    descriptors, outcomes, traces, native = {}, {}, {}, {p: {} for p in PROVIDERS}
    source_plans = {}
    for row in rows:
        task_id, workload = row["task"], row["workload"]
        collection = local_path(args.catalog.parent, row["run"]).parent
        manifest = read_json(collection / "manifest.json")
        raw = collection / manifest.get("raw_directory", "raw")
        if not raw.exists() and manifest.get("raw_capture_archive"):
            raw = Path(manifest["raw_capture_archive"])
            if not raw.is_absolute():
                raw = collection / raw
        source = raw / "formal" / task_id
        public = read_json(source / "public-task.json")["tasks"][0]
        source_plan_path = source.resolve().parents[1] / "plan.json"
        if source_plan_path not in source_plans:
            plan = read_json(source_plan_path)
            source_plans[source_plan_path] = (plan, {t["id"]: t for t in plan["tasks"]})
            evidence[str(source_plan_path)] = digest(source_plan_path)
        source_plan, tasks = source_plans[source_plan_path]
        evidence[str(source / "public-task.json")] = digest(source / "public-task.json")
        task = tasks[task_id]
        identity = {}
        for provider in PROVIDERS:
            measured, cloud = cloud_rows[(task_id, provider)]
            amount = validate_measurement(row, measured)
            deployment = deployments[cloud][workload + ":" + provider]
            if workload in native[provider] and native[provider][workload] != deployment:
                raise ValueError("One workload/provider must use one frozen execution environment")
            native[provider][workload] = deployment
            identity[provider] = deployment["image_id"]
            outcomes[(task_id, provider)] = {**row, "success": True, "latency_s": measured["latency_s"],
                "cost": amount, "cost_components": measured["cost"]["lines"],
                "cost_evidence": str(cloud / "formal/priced.json")}
        tools = [{"name": d["name"], "definition": d,
                  "implementation": {"id": workload, "revision": fingerprint(identity)}}
                 for d in public["tool_definitions"]]
        harness = {k: v for k, v in source_plan["files"].items()
                   if Path(k).name in {"codex_capture.py", "codex_gpt_oss.py", "codex_bailian_capture.py"}}
        if not harness:
            raise ValueError(f"No pinned Codex harness identity in {source_plan_path}")
        files = []
        if workload == "Filesystem":
            folder = Path(row["directory"]) / "inputs"
            files = [{"name": str(p.relative_to(folder)), "bytes": p.stat().st_size}
                     for p in sorted(folder.rglob("*")) if p.is_file()]
        elif workload == "ScientificComputation":
            files = task["definition"]["readiness"]["inputs"]["files"]
        public = {**public, "prompt": task.get("prompt", public["prompt"]),
                  "readiness": {"inputs": {"files": files}}}
        agent = {"model": {"name": source_plan["model"], **source_plan["model_settings"]},
                 "prediction_identity": {"tools": tools, "harness": {"id": "codex", "revision": fingerprint(harness)}}}
        descriptors[task_id] = describe_request(public, agent, workload, planning_mode="replay")
        if compatibility_key(descriptors[task_id]) is None:
            raise ValueError(f"Arrival lacks an auditable tool/harness identity: {task_id}")
        traces[task_id] = canonical_trace(outcomes[(task_id, PROVIDERS[0])])
    arrivals = read_json(args.arrivals)
    evidence[str(args.arrivals)] = digest(args.arrivals)
    if len(rows) > len(arrivals["requests"]):
        raise ValueError(f"Need {len(rows)} arrival slots; --arrivals only contains {len(arrivals['requests'])}")
    requests = [{"arrival_id": row["task"], "task": row["task"], "workload": row["workload"],
                 "relative_arrival_ms": slot["relative_arrival_ms"], "source_arrival_id": slot["arrival_id"]}
                for row, slot in zip(rows, arrivals["requests"])]
    if (not math.isfinite(float(arrivals["duration_ms"])) or float(arrivals["duration_ms"]) <= 0
            or any(not math.isfinite(float(r["relative_arrival_ms"])) or float(r["relative_arrival_ms"]) < 0
                   or float(r["relative_arrival_ms"]) > float(arrivals["duration_ms"]) for r in requests)
            or [Decimal(str(r["relative_arrival_ms"])) for r in requests]
            != sorted(Decimal(str(r["relative_arrival_ms"])) for r in requests)):
        raise ValueError("Arrival slots must be ordered, finite and within a positive duration")
    for provider in PROVIDERS:
        native[provider]["e3"] = next(iter(native[provider].values()))
    datasets = sorted({read_json(local_path(args.catalog.parent, row["run"]))["dataset"] for row in rows})
    return {"requests": requests, "duration_ms": arrivals["duration_ms"]}, {"native_elasticity": native}, outcomes, {
        "descriptors": descriptors, "traces": traces, "source_sha256": evidence,
        "model": model, "datasets": datasets, "excluded": excluded}


def summarize(rows: list[dict], baselines: list[str]) -> dict:
    """Sum monetary values with Decimal, including retrieval once per request."""
    tool_cost = sum((Decimal(row["cost_cny"]) for row in rows), Decimal(0))
    retrieval_cost = sum((Decimal(row["routing_model_cost_cny"]) for row in rows), Decimal(0))
    total = tool_cost + retrieval_cost
    complete = all(row["routing_cost_complete"] for row in rows)
    comparisons = {}
    for provider in baselines:
        baseline = sum((Decimal(row[BASELINES[provider][0]]) for row in rows), Decimal(0))
        comparisons[provider] = {"cost_cny": str(baseline),
            "saving_cny": str(baseline - total) if complete else None,
            "saving_pct": float((1 - total / baseline) * 100) if complete and baseline else None}
    return {"requests": len(rows), "selected_providers": dict(Counter(r["selected_provider"] for r in rows)),
        "successes_from_selected_baselines": sum(r["success"] for r in rows),
        "cumulative_tool_cost_cny": str(tool_cost), "routing_model_cost_cny": str(retrieval_cost),
        "cost_including_routing_cny": str(total), "routing_cost_complete": complete, "baselines": comparisons}


def verify_replay(rows: list[dict], output: Path) -> None:
    """Check every cumulative prefix and prohibit future history or cost feedback."""
    completed = {r["arrival_id"]: r["available_ns"] for line in (output / "completions.jsonl").read_text().splitlines()
                 if (r := json.loads(line))}
    decisions = [json.loads(line) for line in (output / "decisions.jsonl").read_text().splitlines()]
    assert len(rows) == len(completed) == len(decisions)
    for decision in decisions:
        assert all(completed[rid] <= decision["decision_ns"] for rid in decision["history_ids"])
        assert all(completed[rid] <= decision["decision_ns"]
                   for c in decision["candidates"] for rid in c["cost_training_ids"])
    running = [Decimal(0)] * 4
    for row in rows:
        assert Decimal(row["cost_cny"]) == Decimal(row[BASELINES[row["selected_provider"]][0]])
        for i, (field, cumulative) in enumerate((
            ("cost_cny", "cumulative_cost_cny"), ("fc_cost_cny", "cumulative_fc_cost_cny"),
            ("agentrun_cost_cny", "cumulative_agentrun_cost_cny"),
            ("routing_model_cost_cny", "cumulative_routing_model_cost_cny"))):
            running[i] += Decimal(row[field])
            assert running[i] == Decimal(row[cumulative])
        assert running[0] + running[3] == Decimal(row["cumulative_with_routing_cny"])


def write_report(output: Path, rows: list[dict], summary: dict, *, plots: bool) -> None:
    """Export the selected comparisons without a separate report script."""
    fields = {"router_cost_cny": "cumulative_cost_cny", "routing_model_cost_cny": "cumulative_routing_model_cost_cny",
              "router_with_retrieval_cny": "cumulative_with_routing_cny"}
    fields.update({provider + "_cost_cny": BASELINES[provider][1] for provider in summary["baselines"]})
    with (output / "cumulative_cost.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["request_index", "arrival_id", "workload", *fields])
        writer.writeheader()
        writer.writerows({**{key: row[key] for key in ("request_index", "arrival_id", "workload")},
                          **{key: row[value] for key, value in fields.items()}} for row in rows)
    lines = ["# 本地路由累计成本", "", f"模型：{summary['model']}；数据集：{', '.join(summary['datasets'])}", "",
             "| 工作负载 | 请求 | 当前路由含检索（元） | "
             + " | ".join(BASELINES[p][2] + "（元）" for p in summary["baselines"]) + " |",
             "|---|---:|---:|" + "---:|" * len(summary["baselines"])]
    for name, group in [*summary["workloads"].items(), ("合计", summary)]:
        lines.append(f"| {name} | {group['requests']} | {Decimal(group['cost_including_routing_cny']):.6f} | "
                     + " | ".join(f"{Decimal(group['baselines'][p]['cost_cny']):.6f}" for p in summary["baselines"]) + " |")
    lines.extend(["", f"路由选择：{summary['selected_providers']}；检索费用：{summary['routing_model_cost_cny']} 元（配置费率）。",
                  f"检索计费完整：{summary['routing_cost_complete']}；检索错误：{summary['retrieval_errors']}。", ""])
    for provider, comparison in summary["baselines"].items():
        saving = comparison["saving_pct"]
        lines.append(f"- 相比 {BASELINES[provider][2]}：" + (f"节省 {saving:.2f}%。" if saving is not None else "节省比例未知。"))
    lines.extend(["", f"到达分配种子：{summary['arrival_assignment_seed']}；反馈协议：{summary['feedback_mode']}。",
                  "任务按 ID 排序后打乱，使用指定到达流的前 N 个槽；没有原始任务到达顺序的含义。",
                  "空历史启动，只使用已完成的所选平台反馈。MCP 常驻状态、FC 逐调用恢复/提交状态的成本来自原配对测量。",
                  "", "本地策略重放复用已测原生用量费用和延迟，没有重新执行工具或任务模型，不是动态云端实测或结算发票。",
                  "不含任务 LLM API、FC 共享空闲/延迟释放/小时最低消费分摊、CDT、SLS 和镜像仓库费用；未模拟日志交付延迟。",
                  "measured 使用实测延迟加路由开销安排反馈；rounds 为顺序即时查表反馈，不能混同比较。",
                  "检索错误或计费缺失会保留在 summary.json 中；计费不完整时不报告节省比例。",
                  "", "输入及源码哈希见 source-seal.json；逐请求数据见 requests.csv；累计比较见 cumulative_cost.csv。"])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    if not plots:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    series = [("cumulative_with_routing_cny", "Current router (including retrieval)")]
    series.extend((BASELINES[p][1], BASELINES[p][2]) for p in summary["baselines"])
    for field, label in series:
        values = [0] + [float(row[field]) for row in rows]
        ax.plot(range(len(values)), values, label=f"{label}: CNY {values[-1]:.6f}", linewidth=2)
    ax.set(xlabel="Request arrival order", ylabel="Cumulative cost (CNY)", xlim=(0, len(rows)), ylim=(0, None))
    ax.grid(alpha=.2)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / ("cumulative_cost." + suffix), dpi=220)
    plt.close(fig)
    svg = (output / "cumulative_cost.svg").read_text()
    (output / "cumulative_cost.html").write_text('<!doctype html><html><head><meta charset="utf-8">'
        '<style>svg{width:100%;height:auto}</style></head><body>' + svg[svg.index("<svg"):] + '</body></html>')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse reproducible selection and comparison settings, preserving old results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", help="Recorded model ID; default: active_model in catalog (does not call that model)")
    parser.add_argument("--datasets", nargs="+", help="Catalog dataset IDs; default: active dataset for active model, otherwise default runs")
    parser.add_argument("--baselines", nargs="+", choices=PROVIDERS, default=list(PROVIDERS),
                        help="Fixed providers to compare; does not restrict the router's candidate pools")
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--catalog", type=Path, default=ROOT / "traces/catalog.json")
    parser.add_argument("--cloud", type=Path, nargs="+", default=[PREVIOUS, RETAIL],
                        help="Evidence directories containing deployments.json and formal/priced.json; duplicate pairs rejected")
    parser.add_argument("--arrivals", type=Path, default=ROOT / "results/e3-two-arm/trace/manifest.json")
    parser.add_argument("--seed", type=int, default=9, help="Task-to-arrival assignment seed; policy exploration settings stay unchanged")
    parser.add_argument("--feedback-mode", choices=("measured", "rounds"), default="measured")
    parser.add_argument("--retrieval", type=Path, default=ROOT / "experiments/exp1/configs/retrieval-siliconflow.json")
    parser.add_argument("--limit", type=int, help="Use the first N tasks after seeded shuffling, for small trial runs")
    parser.add_argument("--validate-only", action="store_true", help="Validate inputs and save the plan without retrieval or model calls")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG/SVG/PDF/HTML; still write reports and CSV")
    parser.add_argument("--output", type=Path, help="New output directory; default: results/e3-routing-local-<UTC timestamp>")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    for name in ("datasets", "baselines", "workloads", "cloud"):
        values = getattr(args, name)
        keys = [p.resolve() for p in values] if name == "cloud" else values
        if keys and len(set(keys)) != len(keys):
            parser.error(f"--{name} must not contain duplicate values")
    args.output = args.output or ROOT / "results" / ("e3-routing-local-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"))
    if args.output.exists():
        parser.error(f"Output already exists; choose a new --output: {args.output}")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the current policy once; only context retrieval may make network calls."""
    args = parse_args(argv)
    load_dotenv(ROOT / ".env")
    plan, config, outcomes, context = load_inputs(args)
    retrieval = read_json(args.retrieval)
    if retrieval.get("currency") != "CNY":
        raise ValueError("Retrieval currency must be CNY to match native costs; currency conversion is not configured")
    input_summary = {"model": context["model"], "datasets": context["datasets"], "requests": len(plan["requests"]),
        "workloads": dict(Counter(r["workload"] for r in plan["requests"])), "paired_outcomes": len(outcomes),
        "baselines": args.baselines, "router_providers": list(PROVIDERS), "excluded": context["excluded"],
        "arrival_assignment_seed": args.seed, "feedback_mode": args.feedback_mode, "output": str(args.output.resolve())}
    sources = [Path(__file__), ROOT / "experiments/e3/replay_routing.py", args.retrieval,
               ROOT / "results/e3-two-arm/initial-final/config.json", ROOT / "experiments/exp1/configs/stage6-tariffs.json"]
    for directory in ("routing", "workload", "provider_model"):
        sources.extend((ROOT / "atsuite" / directory).glob("*.py"))
    seal = {**context["source_sha256"], **{str(p): digest(p) for p in sources}}
    summary = None
    if args.validate_only:
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        router = build_router(config, retrieval, context["descriptors"])
        assert not router.workload.samples and not router.provider.samples
        print(json.dumps({"inputs": input_summary}, ensure_ascii=False), flush=True)
        started = time.perf_counter()
        rows = replay(plan, context["descriptors"], outcomes, router,
                      lambda o: context["traces"][o["task"]], args.output, feedback_mode=args.feedback_mode)
        assert len(rows) == len(router.completed) == len(plan["requests"]) and not router.active
        verify_replay(rows, args.output)
        summary = {**summarize(rows, args.baselines), "model": context["model"], "datasets": context["datasets"],
            "initial_history": 0, "arrival_assignment_seed": args.seed, "feedback_mode": args.feedback_mode,
            "retrieval_config": retrieval, "elapsed_local_s": time.perf_counter() - started,
            "cloud_tool_invocations": 0, "task_model_calls": 0,
            "retrieval_errors": dict(Counter(r["retrieval_error"] for r in rows if r["retrieval_error"])),
            "decision_reasons": dict(Counter(r["decision_reason"] for r in rows)),
            "rate_limit_retries": sum(r["routing_rate_limit_retries"] for r in rows),
            "rate_limit_wait_s": sum(r["routing_rate_limit_wait_s"] for r in rows),
            "policy": {"cost_weight": router.cost_weight, "latency_weight": router.latency_weight,
                       "exploration": router.exploration.config},
            "workloads": {workload: summarize([r for r in rows if r["workload"] == workload], args.baselines)
                          for workload in WORKLOADS if any(r["workload"] == workload for r in rows)}}
        (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        (args.output / "pools.json").write_text(json.dumps(router.pools, indent=2) + "\n")
    for filename, value in [("input-summary.json", input_summary), ("plan.json", plan),
                            ("contexts.json", context["descriptors"]), ("source-seal.json", seal)]:
        (args.output / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    if summary is not None:
        write_report(args.output, rows, summary, plots=not args.no_plots)
    print(json.dumps({"validated_only": args.validate_only, "output": str(args.output.resolve()),
                      **(summary or input_summary)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
