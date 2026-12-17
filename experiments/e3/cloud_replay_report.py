"""Join Codex replay receipts to native SLS usage and test a rho cost threshold."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

from atsuite.analysis.api import price_metrics
from atsuite.analysis.model import ProviderMetric, RunContext, StateObservation
from experiments.e3.cloud_replay import MODELS, PROVIDERS, ROOT, write
from experiments.e3.evidence import number, released_session_usage
from experiments.e3.plot_trace_state_vs_llm import COLORS, LABELS
from experiments.e3.manifest import digest
from experiments.exp1.runner.arrival_scheduler import stats


def collect(output: Path, phase: str) -> dict:
    """Retain the full native window; never fabricate missing Request/Session IDs."""
    from alibabacloud_sls20201230.models import GetLogsRequest
    from alibabacloud_tea_util.models import RuntimeOptions
    from atsuite.ali.sls import AliSLS

    records = [json.loads(p.read_text()) for p in (output / phase).glob("*/*/result.json")]
    if not records:
        raise ValueError("No cloud replay receipts")
    deployments = json.loads((output / "deployments.json").read_text())
    folder = output / phase / "native"
    folder.mkdir(exist_ok=True)
    start = min(r["started_epoch_s"] for r in records)
    end = max(r["completed_epoch_s"] for r in records)
    sls = AliSLS(project=os.environ.get("ATSUITE_ALI_SLS_PROJECT", "atsuite"),
                 location=os.environ.get("ATSUITE_ALI_SLS_LOCATION", "us-east-1"))
    receipts = {}
    for key, deployment in deployments.items():
        response = sls.client.get_logs_with_options(sls.project, deployment["logstore"],
            GetLogsRequest(from_=int(start) - 120, to=int(end) + 120, query="* | SELECT * FROM log LIMIT 100000"),
            {}, RuntimeOptions())
        events = response.body or []
        if len(events) >= 100000:
            raise ValueError("Native log response may be truncated")
        write(folder / (deployment["name"] + ".json"), {"events": events, "start_epoch_s": start,
              "end_epoch_s": end, "scope": "Raw SLS window; only attributed native IDs are priced"})
        receipts[key] = len(events)
    write(folder / "collection.json", receipts)
    return receipts


def _native_index(events: list[dict]) -> dict:
    index = defaultdict(list)
    for event in events:
        if event.get("requestid") not in {None, "", "null"} and number(event.get("invokefunctionlatencyms")) is not None:
            index[event["requestid"]].append(event)
    return index


def price(row: dict, deployment: dict, index: dict) -> dict:
    """Reuse the central tariff; disclose Session validation and unallocated FC idle."""
    provider = row["provider"]
    context = RunContext(row["uid"], provider, "ali_sls", "Codex cloud replay", row["task"], "", "")
    missing, metrics = [], []
    tool_ids = row["native_request_ids"]
    init_id = row.get("initialize", {}).get("provider_request_id")
    verify_id = row.get("verification", {}).get("provider_request_id")
    ids = [request_id for request_id in [init_id, *tool_ids, verify_id] if request_id]
    if len(tool_ids) + len(row.get("client_rejections", [])) != row["tool_calls"] or not all(tool_ids):
        missing.append("Missing native tool Request IDs")
    if not init_id or not verify_id:
        missing.append("Missing initialization or verification native Request ID")
    if provider == "ali_fc":
        for rid in ids:
            events = index.get(rid, [])
            durations = {number(e.get("invokefunctionlatencyms")) for e in events}
            if len(durations) != 1 or None in durations:
                missing.append("Missing/conflicting native duration: " + rid)
                continue
            metrics.append(ProviderMetric(rid, provider, "native_request", fields={
                "duration_ms": durations.pop(), "request_count": 1, "cpu": deployment["cpu"],
                "memory": deployment["memory_mb"], "disk": deployment["disk_mb"],
                "active_time_basis": "native full HTTP invokeFunctionLatencyMs, including cold start; same interval basis as Session"}))
    else:
        sid = row.get("session", {}).get("provider_session_id")
        initialize_id = row.get("session", {}).get("initialize_request_id")
        associated = [*ids, initialize_id]
        if not initialize_id:
            missing.append("Missing native MCP initialize ID")
        releases = row.get("release_receipts") or []
        release = next((r for r in releases if r.get("provider_session_id") == sid), {})
        native = released_session_usage(sid, release,
            [{"provider_request_id": rid} for rid in associated if rid], index)
        if native is None:
            missing.append("Native Session lifecycle/active intervals incomplete")
        else:
            from datetime import datetime
            duration_ms = (datetime.fromisoformat(native["lastModifiedTime"]) -
                           datetime.fromisoformat(native["createdTime"])).total_seconds() * 1000
            metrics.append(ProviderMetric(sid, provider, "ali_session", fields={
                "session_duration_ms": duration_ms, "duration_ms": native["observed_active_time_ms"],
                "request_count": native["observed_request_count"], "cpu": deployment["cpu"],
                "memory": deployment["memory_mb"], "disk": deployment["disk_mb"]}))
    syncs = [r["response"]["result"].get("state_sync", {}) for r in row["tool_responses"]]
    state = []
    if provider == "ali_fc":
        extras = [row.get("initialize", {}), row.get("verification", {})]
        outer = [e.get("provider_metadata", {}).get("state_sync", {}) for e in extras]
        all_syncs = syncs + outer
        reads = sum(bool(s.get("load_ms")) or bool(s.get("load_bytes")) for s in all_syncs)
        writes = sum(bool(s.get("save_bytes")) for s in all_syncs)
        maximum = max((max(s.get("save_bytes") or 0, s.get("load_bytes") or 0) for s in all_syncs), default=0)
        # Each SDK write also conditionally creates and deletes its distributed writer lock.
        operations = reads + writes + 2 * sum(bool(s.get("save_bytes")) for s in all_syncs) + 1
        state.append(StateObservation(row["uid"], provider, "snapshot", size_gb=maximum / 1024**3,
            operation_count=operations, started_at=row["started_epoch_s"], ended_at=row["completed_epoch_s"],
            metadata={"read_operations": reads, "write_operations": operations - reads}))
    lines = [line.to_dict() for line in price_metrics(context, metrics, state)]
    return {"total_cny": sum(line["amount"] for line in lines) if not missing else None,
            "missing": missing, "lines": lines, "native_metrics": [m.fields for m in metrics],
            "physical_tool_state_bytes": sum((s.get("load_bytes") or 0) + (s.get("save_bytes") or 0) for s in syncs),
            "tool_state_sync_s": sum(s.get("total_ms", 0) for s in syncs) / 1000,
            "basis": "ATSuite CNY tariff applied to native usage; includes initialization/final validation/Session release; not invoice",
            "excluded": "FC shared-instance idle/delayed release, hourly minimum allocation, CDT, SLS and image registry charges"}


def threshold(rows: list[dict], feature: str = "rho_MiB_s") -> dict:
    """Find a positive-feature threshold, reporting every contrary observation."""
    if not rows:
        raise ValueError("No paired costs")
    values = sorted({r[feature] for r in rows})
    candidates = [values[0] / 2, *[math.sqrt(a * b) for a, b in zip(values, values[1:])], values[-1] * 2]
    best = min(candidates, key=lambda t: sum((r[feature] < t) != (r["winner"] == "ali_fc") for r in rows))
    wrong = [r["key"] for r in rows if (r[feature] < best) != (r["winner"] == "ali_fc")]
    low = [r[feature] for r in rows if r["winner"] == "ali_fc"]
    high = [r[feature] for r in rows if r["winner"] == "ali_agentrun"]
    interval = [max(low), min(high)] if not wrong and low and high else None
    return {feature: best, "feature": feature, "correct": len(rows) - len(wrong), "count": len(rows),
            "accuracy": 1 - len(wrong) / len(rows), "exceptions": wrong,
            "compatible_threshold_interval": interval,
            "interpretation": "A separator on observed data; the exact physical crossover is unidentifiable inside sampling gaps"}


def report(output: Path, phase: str) -> dict:
    """Price complete native records, then compare both providers for each frozen task."""
    records = [json.loads(p.read_text()) for p in (output / phase).glob("*/*/result.json")]
    deployments = json.loads((output / "deployments.json").read_text())
    indexes = {}
    for key, deployment in deployments.items():
        p = output / phase / "native" / (deployment["name"] + ".json")
        indexes[key] = _native_index(json.loads(p.read_text())["events"])
    priced = []
    for row in records:
        key = row["workload"] + ":" + row["provider"]
        priced.append({**row, "cost": price(row, deployments[key], indexes[key])})
    write(output / phase / "priced.json", {"records": priced})
    by_key = defaultdict(dict)
    for row in priced:
        if row["success"] and row["cost"]["total_cny"] is not None:
            by_key[row["key"]][row["provider"]] = row
    paired = []
    for key, providers in by_key.items():
        if set(providers) != set(PROVIDERS):
            continue
        fc, session = [providers[p] for p in PROVIDERS]
        c_fc, c_session = fc["cost"]["total_cny"], session["cost"]["total_cny"]
        paired.append({"key": key, "model": fc["model"], "task": fc["task"], "workload": fc["workload"],
            "D_llm_s": fc["D_llm_s"], "S_total_MiB": fc["S_total_MiB"],
            "rho_MiB_s": fc["S_total_MiB"] / fc["D_llm_s"], "tool_calls": fc["tool_calls"],
            "fc_cost_cny": c_fc, "session_cost_cny": c_session,
            "fc_latency_s": fc["latency_s"], "session_latency_s": session["latency_s"],
            "fc_replay_latency_s": fc["replay_latency_s"], "session_replay_latency_s": session["replay_latency_s"],
            "winner": "ali_fc" if c_fc < c_session else "ali_agentrun", "cost_ratio_fc_session": c_fc / c_session,
            "relative_cost_gap": abs(c_fc - c_session) / min(c_fc, c_session),
            "fc_physical_state_MiB": fc["cost"]["physical_tool_state_bytes"] / 2**20})
    destination = output / phase / "report"
    destination.mkdir(exist_ok=True)
    if paired:
        with (destination / "paired.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
    fit = threshold(paired) if paired else None
    held_out, state_only_held_out = [], []
    for fold in range(5):
        def group(row):
            return int(hashlib.sha256(row["task"].encode()).hexdigest(), 16) % 5
        train, test = [r for r in paired if group(r) != fold], [r for r in paired if group(r) == fold]
        if train and test:
            t = threshold(train)["rho_MiB_s"]
            held_out.extend((r["rho_MiB_s"] < t) == (r["winner"] == "ali_fc") for r in test)
            s = threshold(train, "S_total_MiB")["S_total_MiB"]
            state_only_held_out.extend((r["S_total_MiB"] < s) == (r["winner"] == "ali_fc") for r in test)
    matched_models = defaultdict(dict)
    for row in paired:
        matched_models[row["task"]][row["model"]] = row["winner"]
    switches = [{"task": task, **winners} for task, winners in matched_models.items()
                if len(winners) == 2 and len(set(winners.values())) == 2]
    summary = {"executions": len(records), "successful_executions": sum(r["success"] for r in records),
               "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in
                   [ROOT / "atsuite/analysis/pricing.py", ROOT / "experiments/e3/cloud_replay.py",
                    Path(__file__).resolve(), output / "compact-image/cloud_replay_tools.py",
                    output / "compact-image/atsuite_sdk/state.py"]},
               "priced_executions": sum(r["cost"]["total_cny"] is not None for r in priced),
               "paired_traces": len(paired), "winners": dict(Counter(r["winner"] for r in paired)),
               "majority_provider_accuracy": max(Counter(r["winner"] for r in paired).values()) / len(paired) if paired else None,
               "near_ties_within_5pct": sum(r["relative_cost_gap"] <= .05 for r in paired),
               "rho_threshold": fit, "task_grouped_5fold_accuracy": sum(held_out) / len(held_out) if held_out else None,
               "S_only_task_grouped_5fold_accuracy": sum(state_only_held_out) / len(state_only_held_out) if state_only_held_out else None,
               "model_matched_tasks": sum(len(v) == 2 for v in matched_models.values()),
               "model_choice_changes_winner": switches,
               "scope": "Native-usage estimate including identical validation, not settled bills; FC shared-instance idle/minimum/CDT excluded",
               "models": {model: {"pairs": len(group := [r for r in paired if r["model"] == model]),
                                   "winners": dict(Counter(r["winner"] for r in group)),
                                   "fc_cost_cny": sum(r["fc_cost_cny"] for r in group),
                                   "session_cost_cny": sum(r["session_cost_cny"] for r in group),
                                   "fc_replay_latency_s": stats([r["fc_replay_latency_s"] for r in group]),
                                   "session_replay_latency_s": stats([r["session_replay_latency_s"] for r in group])} for model in MODELS},
               "workloads": {workload: {"pairs": len(group := [r for r in paired if r["workload"] == workload]),
                   "winners": dict(Counter(r["winner"] for r in group))} for workload in COLORS},
               "unpriced_reasons": dict(Counter(reason for r in priced for reason in r["cost"]["missing"]))}
    write(destination / "summary.json", summary)
    if paired:
        plot(paired, destination, fit)
    return summary


def plot(rows: list[dict], output: Path, fit: dict) -> None:
    """Keep workload fills and model shapes; encode the cheaper provider by the outline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    winners = {"ali_fc": "#df7b19", "ali_agentrun": "#007d78"}
    with plt.rc_context({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 8.5))
        for model, marker in zip(MODELS, ["o", "^"]):
            for workload, color in COLORS.items():
                for winner, edge in winners.items():
                    group = [r for r in rows if r["model"] == model and r["workload"] == workload and r["winner"] == winner]
                    if not group:
                        continue
                    axes[0].scatter([r["D_llm_s"] for r in group], [r["S_total_MiB"] for r in group],
                        c=color, marker=marker, edgecolors=edge, linewidths=1.2, s=35, alpha=.85)
                    axes[1].scatter([r["rho_MiB_s"] for r in group], [r["cost_ratio_fc_session"] for r in group],
                        c=color, marker=marker, edgecolors=edge, linewidths=1.2, s=35, alpha=.85)
        if len({r["winner"] for r in rows}) == 2:
            xs = [min(r["D_llm_s"] for r in rows), max(r["D_llm_s"] for r in rows)]
            axes[0].plot(xs, [x * fit["rho_MiB_s"] for x in xs], "--", color="#555555", linewidth=1)
            axes[1].axvline(fit["rho_MiB_s"], linestyle="--", color="#555555", linewidth=1)
        axes[1].axhline(1, linestyle=":", color="#555555")
        for ax in axes:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(linestyle=":", alpha=.4)
        axes[0].set(xlabel="D: original LLM API time (s)", ylabel="S: original logical reads + writes (MiB)")
        axes[1].set(xlabel="rho = S / D (MiB/s)", ylabel="FC / Session cost ratio (below 1: FC cheaper)")
        handles = [Line2D([], [], marker="s", ls="", color=c, label=LABELS[w]) for w, c in COLORS.items()]
        handles += [Line2D([], [], marker=m, ls="", color="#666666", label=model) for model, m in zip(MODELS, ["o", "^"])]
        handles += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=c,
                           markeredgewidth=1.5, label=("FC cheaper" if w == "ali_fc" else "Session cheaper")) for w, c in winners.items()]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
        fig.subplots_adjust(top=.86, bottom=.08, left=.14, right=.98, hspace=.34)
        for suffix in ["png", "svg", "pdf"]:
            fig.savefig(output / ("cost_winners." + suffix), dpi=220)
        plt.close(fig)
    svg = (output / "cost_winners.svg").read_text()
    svg = svg[svg.index("<svg"):]
    (output / "cost_winners.html").write_text('<!doctype html><html><head><meta charset="utf-8"><style>'
        'body{margin:0;font-family:var(--font-sans);color:var(--foreground)}svg{width:100%;height:auto}'
        'p{font-size:13px;line-height:1.6}</style></head><body>' + svg +
        '<p>原始成功 trace 的 S、D 坐标；橙色边框表示 FC 较便宜，绿色边框表示 Session 较便宜。'
        '虚线是观测数据的最佳 ρ 阈值，不代表已识别出唯一的物理交叉点。'
        '费用为原生用量估算，包含初始化和最终验证；未分摊 FC 共享实例空闲、小时最低消费与 CDT，不能视为结算账单。</p></body></html>')


def main() -> None:
    """Collect once native logs are delivered, then price only attributable evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "report"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/e3-codex-cloud-success-20261109")
    parser.add_argument("--phase", default="formal")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    print(json.dumps(collect(args.output, args.phase) if args.action == "collect" else report(args.output, args.phase), ensure_ascii=False))


if __name__ == "__main__":
    main()
