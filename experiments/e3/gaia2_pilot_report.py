"""Audit the four Gaia2 pilot receipts and plot their declared snapshot metric."""

import base64
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/e3-gaia2-pilot"
REFERENCE = ROOT / "results/e3-codex-cloud-success-20261109/formal/report/paired.csv"


def json_file(path: Path):
    """Read a retained JSON artifact."""
    return json.loads(path.read_text())


def json_lines(path: Path) -> list[dict]:
    """Read durable per-call receipts."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def main() -> None:
    """Recompute measurements, keep failures visible, and avoid inferring cloud winners."""
    plan = json_file(OUTPUT / "plan.json")
    assert hashlib.sha256((OUTPUT / "plan.json").read_bytes()).hexdigest() == json_file(OUTPUT / "seal.json")["plan_sha256"]
    receipts, evidence = [], {}
    for task in plan["tasks"]:
        for model in plan["models"]:
            folder = OUTPUT / "runs" / model / task["id"]
            row = json_file(folder / "result.json")
            api = json_lines(folder / "llm-api-calls.jsonl")
            calls = json_lines(folder / "tool-calls.jsonl")
            candidate = [r for r in api if r["role"] == "candidate"]
            assert candidate and all(r["complete"] and r["http_status"] == 200 for r in candidate)
            assert all(r["duration_s"] > 0 and r["ended_ns"] > r["started_ns"] for r in api)
            assert math.isclose(row["D_api_s"], sum(r["duration_s"] for r in candidate), abs_tol=1e-8)
            state_bytes = sum(a["bytes"] for c in calls for a in c["logical_state"]["accesses"])
            assert math.isclose(row["S_total_MiB"] * 2**20, state_bytes, abs_tol=1e-6)
            assert row["tool_calls"] == len(calls) and row["api_calls"] == len(candidate)
            assert row["official_success"] == json_file(folder / "official-validation.json")["success"]
            regrade = folder / "regrade-verbatim-judge"
            qwen_corrected = json_file(regrade / "validation.json")
            protocol = json_file(regrade / "protocol.json")
            assert protocol["candidate_model_calls"] == protocol["candidate_tool_calls"] == 0
            default_grade = folder / "regrade-default-judge"
            corrected = json_file(default_grade / "validation.json")
            default_protocol = json_file(default_grade / "protocol.json")
            assert default_protocol["candidate_model_calls"] == default_protocol["candidate_tool_calls"] == 0
            assert default_protocol["judge_model"] == "meta-llama/llama-3.3-70b-instruct"
            row["initial_validator_success_before_protocol_fix"] = row["official_success"]
            row["qwen_verbatim_validator_success"] = qwen_corrected["success"]
            row["official_success"] = corrected["success"]
            row["success"] = bool(corrected["success"] is True and row["D_complete"] and row["S_complete"] and not row["error"])
            row["offline_judge_calls"] = default_protocol["judge_calls"]
            row["qwen_offline_judge_calls"] = protocol["judge_calls"]
            row["validation_configuration"] = "Original offline graph evaluator; default Llama3.3-70B model via OpenRouter; verbatim responses"
            row["rho_snapshot_MiB_s"] = row["S_total_MiB"] / row["D_api_s"]
            row["backend_tool_calls"] = sum(bool(c["logical_state"]["accesses"]) for c in calls)
            row["state_scope"] = "published backend JSON snapshots; semantic runtime coverage not certified"
            row["cloud_eligible"] = False
            receipts.append(row)
            for name in ["result.json", "llm-api-calls.jsonl", "tool-calls.jsonl", "official-validation.json",
                         "final-environment-state.json", "regrade-verbatim-judge/validation.json",
                         "regrade-verbatim-judge/protocol.json", "regrade-verbatim-judge/judge-calls.jsonl",
                         "regrade-default-judge/validation.json", "regrade-default-judge/protocol.json",
                         "regrade-default-judge/judge-calls.jsonl"]:
                path = folder / name
                evidence[str(path.relative_to(OUTPUT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(receipts) == 4
    with REFERENCE.open() as stream:
        reference = list(csv.DictReader(stream))
    assert len(reference) == 420
    sizes = sorted({float(r["S_total_MiB"]) for r in reference})
    lower, upper = max(zip(sizes, sizes[1:]), key=lambda pair: math.log(pair[1] / pair[0]))
    initial = [json_file(Path(t["path"]))["apps"] for t in plan["tasks"]]
    assert initial[0] == initial[1]
    eligible = [r for r in receipts if r["success"]]
    comparisons = []
    for task in plan["tasks"]:
        pair = [r for r in receipts if r["id"] == task["id"]]
        comparisons.append({"id": task["id"], "both_passed": all(r["success"] for r in pair),
                            "S_ratio_max_min": max(r["S_total_MiB"] for r in pair) / min(r["S_total_MiB"] for r in pair),
                            "D_ratio_max_min": max(r["D_api_s"] for r in pair) / min(r["D_api_s"] for r in pair)})
    summary = {"harness": plan["harness"], "tasks": 2, "attempts": 4,
               "official_validator_passes": len(eligible), "failures": 4 - len(eligible),
               "initial_app_states_identical": True, "reference_state_gap_MiB": [lower, upper],
               "passing_cases_in_state_gap": sum(lower < r["S_total_MiB"] < upper for r in eligible),
               "per_task_model_comparisons": comparisons, "results": receipts,
               "native_state_audit": json_file(OUTPUT / "native-state-coverage-audit.json"),
               "integration_attempts": [json_file(OUTPUT / "integration-attempts/v0/receipt.json")],
               "grading_protocol_audit": json_file(OUTPUT / "grading-protocol-audit.json"),
               "cloud_runs": 0, "cloud_cost_winner": None,
               "limits": ["ARE harness differs from existing Codex captures", "Default judge model served via OpenRouter, not official HF endpoint; Qwen diagnostic results retained",
                          "S measures published app snapshot demand; RNG/rate-limit/runtime state incomplete",
                          "Only two original scenarios; no retries based on scores; no crossover claim"]}
    report = OUTPUT / "report"
    report.mkdir(exist_ok=True)
    (report / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    fields = ["id", "model", "success", "D_api_s", "S_total_MiB", "rho_snapshot_MiB_s", "tool_calls", "api_calls"]
    with (report / "measurements.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(receipts)
    colors = {"Filesystem": "#8db7f1", "Retail": "#df89aa", "ScientificComputation": "#9d239e"}
    markers = {"qwen3.5-27b": "o", "deepseek-v4.1-flash": "^"}
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(left=.095, right=.985, bottom=.12, top=.80)
    ax.axhspan(lower, upper, color="#888888", alpha=.09, zorder=0)
    for workload, color in colors.items():
        for model, marker in markers.items():
            group = [r for r in reference if r["workload"] == workload and r["model"] == model]
            ax.scatter([float(r["D_llm_s"]) for r in group], [float(r["S_total_MiB"]) for r in group],
                       color=color, marker=marker, s=28, alpha=.45, linewidths=.4)
    for row in receipts:
        color = "#16856a"
        ax.scatter(row["D_api_s"], row["S_total_MiB"], marker=markers[row["model"]],
                   facecolors=color if row["success"] else "none", edgecolors=color, s=125, linewidths=1.8, zorder=4)
        if not row["success"]:
            ax.scatter(row["D_api_s"], row["S_total_MiB"], marker="x", c="#b94b4b", s=44, linewidths=1.5, zorder=5)
        label = ("A" if row["id"] == plan["tasks"][0]["id"] else "B") + ("-Q" if row["model"] == "qwen3.5-27b" else "-D")
        offset = (7, 9) if row["model"] == "qwen3.5-27b" else (-37, 10)
        ax.annotate(label, (row["D_api_s"], row["S_total_MiB"]), xytext=offset, textcoords="offset points", fontsize=9)
    ax.set(xscale="log", yscale="log", xlabel="D: total candidate LLM API time (s)",
           ylabel="S: cumulative backend snapshot demand (MiB)",
           title="Gaia2 pilot (ARE) alongside 420 successful reference traces (Codex)")
    ax.set_title(ax.get_title(), pad=55, fontsize=12)
    ax.grid(alpha=.2, linestyle=":")
    legend = [Patch(color=c, label=k) for k, c in colors.items()]
    legend += [Patch(color="#16856a", label="Gaia2 / ARE"),
               Line2D([], [], marker="o", color="none", markerfacecolor="#555555", label="Qwen3.5-27B"),
               Line2D([], [], marker="^", color="none", markerfacecolor="#555555", label="DeepSeek V4.1 Flash"),
               Patch(color="#888888", alpha=.15, label="Reference S gap")]
    if any(not r["success"] for r in receipts):
        legend.append(Line2D([], [], marker="x", color="#b94b4b", linestyle="none", label="Failed default-judge validation"))
    ax.legend(handles=legend, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.12), ncol=4)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(report / ("state_vs_llm." + extension), dpi=180)
    plt.close(fig)
    png = base64.b64encode((report / "state_vs_llm.png").read_bytes()).decode()
    html = ('<!doctype html><html><head><meta charset="utf-8"><style>'
            'img{width:100%;height:auto;display:block}p{font-size:13px;line-height:1.5;color:var(--muted-foreground)}'
            '</style></head><body><img alt="Gaia2 pilot state versus LLM time" src="data:image/png;base64,' + png + '">'
            '<p>绿色：Gaia2 / 官方 ARE；灰带：原有 420 条 Codex trace 的 S 空白区。'
            '默认 Llama 评审通过 4/4，Qwen 评审有分歧，两套结果均保留。'
            '本图采用应用快照需求口径，未测云端成本；完整运行状态恢复尚未认证。</p></body></html>')
    (report / "state_vs_llm.html").write_text(html)
    for path in report.iterdir():
        if path.name != "evidence-seal.json":
            evidence[str(path.relative_to(OUTPUT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ["plan.json", "seal.json", "preflight.json", "dataset-source.json",
                 "native-state-coverage-audit.json", "grading-protocol-audit.json"]:
        evidence[name] = hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest()
    (report / "evidence-seal.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"results", "native_state_audit"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
