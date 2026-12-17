"""Audit and export the independent official-first native Codex capture."""

import json
import shutil
from pathlib import Path

from experiments.e3 import capture_codex_deepseek as capture
from experiments.e3 import codex_gpt_oss, plot_codex_bailian
from experiments.e3.capture_model import write
from experiments.e3.capture_official_142 import OUTPUT as RAW, ROOT
from experiments.e3.export_codex_deepseek import error_aware_atg
from experiments.e3.manifest import digest
from experiments.e3.plot_codex_bailian import events
from experiments.e3.convert_codex_traces import native_decisions
from experiments.e3.prepare_official_142 import OUTPUT as DATASET, inventory
from experiments.e3.pilot_tools import source_imports
from experiments.e3.prepare_workload_71 import PILOT

OUTPUT = ROOT / "traces/codex/deepseek-v4.1-flash/official-first-142-v1/2026-11-09"


def export_case(task, plan):
    """Represent cached terminal replies without inventing customer model invocations."""
    folder = RAW / "formal" / task["id"]
    trace_path = folder / "trace/events.jsonl"
    records = events(trace_path)
    normalized = []
    cached = [r for r in records if r["kind"] == "customer_timing" and not r["model_invoked"]]
    if cached:
        rollouts = sorted(folder.glob("codex/rounds/*/rollout.jsonl"))
        requests = native_decisions(events(rollouts[-1]), events(folder / "api/llm-api-calls.jsonl"))
        calls = [c for r in requests for c in r["frozen_output"]["calls"] if c["name"] == "speak_to_user"]
        clocks = [r for r in records if r["kind"] == "tool_timing" and r["category"] == "customer_simulation"]
        assert len(calls) == len(clocks)
        for clock in cached:
            matches = [call for call, outer in zip(calls, clocks)
                       if outer["started_ns"] <= clock["started_ns"] <= clock["ended_ns"] <= outer["ended_ns"]]
            assert len(matches) == 1 and "###STOP###" in json.dumps(matches[0]["native_output"])
            normalized.append({"kind": "user_dialogue", "agent_message": matches[0]["args"]["message"],
                "user_message": "###STOP###", "cached_terminal_reply": True,
                "source": "Derived only from the captured MCP return; no customer model invocation."})
    if not cached:
        return capture.export_case(task, plan)
    augmented = []
    for record in records:
        if record["kind"] == "customer_timing" and not record["model_invoked"]:
            augmented.append(normalized.pop(0))
        augmented.append(record)
    assert not normalized
    original_reader = capture.events
    capture.events = lambda path: augmented if path.resolve() == trace_path.resolve() else original_reader(path)
    try:
        return capture.export_case(task, plan)
    finally:
        capture.events = original_reader


def collect():
    codex_gpt_oss.OUTPUT = RAW
    plan = codex_gpt_oss.load_plan()
    assert digest(DATASET / "plan.json") == plan["dataset_plan_sha256"]
    patch_path = RAW / "termination-patch.json"
    patch = json.loads(patch_path.read_text())
    assert digest(ROOT / "experiments/e3/capture_official_142_v2.py") == patch["source_sha256"]
    assert digest(PILOT / "sources/tau2-bench/src/tau2/user/user_simulator.py") == patch["official_stop_source_sha256"]
    assert plan["passed_only"]
    technical_ids = set(patch["retained_retry_task_ids"])
    expected_count = len(plan["tasks"])
    runtime_seal = RAW / "runtime-assets-seal.json"
    for name, expected in json.loads(runtime_seal.read_text())["files"].items():
        assert digest(Path(name)) == expected, name
    plot_codex_bailian.load_plan = lambda _: plan
    original_digest = plot_codex_bailian.digest
    plot_codex_bailian.digest = lambda path: (plan["source_capture_plan_sha256"]
        if path == RAW / "plan.json" else original_digest(path))
    try:
        measured, summary = plot_codex_bailian.collect(RAW)
    finally:
        plot_codex_bailian.digest = original_digest
    assert len(measured) == expected_count and all(r["passed"] for r in measured)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (OUTPUT / "raw").exists():
        (OUTPUT / "raw").symlink_to(RAW, target_is_directory=True)
    shared = OUTPUT / "captures/shared"
    shared.mkdir(parents=True, exist_ok=True)
    database = next(p for p in plan["files"] if p.endswith("/retail/db.json"))
    shutil.copy2(database, shared / "retail-db.json")
    source_imports(PILOT)
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools
    retail_tools = RetailTools(RetailDB.load(database)).tools
    capture.OUTPUT, capture.MODEL = OUTPUT, plan["model"]
    capture.build_atg = error_aware_atg
    tasks = {t["id"]: t for t in plan["tasks"]}
    index = []
    for row in measured:
        task = tasks[row["task"]]
        dialogue_path = RAW / "formal" / task["id"] / "dialogue.json"
        if task["workload"] == "Retail" and dialogue_path.exists():
            dialogue = json.loads(dialogue_path.read_text())["messages"]
            replies = [m["content"] for m in dialogue if m["role"] == "assistant"]
            stop_positions = [i for i, text in enumerate(replies) if any(token in text for token in
                              ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###"))]
            assert not stop_positions or stop_positions[0] == len(replies) - 1, task["id"]
        measurement, error = {}, None
        if row["capture_complete"]:
            try:
                measurement = export_case(task, plan)
                if task["workload"] == "Filesystem":
                    target = OUTPUT / "captures" / task["id"]
                    write(target / "initial-input-metadata.json", inventory(Path(task["input_dir"])))
                    replay_path = target / "replay.json"
                    replay = json.loads(replay_path.read_text())
                    replay["initial_state"]["metadata_file"] = "initial-input-metadata.json"
                    replay["metadata_notice"] = "Official fixture mtimes and empty directories matter for some original tasks. Metadata inventory is retained; validate cloud restoration before using these captures."
                    write(replay_path, replay)
                else:
                    replay_path = OUTPUT / "captures" / task["id"] / "replay.json"
                    replay = json.loads(replay_path.read_text())
                    for name, binding in replay["tool_bindings"].items():
                        binding["access"] = "rw" if getattr(retail_tools[name], "__mutates_state__", False) else "r"
                    write(replay_path, replay)
            except (AssertionError, ValueError, KeyError, IndexError) as exc:
                error = type(exc).__name__ + ": " + str(exc)
        exported = bool(measurement) and error is None
        index.append({**row, **measurement, "derived": task["derived"],
            "technical_retry": task["id"] in technical_ids,
            "source_task_id": task["source_task_id"], "business_passed": row["passed"],
            "atg_exported": exported, "format_error": error,
            "cloud_eligible": bool(exported and row["passed"]),
            "directory": ("captures/" if exported else "raw/formal/") + task["id"]})
    (OUTPUT / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    measurements = OUTPUT / "measurements"
    measurements.mkdir(exist_ok=True)
    for path in [*RAW.glob("*.csv"), RAW / "state-accesses.jsonl"]:
        shutil.copy2(path, measurements / path.name)
    summary.update(model=plan["model"], model_label=plan["model_label"], provider=plan["provider"],
        dataset=plan["dataset_revision"], dataset_counts=plan["counts"],
        atg_exported=sum(r["atg_exported"] for r in index),
        cloud_eligible=sum(r["cloud_eligible"] for r in index),
        format_errors=[{"task": r["task"], "error": r["format_error"]} for r in index if r["format_error"]],
        grading=plan["grading"], contains_task_retries=bool(technical_ids),
        technical_retries=patch["technical_retry_count"], score_driven_retries=0, cloud_runs=0)
    summary.update(planned=expected_count, passed_only=True, originally_attempted=142,
        deleted_unsuccessful=19, selection_plan_sha256=digest(RAW / "plan.json"))
    write(OUTPUT / "summary.json", summary)
    write(RAW / "summary.json", summary)
    plot_selected(measured, OUTPUT / "figures")
    workloads = {w: sum(t["workload"] == w for t in plan["tasks"]) for w in ("Filesystem", "Retail")}
    manifest = {"schema_version": 1, "harness": "codex", "model": plan["model"],
        "model_label": plan["model_label"], "provider": plan["provider"],
        "dataset": plan["dataset_revision"], "tasks": expected_count, "passed_only": True,
        "workloads": workloads,
        "capture_status": "complete",
        "raw_directory": "raw", "captures_directory": "captures", "attempt_index": "attempts.jsonl",
        "summary": "summary.json", "measurements": "measurements", "contains_retries": bool(technical_ids),
        "retained_retried_tasks": len(technical_ids), "technical_retries_before_selection": patch["technical_retry_count"],
        "runtime_patch": "termination-patch.json",
        "format": "atsuite-atg-v1-with-native-evidence", "dataset_counts": plan["counts"],
        "cloud_inclusion_policy": "Only business_passed AND atg_exported; cloud restoration not yet verified."}
    write(OUTPUT / "manifest.json", manifest)
    shutil.copy2(runtime_seal, OUTPUT / runtime_seal.name)
    shutil.copy2(RAW / "model-catalog.json", OUTPUT / "model-catalog.json")
    shutil.copy2(patch_path, OUTPUT / patch_path.name)
    shutil.copy2(RAW / "selection.json", OUTPUT / "selection.json")
    source_dir = OUTPUT / "producer-source"
    source_dir.mkdir(exist_ok=True)
    for name in plan["files"]:
        path = Path(name)
        if path.suffix == ".py" and path.is_relative_to(ROOT / "experiments"):
            shutil.copy2(path, source_dir / path.name)
    shutil.copy2(__file__, source_dir / Path(__file__).name)
    shutil.copy2(ROOT / "experiments/e3/capture_official_142_v2.py", source_dir / "capture_official_142_v2.py")
    report(summary, index)
    write(OUTPUT / "conversion-seal.json", {"model_calls_during_export": 0,
        "files": {str(p.relative_to(OUTPUT)): digest(p) for directory in (OUTPUT / "captures", source_dir, measurements, OUTPUT / "figures")
                  for p in directory.rglob("*") if p.is_file()},
        "summary_sha256": digest(OUTPUT / "summary.json"),
        "manifest_sha256": digest(OUTPUT / "manifest.json"),
        "runtime_patch_sha256": digest(OUTPUT / "termination-patch.json"),
        "model_catalog_sha256": digest(OUTPUT / "model-catalog.json"),
        "selection_sha256": digest(OUTPUT / "selection.json"),
        "attempts_sha256": digest(OUTPUT / "attempts.jsonl"),
        "report_sha256": digest(OUTPUT / "REPORT.md")})
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    dataset_entry = {"id": plan["dataset_revision"], "passed_only": True,
        "directory": str(DATASET.relative_to(ROOT / "traces")), "counts": workloads,
        "provenance_counts": plan["counts"]}
    catalog["datasets"] = [d for d in catalog["datasets"] if d["id"] != plan["dataset_revision"]] + [dataset_entry]
    relative = str((OUTPUT / "manifest.json").relative_to(ROOT / "traces"))
    entry = {"harness": "codex", "model": plan["model"], "provider": plan["provider"],
        "dataset": plan["dataset_revision"], "manifest": relative, "tasks": expected_count, "passed_only": True,
        "capture_status": manifest["capture_status"], "format": "atsuite-atg-v1"}
    catalog["runs"] = [r for r in catalog["runs"] if r["manifest"] != relative] + [entry]
    write(catalog_path, catalog)
    print(json.dumps({k: v for k, v in summary.items() if k != "evidence_sha256"}), flush=True)
    return summary


def plot_selected(rows, directory):
    """Plot only the retained successful measurements with their true task count."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assert rows and all(r["passed"] for r in rows)
    selected = [r for r in rows if r["capture_complete"]]
    directory.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for workload, color in plot_codex_bailian.COLORS.items():
        group = [r for r in selected if r["workload"] == workload]
        ax.scatter([r["D_llm_s"] for r in group], [r["S_total_MiB"] for r in group],
            s=30, c=color, alpha=.85, edgecolors="white", linewidths=.4,
            label=f"{workload} ({len(group)})")
    ax.set(xscale="log", yscale="log", xlabel="D: Total LLM API time (s)",
        ylabel="S: Cumulative state reads + writes (MiB)")
    ax.grid(color="#dddddd", linestyle=":", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.set_title(f"{len(selected)} complete successful traces; {len(rows) - len(selected)} incomplete excluded", fontsize=10)
    fig.tight_layout()
    assert sum(len(c.get_offsets()) for c in ax.collections) == len(selected)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(directory / ("state_vs_llm." + suffix), dpi=300)
    plt.close(fig)
    write(directory / "provenance.json", {"retained_successes": len(rows), "plotted": len(selected),
        "excluded_incomplete": [r["task"] for r in rows if not r["capture_complete"]],
        "model_calls_during_plotting": 0})


def report(summary, index):
    lines = ["# Successful-only collection · Codex + DeepSeek official API", "",
        "按用户要求，仅保留123条通过任务；已删除19条未通过任务及其trace、运行目录、独立输入。Filesystem62条，Retail61条。原始数据集共尝试142条；此集合经过成功结果筛选，不用于报告无偏的基准通过率。", "",
        "Source: MCPMark cd45b7f57923b9b3985467f5139927575f83141c; tau2-bench 033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f.",
        "", "| Workload | Official | Derived | Attempted | Passed |", "|---|---:|---:|---:|---:|"]
    for workload, counts in summary["dataset_counts"].items():
        rows = [r for r in index if r["workload"] == workload]
        lines.append(f"| {workload} | {counts['official']} | {counts['derived']} | {len(rows)} | {sum(r['passed'] for r in rows)} |")
    lines += ["", "The retained Filesystem cohort has33 unmodified official tasks and29 derived small-text variants. The61 retained Retail scenarios are all official originals, including their known/unknown information and branch conditions. Official train/test labels are retained. See dataset inventories for per-task provenance.",
        "", "Candidate: native Codex CLI0.167.0, deepseek-flash (DeepSeek V4.1 Flash), https://api.deepseek.com/responses, reasoning effort high. Customer simulation uses the same official provider/model with thinking disabled; its time is recorded separately and excluded from D.",
        "MCP initializes once per task and preserves tool state throughout. D is candidate HTTP wall time through full response EOF, including generation and network/service time. S sums SDK logical state reads+writes with repeated transfers counted.",
        "", f"Capture-complete: {summary['capture_complete']}; exported ATGs: {summary['atg_exported']}; eligible successful traces: {summary['cloud_eligible']}. No cloud executions were requested or performed in this batch.",
        "", "Validation: " + summary["grading"],
        "", f"Technical correction: {summary['technical_retries']} earlier attempts required the upstream substring termination rule. Superseded technical attempts and all unsuccessful task data have now been deleted under the user's cleanup instruction. Original protocol digests survive as historical identifiers; removed contents are unavailable for re-verification. Retained successful raw receipts remain unchanged. All selected Retail transcripts are checked for extra simulated turns after the first terminal token.",
        "", "Only successful tasks remain in the task inventories, trace index and measurement tables. No business-score retries or validator feedback were used. Original fixture timestamps and empty directories need preservation during any future cloud replay.",
        "", "Official references: [MCPMark](https://github.com/eval-sys/mcpmark), [tau2-bench](https://github.com/sierra-research/tau2-bench), [DeepSeek Responses](https://api-docs.deepseek.com/guides/responses_api/)."]
    failed = [r for r in index if not r["passed"]]
    if failed:
        lines += ["", "## Attempts that did not pass", "", "| Task | Reason |", "|---|---|"]
        for row in failed:
            receipt = json.loads((RAW / "formal" / row["task"] / "probe-result.json").read_text())
            reason = receipt["error"] or receipt["validation"]
            if not receipt["required_info_communicated"]:
                reason = {"required_info_communicated": False, "validation": reason}
            lines.append("| " + row["task"] + " | " + json.dumps(reason).replace("|", "\\|") + " |")
    if summary["format_errors"]:
        lines += ["", "## Executable ATG export exclusions", "", "Complete native measurements remain available for these tasks; no out-of-root paths are enabled for replay.", ""]
        lines += ["- " + r["task"] + ": " + r["error"] for r in summary["format_errors"]]
    incomplete = [r["task"] for r in index if not r["capture_complete"]]
    if incomplete:
        lines += ["", "成功任务中，下列原始trace的调用观测不完整，保留原记录，未纳入散点图或可执行云回放：", ""]
        lines += ["- " + identity for identity in incomplete]
    pair_ids = ("filesystem-official-standard-file_property-size_classification",
                "filesystem-official-easy-student_database-duplicate_name")
    pair = [r for identity in pair_ids for r in index if r["task"] == identity and r["passed"]]
    if len(pair) == 2:
        lines += ["", "## Observed official tasks with similar D and different S", "",
            "Both are unmodified official Filesystem tasks, selected before observing S/D. This pair is a post-capture illustration across different tasks, not a controlled estimate of timing stability.", "",
            "| Official task | D (s) | Cumulative S (MiB) |", "|---|---:|---:|"]
        lines += [f"| {r['task']} | {r['D_llm_s']:.3f} | {r['S_total_MiB']:.3f} |" for r in pair]
    (OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    collect()
