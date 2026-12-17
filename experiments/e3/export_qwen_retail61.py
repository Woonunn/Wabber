"""Publish only successful Qwen Retail61 attempts, without model calls."""

import json
import shutil
from pathlib import Path

from experiments.e3 import capture_codex_deepseek as capture
from experiments.e3 import codex_gpt_oss, export_official_142 as adapter, plot_codex_bailian
from experiments.e3.capture_model import write
from experiments.e3.capture_qwen_retail61 import DATASET as SOURCE, MODEL, OUTPUT, RAW, ROOT
from experiments.e3.export_codex_deepseek import error_aware_atg
from experiments.e3.manifest import digest
from experiments.e3.pilot_tools import source_imports
from experiments.e3.plot_trace_state_vs_llm import run as plot
from experiments.e3.prepare_workload_71 import PILOT

DATASET = ROOT / "traces/datasets/retail-official61-qwen-passed-v1"
REVISION = "retail-official61-qwen-passed-v1"


def retain() -> dict:
    """Remove unsuccessful task definitions after all61 single attempts finish."""
    plan = json.loads((RAW / "plan.json").read_text())
    assert digest(RAW / "plan.json") == json.loads((RAW / "seal.json").read_text())["plan_sha256"]
    if plan.get("passed_only"):
        return plan
    progress = json.loads((RAW / "progress.json").read_text())
    assert len(progress["processed"]) == len(set(progress["processed"])) == 61
    passed = set(progress["passed"])
    for folder in (RAW / "formal").iterdir():
        if folder.name not in passed:
            assert folder.name in progress["processed"]
            shutil.rmtree(folder)
    assert passed == {p.parent.name for p in (RAW / "formal").glob("*/probe-result.json")}
    assert all(json.loads(p.read_text())["success"] for p in (RAW / "formal").glob("*/probe-result.json"))
    original_hash = digest(RAW / "plan.json")
    plan.update(tasks=[t for t in plan["tasks"] if t["id"] in passed], passed_only=True,
        source_capture_plan_sha256=original_hash, originally_attempted=61,
        discarded_unsuccessful=progress["discarded"], counts={"Retail": len(passed)}, dataset_revision=REVISION)
    assert len(plan["tasks"]) + progress["discarded"] == 61
    DATASET.mkdir(parents=True)
    selection = {"attempted": 61, "retained": len(passed), "discarded": progress["discarded"],
        "billing_interrupted_attempts": progress.get("billing_interrupted_attempts", 0),
        "billing_restarted_tasks_retained": sorted(set(progress.get("billing_restart_ids", [])) & passed),
        "failed_traces_retained": 0, "retained_task_ids": sorted(passed),
        "source_capture_plan_sha256": original_hash,
        "policy": "No business-score retries. Four API billing interruptions were restarted after the user confirmed recharge. Unsuccessful raw traces/runtime folders deleted immediately; existing DeepSeek source tasks unchanged. This is a success-selected collection."}
    plan["billing_interrupted_attempts"] = progress.get("billing_interrupted_attempts", 0)
    write(DATASET / "tasks.json", {"workload": "Retail", "count": len(passed), "tasks": plan["tasks"]})
    write(DATASET / "selection.json", selection)
    write(DATASET / "plan.json", {"dataset_revision": REVISION, "tasks": plan["tasks"],
        "counts": {"Retail": len(passed)}, "passed_only": True,
        "source_dataset": str(SOURCE / "plan.json"), "source_plan_sha256": plan["source_dataset_plan_sha256"]})
    write(DATASET / "seal.json", {"plan_sha256": digest(DATASET / "plan.json")})
    write(RAW / "selection.json", selection)
    plan["files"].update({str(DATASET / name): digest(DATASET / name)
        for name in ("tasks.json", "selection.json", "plan.json", "seal.json")})
    write(RAW / "plan.json", plan)
    write(RAW / "seal.json", {"plan_sha256": digest(RAW / "plan.json")})
    (RAW / "progress.json").unlink()
    return plan


def collect() -> dict:
    plan = retain()
    codex_gpt_oss.OUTPUT = RAW
    codex_gpt_oss.load_plan()
    plot_codex_bailian.load_plan = lambda _: plan
    original_digest = plot_codex_bailian.digest
    plot_codex_bailian.digest = lambda path: (plan["source_capture_plan_sha256"]
        if path == RAW / "plan.json" else original_digest(path))
    try:
        measured, summary = plot_codex_bailian.collect(RAW)
    finally:
        plot_codex_bailian.digest = original_digest
    assert len(measured) == len(plan["tasks"]) and all(r["passed"] for r in measured)
    shared = OUTPUT / "captures/shared"
    shared.mkdir(parents=True, exist_ok=True)
    database = PILOT / "sources/tau2-bench/data/tau2/domains/retail/db.json"
    shutil.copy2(database, shared / "retail-db.json")
    source_imports(PILOT)
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools
    toolkit = RetailTools(RetailDB.load(str(database)))
    adapter.RAW, adapter.OUTPUT = RAW, OUTPUT
    capture.OUTPUT, capture.MODEL, capture.build_atg = OUTPUT, MODEL, error_aware_atg
    tasks = {t["id"]: t for t in plan["tasks"]}
    billing_restarted = set(json.loads((RAW / "selection.json").read_text())["billing_restarted_tasks_retained"])
    index = []
    for row in measured:
        measurement, error = {}, None
        if row["capture_complete"]:
            try:
                measurement = adapter.export_case(tasks[row["task"]], plan)
                replay_path = OUTPUT / "captures" / row["task"] / "replay.json"
                replay = json.loads(replay_path.read_text())
                for name, binding in replay["tool_bindings"].items():
                    binding["access"] = ("stateless" if name in {"calculate", "transfer_to_human_agents"} else
                        "rw" if getattr(toolkit.tools[name], "__mutates_state__", False) else "r")
                write(replay_path, replay)
            except (AssertionError, ValueError, KeyError, IndexError) as exc:
                error = type(exc).__name__ + ": " + str(exc)
        exported = bool(measurement) and error is None
        index.append({**row, **measurement, "business_passed": True, "derived": False,
            "billing_restarted": row["task"] in billing_restarted,
            "source_task_id": tasks[row["task"]]["source_task_id"], "atg_exported": exported,
            "format_error": error, "cloud_eligible": exported,
            "directory": ("captures/" if exported else "raw/formal/") + row["task"]})
    (OUTPUT / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    measurements = OUTPUT / "measurements"
    measurements.mkdir(exist_ok=True)
    for path in [*RAW.glob("*.csv"), RAW / "state-accesses.jsonl"]:
        shutil.copy2(path, measurements / path.name)
    summary.update(planned=len(index), originally_attempted=61, retained=len(index),
        discarded_unsuccessful=plan["discarded_unsuccessful"], failed_traces_retained=0,
        billing_interrupted_attempts=plan["billing_interrupted_attempts"], business_score_retries=0,
        passed_only=True, provider=plan["provider"], model=MODEL, dataset=REVISION,
        selection_plan_sha256=digest(RAW / "plan.json"), grading=plan["grading"],
        atg_exported=sum(r["atg_exported"] for r in index),
        format_errors=[{"task": r["task"], "error": r["format_error"]} for r in index if r["format_error"]])
    write(OUTPUT / "summary.json", summary)
    write(RAW / "summary.json", summary)
    write(OUTPUT / "manifest.json", {"schema_version": 1, "harness": "codex", "model": MODEL,
        "provider": plan["provider"], "dataset": REVISION, "tasks": len(index), "workloads": {"Retail": len(index)},
        "capture_status": "complete", "passed_only": True, "originally_attempted": 61,
        "discarded_unsuccessful": plan["discarded_unsuccessful"], "failed_traces_retained": 0,
        "attempt_index": "attempts.jsonl", "raw_directory": "raw", "captures_directory": "captures",
        "measurements": "measurements", "summary": "summary.json", "contains_retries": bool(plan["billing_interrupted_attempts"]),
        "billing_interrupted_attempts": plan["billing_interrupted_attempts"], "business_score_retries": 0,
        "selection": "raw/selection.json", "billing_recovery": "raw/billing-recovery.json",
        "format": "atsuite-atg-v1-with-native-evidence", "grading": plan["grading"]})
    write(OUTPUT / "status.json", {"planned": len(index), "originally_attempted": 61,
        "passed": len(index), "discarded": plan["discarded_unsuccessful"], "complete": True,
        "failed_traces_retained": 0})
    catalog_path = ROOT / "traces/catalog.json"
    previous_catalog = OUTPUT / "producer-source/previous_catalog.json"
    if not previous_catalog.exists():
        previous_catalog.parent.mkdir(exist_ok=True)
        shutil.copy2(catalog_path, previous_catalog)
    catalog = json.loads(catalog_path.read_text())
    relative = str((OUTPUT / "manifest.json").relative_to(ROOT / "traces"))
    catalog["datasets"] = [d for d in catalog["datasets"] if d["id"] != REVISION] + [{"id": REVISION,
        "directory": str(DATASET.relative_to(ROOT / "traces")), "counts": {"Retail": len(index)}, "passed_only": True}]
    catalog["runs"] = [r for r in catalog["runs"] if r["manifest"] != relative] + [{"harness": "codex", "model": MODEL,
        "provider": plan["provider"], "dataset": REVISION, "manifest": relative, "tasks": len(index),
        "capture_status": "complete", "passed_only": True, "default_selection": False}]
    write(catalog_path, catalog)
    if any(r["capture_complete"] and r["atg_exported"] for r in index):
        plot(catalog_path, OUTPUT / "figures", "codex", MODEL, REVISION)
    (OUTPUT / "README.txt").write_text(f"Codex + Qwen3.5-27B: attempted61 official Retail tasks, retained{len(index)}, discarded{plan['discarded_unsuccessful']}.\n"
        "Failed traces and runtime folders were deleted. No business-score retries. Four billing interruptions were restarted after user-confirmed recharge; interrupted traces were deleted. Original DeepSeek tasks/captures unchanged.\n"
        "Candidate uses Bailian, thinking enabled,16k output cap. Customer simulator and task scenarios match the DeepSeek official Retail cohort.\n"
        + plan["grading"] + "\nNo cloud executions performed.\n")
    producer = OUTPUT / "producer-source"
    producer.mkdir(exist_ok=True)
    for path in (Path(__file__), ROOT / "experiments/e3/capture_qwen_retail61.py"):
        shutil.copy2(path, producer / path.name)
    write(OUTPUT / "conversion-seal.json", {"model_calls_during_export": 0,
        "source_plan_sha256": digest(RAW / "plan.json"),
        "files": {str(p.relative_to(OUTPUT)): digest(p) for directory in (OUTPUT / "captures", measurements, producer, OUTPUT / "figures")
                  for p in directory.rglob("*") if p.is_file()},
        "manifest_sha256": digest(OUTPUT / "manifest.json"), "index_sha256": digest(OUTPUT / "attempts.jsonl"),
        "summary_sha256": digest(OUTPUT / "summary.json")})
    print(json.dumps({k: v for k, v in summary.items() if k != "evidence_sha256"}), flush=True)
    return summary


if __name__ == "__main__":
    collect()
