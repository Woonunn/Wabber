"""Capture the retained 213 tasks with native Codex and Bailian DeepSeek V4.1 Flash."""

import argparse
import asyncio
import copy
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3 import bailian_probe, codex_gpt_oss, plot_codex_bailian
from experiments.e3.capture_model import write
from experiments.e3.codex_bailian_capture import TimedTools
from experiments.e3.convert_codex_traces import WORKSPACE, build_atg, native_decisions
from experiments.e3.factorial_selection import solution_name
from experiments.e3.manifest import digest
from experiments.e3.plot_codex_bailian import events
from experiments.e3.review_scientific_answers import reported_tensor

ROOT = Path(__file__).resolve().parents[2]
MODEL = "deepseek-v4.1-flash"
OUTPUT = ROOT / "traces/codex" / MODEL / "three-workloads-213/2026-11-08"
DATASETS = [ROOT / "traces/datasets" / name for name in ("easy-142", "scientific-71")]


def compatible_solution_name(answer: dict, calls: list[dict]) -> str:
    """Accept an unambiguous explicit JSON result inside native explanatory prose."""
    text = answer.get("text", "")
    if '"solution_tensor"' in text:
        return reported_tensor(text)
    return solution_name(answer, calls)


def prepare() -> None:
    """Freeze the same datasets and capture settings without changing prior producers."""
    if OUTPUT.exists():
        raise FileExistsError("Preserve the existing capture: " + str(OUTPUT))
    parents = []
    for directory in DATASETS:
        assert digest(directory / "plan.json") == json.loads((directory / "seal.json").read_text())["plan_sha256"]
        parents.append(json.loads((directory / "plan.json").read_text()))
    tasks = copy.deepcopy(parents[0]["tasks"] + parents[1]["tasks"])
    assert len(tasks) == len({t["id"] for t in tasks}) == 213
    assert Counter(t["workload"] for t in tasks) == dict.fromkeys(("Filesystem", "Retail", "ScientificComputation"), 71)
    science = [t for t in tasks if t["workload"] == "ScientificComputation"]
    first = [next(t for t in tasks if t["workload"] == name) for name in ("Filesystem", "Retail")]
    first += [min(science, key=lambda t: codex_gpt_oss.dimension(t["definition"])),
              max(science, key=lambda t: codex_gpt_oss.dimension(t["definition"]))]
    files = {name: checksum for parent in parents for name, checksum in parent["files"].items()}
    source_names = ["capture_codex_deepseek", "bailian_probe", "codex_gpt_oss", "codex_capture",
                    "codex_bailian_capture", "codex_api_timing", "omp_api_timing", "responses_tools",
                    "workload_pilot", "factorial_selection", "pilot_tools", "filesystem_validation",
                    "convert_codex_traces", "plot_codex_bailian", "plot_state_vs_llm", "review_scientific_answers"]
    sources = [ROOT / "experiments/e3" / (name + ".py") for name in source_names]
    sources += list((ROOT / "benchmarks/ScientificComputation/nodes/tensor_workspace").glob("*.py"))
    sources += [directory / name for directory in DATASETS for name in ("plan.json", "seal.json")]
    sources += [ROOT / "atsuite_sdk" / name for name in ("state.py", "abstract.py")]
    files.update({str(path): digest(path) for path in sources})
    for name, checksum in files.items():
        assert digest(Path(name)) == checksum, name
    staged = OUTPUT / "raw/scientific/inputs"
    staged.mkdir(parents=True)
    for path in (DATASETS[1] / "inputs").iterdir():
        codex_gpt_oss.stage_input(path, staged)
    reference = json.loads((ROOT / "results/e3-codex-qwen35-27b-easy-142/plan.json").read_text())
    plan = {key: reference[key] for key in ("api_base_url", "api_key_env", "model_settings",
                                          "retail_user_model", "codex_version", "measurement")}
    plan.update(model=MODEL, tasks=first + [t for t in tasks if t not in first], files=files,
                preflight=[], concurrency=2, numerical_threads=2, attempts_per_task=1,
                dataset_revision="easy142-scientific71-v1",
                runtime="Host independent processes; resident MCP session per case; no Docker or cloud tools.",
                grading="Original exact Filesystem/Retail checks and scientific numpy solve/residual tolerances. Accept unambiguous explicit solution_tensor JSON inside prose before numeric validation.",
                attempt_policy="One original attempt per task; no score retries or verifier feedback. Retain failures. Stop dispatch on configuration, authentication, missing receipts or incomplete observations.",
                dataset_plan_sha256={str(d / "plan.json"): digest(d / "plan.json") for d in DATASETS})
    write(OUTPUT / "raw/plan.json", plan)
    write(OUTPUT / "raw/seal.json", {"plan_sha256": digest(OUTPUT / "raw/plan.json")})
    for path in sources:
        target = OUTPUT / "producer-source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    write(OUTPUT / "manifest.json", {"schema_version": 1, "harness": "codex", "model": MODEL,
        "dataset": plan["dataset_revision"], "workloads": dict.fromkeys(("Filesystem", "Retail", "ScientificComputation"), 71),
        "capture_status": "prepared", "raw_directory": "raw", "captures_directory": "captures",
        "attempt_index": "attempts.jsonl", "contains_retries": False, "concurrency": 2,
        "tool_environment": plan["runtime"], "format": "atsuite-atg-v1-with-native-evidence"})
    (OUTPUT / "attempts.jsonl").write_text("")
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    catalog["runs"].append({"harness": "codex", "model": MODEL, "dataset": plan["dataset_revision"],
        "manifest": str((OUTPUT / "manifest.json").relative_to(ROOT / "traces")), "capture_status": "prepared", "tasks": 213})
    write(catalog_path, catalog)
    print(json.dumps({"tasks": 213, "model": MODEL, "output": str(OUTPUT), "concurrency": 2}), flush=True)


def verify_plan(identity: str | None = None) -> dict:
    """Reuse the sealed-input checks of the native worker."""
    codex_gpt_oss.OUTPUT = OUTPUT / "raw"
    plan = codex_gpt_oss.load_plan(identity)
    assert plan["model"] == MODEL and len(plan["tasks"]) == plan.get("expected_tasks", 213)
    return plan


async def worker(identity: str) -> None:
    """Run one native attempt and retain the original numerical solution artifact."""
    plan = verify_plan(identity)
    codex_gpt_oss.PilotTools = TimedTools
    codex_gpt_oss.solution_name = compatible_solution_name
    await bailian_probe.worker(OUTPUT / "raw", identity)
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    if task["workload"] == "ScientificComputation":
        import numpy as np
        from atsuite_sdk.state import get_state_runtime
        from benchmarks.ScientificComputation.nodes.tensor_workspace.implementation import tensor_workspace

        folder = OUTPUT / "raw/formal" / identity
        receipt = json.loads((folder / "probe-result.json").read_text())
        with get_state_runtime().execution("benchmarks.ScientificComputation.nodes.tensor_workspace.implementation", identity, "r"):
            names = tensor_workspace.names()
            write(folder / "final-tensors.json", {"names": names,
                "shapes": {name: list(tensor_workspace.load(name).shape) for name in names},
                "scope": "Post-capture artifact export; excluded from candidate measurements."})
            name = receipt["validation"].get("solution_tensor")
            if name in names:
                np.savez_compressed(folder / "solution.npz", solution=tensor_workspace.load(name))


async def run(limit: int | None) -> None:
    """Resume only unstarted tasks; keep every terminal result and reject interruptions."""
    plan = verify_plan()
    pending = [t for t in plan["tasks"] if not (OUTPUT / "raw/formal" / t["id"] / "probe-result.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    semaphore, stop = asyncio.Semaphore(plan["concurrency"]), asyncio.Event()

    def status(errors):
        receipts = [json.loads(p.read_text()) for p in (OUTPUT / "raw/formal").glob("*/probe-result.json")]
        write(OUTPUT / "status.json", {"updated_utc": datetime.now(UTC).isoformat(), "planned": 213,
            "completed": len(receipts), "passed": sum(r["success"] for r in receipts), "gate_errors": errors})

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            folder = OUTPUT / "raw/formal" / task["id"]
            try:
                if (folder / "started.json").exists():
                    raise RuntimeError("Preserve interrupted attempt: " + str(folder))
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.capture_codex_deepseek",
                        "worker", "--identity", task["id"], cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "CODEX_HOME": str(folder / "codex-home"),
                             "ATSUITE_SESSION_ROOT": str(folder / "session"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                if child.returncode or not (folder / "probe-result.json").exists():
                    raise RuntimeError("Worker missing final receipt: " + str(folder))
                row = json.loads((folder / "probe-result.json").read_text())
                api = events(folder / "api/llm-api-calls.jsonl")
                if any(c.get("http_status") in (400, 401, 403, 404) for c in api):
                    raise RuntimeError("API configuration gate failed: " + str(folder))
                if not row["D_complete"] or "Incomplete logical state observation" in str(row["error"]):
                    raise RuntimeError("Measurement gate failed: " + str(folder))
                print(json.dumps({"task": row["id"], "workload": row["workload"], "passed": row["success"],
                    "api_calls": row["api_calls"], "D_s": row["D_api_s"], "S_MiB": row["S_total_MiB"], "error": row["error"]}), flush=True)
                status([])
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    errors = [str(result) for result in results if isinstance(result, BaseException)]
    status(errors)
    collect()
    if errors:
        raise RuntimeError("; ".join(errors))


def export_case(task: dict, plan: dict) -> dict:
    """Convert captured native decisions without inference or tool re-execution."""
    folder = OUTPUT / "raw/formal" / task["id"]
    target = OUTPUT / "captures" / task["id"]
    target.mkdir(parents=True, exist_ok=True)
    row = json.loads((folder / "probe-result.json").read_text())
    paths = sorted(folder.glob("codex/rounds/*/rollout.jsonl"))
    requests = native_decisions(events(paths[-1]), events(folder / "api/llm-api-calls.jsonl"))
    records = events(folder / "trace/events.jsonl")
    tools = [r for r in records if r["kind"] == "tool"]
    clocks = [r for r in records if r["kind"] == "tool_timing"]
    customers = [copy.deepcopy(r) for r in records if r["kind"] == "customer_timing"]
    dialogue = [r for r in records if r["kind"] == "user_dialogue"]
    assert len(customers) == len(dialogue)
    for clock, message in zip(customers, dialogue):
        clock["dialogue"] = message
    workspace = "__no_filesystem_paths__"
    final_state = None
    if task["workload"] == "Filesystem":
        public = json.loads((folder / "public-task.json").read_text())["tasks"][0]
        workspace = public["prompt"].split("\nThe task directory is ")[-1]
        if not (target / "inputs").exists():
            shutil.copytree(task["input_dir"], target / "inputs")
        shutil.copyfile(task["verify"], target / "verify.py")
        state = {"kind": "session_files", "directory": "inputs", "workspace_binding": WORKSPACE}
        final_state = {"kind": "files_sha256", "files": {str(p.relative_to(workspace)): digest(p)
            for p in sorted(Path(workspace).rglob("*")) if p.is_file()}}
    elif task["workload"] == "Retail":
        state = {"kind": "retail_db", "file": "../shared/retail-db.json"}
        final_state = {"kind": "canonical_json_sha256", "sha256": hashlib.sha256(json.dumps(
            json.loads((folder / "final-db.json").read_text()), sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    else:
        path = DATASETS[1] / "inputs" / task["definition"]["readiness"]["inputs"]["files"][0]["name"]
        state = {"kind": "immutable_scientific_problem", "file": str(path.relative_to(ROOT / "traces")),
                 "sha256": digest(path), "path_base": "trace_catalog_root", "tool_environment_variable": "ATSUITE_SCIENTIFIC_PROBLEMS"}
        for name in ("solution.npz", "final-tensors.json"):
            if (folder / name).exists():
                shutil.copyfile(folder / name, target / name)
    payload = build_atg(requests, tools, clocks, customers, workspace, task["id"])
    write(target / "trace.atg.json", payload)
    write(target / "source-result.json", row)
    (target / "llm-requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests))
    mutators = {"write_file", "edit_file", "create_directory", "move_file"} if task["workload"] == "Filesystem" else set(task.get("mutation_family", []))
    scientific_access = task.get("definition", {}).get("tool_access", {})
    bindings = {name: {"tool": name,
        "domain": "scientific_tensors" if task["workload"] == "ScientificComputation" else task["workload"].lower(),
        "access": scientific_access.get(name, "rw") if task["workload"] == "ScientificComputation" else "rw" if name in mutators else "r"}
        for name in sorted({t["tool_name"] for t in tools})}
    write(target / "replay.json", {"schema_version": 1, "format": "atsuite-atg-v1", "task": task["id"],
        "workload": task["workload"], "harness": "codex", "model": MODEL, "trace": "trace.atg.json",
        "initial_state": state, "expected_final_state": final_state, "original_business_passed": row["success"],
        "validation": row["validation"], "measurement": payload["measurement"], "tool_bindings": bindings,
        "runtime_binding_required": True, "cloud_execution_verified": False,
        "state_policy": {"mcp": "Initialize once; retain resident state between calls.",
                         "faas": "Restore from object storage per call; persist updated state after writes."}})
    return payload["measurement"]


def collect() -> dict:
    """Reuse the measurement auditor and publish portable original-attempt traces."""
    plan = verify_plan()
    plot_codex_bailian.load_plan = lambda _: plan
    measured, summary = plot_codex_bailian.collect(OUTPUT / "raw")
    measurements = OUTPUT / "measurements"
    measurements.mkdir(exist_ok=True)
    for path in (OUTPUT / "raw").glob("*.csv"):
        shutil.copyfile(path, measurements / path.name)
    shutil.copyfile(OUTPUT / "raw/state-accesses.jsonl", measurements / "state-accesses.jsonl")
    shared = OUTPUT / "captures/shared"
    shared.mkdir(parents=True, exist_ok=True)
    database = next(name for name in plan["files"] if name.endswith("/retail/db.json"))
    shutil.copyfile(database, shared / "retail-db.json")
    tasks = {t["id"]: t for t in plan["tasks"]}
    index = []
    for row in measured:
        measurement, error = {}, None
        if row["capture_complete"]:
            try:
                measurement = export_case(tasks[row["task"]], plan)
            except (AssertionError, ValueError, KeyError, IndexError) as exc:
                error = type(exc).__name__ + ": " + str(exc)
        exported = bool(measurement)
        index.append({**row, **measurement, "business_passed": row["passed"], "retry_round": 0,
            "atg_exported": exported, "format_error": error,
            "directory": ("captures/" if exported else "raw/formal/") + row["task"],
            "capture_complete": row["capture_complete"] and exported})
    (OUTPUT / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in index))
    summary.update(planned=len(plan["tasks"]), model=MODEL, concurrency=plan["concurrency"], contains_retries=False,
        atg_exported=sum(r["atg_exported"] for r in index),
        capture_complete=sum(r["capture_complete"] for r in index),
        by_workload={workload: {"completed": sum(r["workload"] == workload for r in index),
            "passed": sum(r["workload"] == workload and r["business_passed"] for r in index),
            "capture_complete": sum(r["workload"] == workload and r["capture_complete"] for r in index)}
            for workload in ("Filesystem", "Retail", "ScientificComputation")},
        format_errors=[{"task": r["task"], "error": r["format_error"]} for r in index if r["format_error"]])
    write(OUTPUT / "summary.json", summary)
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    manifest.update(capture_status="complete" if len(index) == len(plan["tasks"]) else "in_progress", summary="summary.json", measurements="measurements")
    write(OUTPUT / "manifest.json", manifest)
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    for entry in catalog["runs"]:
        if entry["manifest"] == str((OUTPUT / "manifest.json").relative_to(ROOT / "traces")):
            entry.update(capture_status=manifest["capture_status"], format="atsuite-atg-v1", tasks=len(plan["tasks"]))
    write(catalog_path, catalog)
    print(json.dumps({k: v for k, v in summary.items() if k != "evidence_sha256"}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker", "collect"))
    parser.add_argument("--identity")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.identity))
    elif args.action == "run":
        asyncio.run(run(args.limit))
    else:
        collect()
