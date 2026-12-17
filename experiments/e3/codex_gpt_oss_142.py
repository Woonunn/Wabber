"""Run only the authorized 71 Filesystem and 71 Retail cases with native Codex/GPT-OSS."""

import argparse
import asyncio
import csv
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/e3-codex-gpt-oss-142"

from experiments.e3 import codex_gpt_oss as capture
from experiments.e3.capture_model import write
from experiments.e3.manifest import digest


def select_tasks(tasks: list[dict]) -> list[dict]:
    """Restrict this batch to the two requested domains before any model call."""
    selected = [t for t in tasks if t["workload"] in {"Filesystem", "Retail"}]
    if Counter(t["workload"] for t in selected) != {"Filesystem": 71, "Retail": 71}:
        raise ValueError("Exactly 71 existing tasks in each requested domain are required")
    if len({t["id"] for t in selected}) != 142:
        raise ValueError("Task IDs must be unique")
    return selected


def prepare() -> None:
    """Freeze a new 142-task plan; do not alter or bypass the old scientific launch gate."""
    output = capture.OUTPUT
    if (output / "plan.json").exists():
        raise FileExistsError("Preserve this sealed batch")
    parent_path = ROOT / "results/e3-codex-gpt-oss/plan.json"
    parent = json.loads(parent_path.read_text())
    tasks = select_tasks(parent["tasks"])
    numerical_names = {t["definition"]["readiness"]["inputs"]["files"][0]["name"]
                       for t in parent["tasks"] if t["workload"] == "ScientificComputation"}
    files = {p: sha for p, sha in parent["files"].items() if Path(p).name not in numerical_names}
    for source in (Path(__file__), Path(capture.__file__),
                   ROOT / "results/e3-factorial-selection/filesystem-server/package-lock.json",
                   ROOT / "results/e3-factorial-selection/filesystem-server/node_modules/@modelcontextprotocol/server-filesystem/dist/index.js"):
        files[str(source.resolve())] = digest(source)
    for source, expected in files.items():
        if digest(Path(source)) != expected:
            raise ValueError("Changed source or task asset: " + source)
    plan = {**parent, "tasks": tasks, "preflight": [], "files": files,
            "scope": "User explicitly excludes ScientificComputation for GPT-OSS and authorizes Filesystem71 + Retail71.",
            "parent_plan_sha256": digest(parent_path),
            "gate": "Scientific preflight is historical evidence and does not gate this separately authorized "
                    "two-domain batch. The first Filesystem and Retail cases check live integration.",
            "attempts": "One attempt per task, retaining business failures. No score-driven repair or repeat. "
                        "HTTP retries and every generation round remain in timing records."}
    output.mkdir(parents=True, exist_ok=True)
    write(output / "plan.json", plan)
    write(output / "seal.json", {"plan_sha256": digest(output / "plan.json")})
    print(json.dumps({"tasks": len(tasks), "workloads": dict(Counter(t["workload"] for t in tasks)), "output": str(output)}))


def summarize() -> None:
    """Export each real API attempt and audit task totals without inference."""
    output = capture.OUTPUT
    plan = capture.load_plan()
    plan_sha = digest(output / "plan.json")
    rows, calls = [], []
    for task in plan["tasks"]:
        folder = output / "formal" / task["id"]
        receipt = folder / "result.json"
        if not receipt.exists():
            continue
        row = json.loads(receipt.read_text())
        assert row["plan_sha256"] == plan_sha and row["workload"] == task["workload"]
        path = folder / "api/llm-api-calls.jsonl"
        attempts = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        assert len(attempts) == row["api_calls"]
        if attempts:
            assert math.isclose(sum(c["duration_s"] for c in attempts), row["D_api_s"], abs_tol=1e-8)
        for c in attempts:
            assert c["ended_ns"] >= c["started_ns"] > 0
            meta = c.get("response_metadata", {})
            assert meta.get("model", capture.MODEL) == capture.MODEL
            usage = meta.get("usage", {})
            calls.append({"task_id": row["id"], "workload": row["workload"], "round": c["round"],
                          "attempt": c["attempt"], "duration_s": c["duration_s"], "started_utc": c["started_utc"],
                          "ended_utc": c["ended_utc"], "http_status": c["http_status"],
                          "response_complete": c["stream_complete"], "response_id": meta.get("id"),
                          "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                          "reported_cost_usd": usage.get("cost")})
        rows.append(row)
    fields = ["task_id", "workload", "round", "attempt", "duration_s", "started_utc", "ended_utc",
              "http_status", "response_complete", "response_id", "input_tokens", "output_tokens", "reported_cost_usd"]
    with (output / "llm-rounds.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(calls)
    with (output / "points.csv").open("w") as stream:
        fields = ["id", "workload", "D_api_s", "D_complete", "S_total_MiB", "api_calls", "tool_calls", "passed", "error"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r[k] for k in fields if k in r}, "passed": r["validation"]["ok"], "error": json.dumps(r["error"])})
    summary = {"planned": 142, "completed": len(rows), "passed": sum(r["validation"]["ok"] for r in rows),
               "errors": sum(r["error"] is not None for r in rows), "timing_complete": sum(r["D_complete"] for r in rows),
               "api_attempts": len(calls), "known_response_cost_usd": sum(c["reported_cost_usd"] or 0 for c in calls),
               "attempts_without_reported_cost": sum(c["reported_cost_usd"] is None for c in calls),
               "cost_note": "Candidate API response usage.cost only; missing cost is unknown. Retail customer "
                            "simulation is separate and not included in this candidate cost or D.",
               "by_workload": {name: {"completed": sum(r["workload"] == name for r in rows),
                    "passed": sum(r["workload"] == name and r["validation"]["ok"] for r in rows)} for name in ("Filesystem", "Retail")}}
    write(output / "summary.json", summary)
    print(json.dumps(summary))


def prepare_fixed(output: Path | None = None) -> Path:
    """Seal the corrected implementation separately, preserving measured inputs and receipts."""
    output = (output or ROOT / "results/e3-codex-gpt-oss-142-fixed").resolve()
    if output.exists():
        raise FileExistsError("Preserve the existing corrected experiment")
    parent_path = OUTPUT / "plan.json"
    if digest(parent_path) != json.loads((OUTPUT / "seal.json").read_text())["plan_sha256"]:
        raise ValueError("Original experiment seal changed")
    parent = json.loads(parent_path.read_text())
    archive = ROOT / "results/e3-offline-fixes-20261108/original-source/SOURCE_MAP.json"
    originals = {row["source"]: row for row in json.loads(archive.read_text())["files"]}
    files = dict(parent["files"])
    for name, expected in files.items():
        if digest(Path(name)) != expected:
            saved = originals.get(name)
            if not saved or digest(Path(saved["archive"])) != expected:
                raise ValueError("Changed asset without a matching original: " + name)
            files[name] = digest(Path(name))
    cohort = ROOT / "results/e3-workload-71-fixed"
    provenance = cohort / "provenance.json"
    if digest(provenance) != json.loads((cohort / "seal.json").read_text())["provenance_sha256"]:
        raise ValueError("Corrected collection seal changed")
    fixed = select_tasks([t for domain in ("filesystem", "retail")
                          for t in json.loads((cohort / domain / "tasks.json").read_text())["tasks"]])
    lookup = {task["id"]: task for task in fixed}
    tasks = [lookup[task["id"]] for task in parent["tasks"]]
    for old, new in zip(parent["tasks"], tasks):
        key = "official_task" if old["workload"] == "Retail" else "input_sha256"
        if old[key] != new[key] or old.get("prompt") != new.get("prompt"):
            raise ValueError("Correction changed a task input or prompt")
    files.update(json.loads(provenance.read_text())["files"])
    for source in (Path(__file__), provenance, cohort / "seal.json",
                   ROOT / "experiments/e3/responses_tools.py", ROOT / "experiments/e3/filesystem_validation.py",
                   ROOT / "benchmarks/DataSciBench/langgraph_agent/model_client.py"):
        files[str(source.resolve())] = digest(source)
    for source, expected in files.items():
        if digest(Path(source)) != expected:
            raise ValueError("Corrected asset changed: " + source)
    output.mkdir(parents=True)
    for name in list(files):
        source = Path(name)
        if source.suffix == ".py" and source.is_relative_to(ROOT) and not source.is_relative_to(ROOT / "results"):
            snapshot = output / "producer-source" / source.relative_to(ROOT)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, snapshot)
            files[str(snapshot)] = digest(snapshot)
    plan = {**parent, "tasks": tasks, "files": files, "parent_plan_sha256": digest(parent_path),
        "input_verification": "Same 142 task IDs, Retail scenarios, Filesystem prompts and fixture hashes; "
                              "corrected verifiers and runtime sources have separate hashes.",
        "gate": "Stop on the first runtime, compatibility or incomplete-capture failure. Business "
                "failures remain recorded and do not stop the batch. No inference performed by prepare-fixed.",
        "runtime_fixes": {"customer": "Plain text, no response_format; empty/truncated output fails without semantic retries.",
            "tool_protocol": "Declared namespace/function names translated bijectively to flat Responses functions; "
                             "history and SSE items reversed; arguments/call IDs preserved; no generated-name repair.",
            "filesystem": "filesystem-contract-v2; accept any valid 30-character match; verify original input integrity.",
            "capture": "Retain native errors, Retry-After, attempt-timing coverage, response-stream coverage and final Retail DB."}}
    write(output / "plan.json", plan)
    write(output / "seal.json", {"plan_sha256": digest(output / "plan.json")})
    print(json.dumps({"output": str(output), "tasks": len(tasks), "api_calls": 0,
                      "plan_sha256": digest(output / "plan.json")}))
    return output


if __name__ == "__main__":
    os.environ["E3_CODEX_OSS_OUTPUT"] = str(OUTPUT)
    capture.OUTPUT = OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "prepare-fixed", "run", "summarize"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "prepare-fixed":
        prepare_fixed()
    elif args.action == "summarize":
        summarize()
    else:
        try:
            asyncio.run(capture.batch("formal", args.limit, stop_on_failure=True))
        finally:
            summarize()
