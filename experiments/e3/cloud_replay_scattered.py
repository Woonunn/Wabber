"""Cloud-test archived Filesystem traces with an isolated routing dataset."""

import argparse
import copy
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

from experiments.e3 import capture_codex_deepseek as capture
from experiments.e3 import convert_codex_traces as conversion
from experiments.e3.cloud_replay import PROVIDERS, ROOT, measure, write
from experiments.e3.cloud_replay_report import collect, report
from experiments.e3.cloud_replay_retail import PREVIOUS, deploy, scatter
from experiments.e3.export_codex_deepseek import error_aware_atg
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows

MODEL = "deepseek-v4.1-flash"
ARCHIVE = ROOT / "traces/scattered/filesystem"
OUTPUT = ROOT / "results/e3-codex-cloud-scattered-20261109"
COLLECTION = ROOT / "traces/codex" / MODEL / "scattered-routing-193-v1/2026-11-09"
CATALOG = ROOT / "traces/scattered-routing-193-v1.catalog.json"
IMAGE = "e3-codex-scattered:20261109"


def denied_paths_only(args: dict, source: str, target: str, rejected: set[str]) -> dict:
    """Preserve an exact captured denial, without enabling an out-of-root read."""
    try:
        return conversion.map_paths(args, source, target)
    except ValueError:
        signature = json.dumps(args, sort_keys=True)
        if signature not in rejected:
            raise
        result = copy.deepcopy(args)
        for key in conversion.PATH_FIELDS & result.keys():
            value = result[key]
            if isinstance(value, str) and (value == source or value.startswith(source + "/")):
                result[key] = target + value[len(source):]
        return result


def export_denied_case(task: dict) -> None:
    """Export two previously excluded graphs; retain every original failed call."""
    raw = COLLECTION / "raw/formal" / task["id"]
    tools = [e for e in conversion.events(raw / "trace/events.jsonl") if e["kind"] == "tool"]
    rejected = {json.dumps(e["args"], sort_keys=True) for e in tools
                if e["error"] and e["error"].startswith("Access denied - path outside allowed directories:")}
    assert rejected
    original_map = conversion.map_paths

    def rebind(args, source, target):
        with patch.object(conversion, "map_paths", original_map):
            return denied_paths_only(args, source, target, rejected)

    with patch.object(capture, "OUTPUT", COLLECTION), patch.object(capture, "MODEL", "deepseek-flash"), \
            patch.object(capture, "build_atg", error_aware_atg), patch.object(conversion, "map_paths", rebind):
        capture.export_case(task, {})
    from experiments.e3.prepare_official_142 import inventory

    write(COLLECTION / "captures" / task["id"] / "initial-input-metadata.json", inventory(Path(task["input_dir"])))


def prepare() -> dict:
    """Keep defaults untouched; compose Filesystem61 + existing Retail61/Science71."""
    if OUTPUT.exists() or COLLECTION.exists() or CATALOG.exists():
        raise FileExistsError("Preserve the existing scattered experiment")
    OUTPUT.mkdir(parents=True)
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    active = catalog_path.parent / catalog["active_manifest"]
    protected = [catalog_path, active, active.parent / "attempts.jsonl", active.parent / "raw/plan.json",
                 ROOT / "traces/datasets/combined-203-v1/filesystem/tasks.json",
                 ARCHIVE / "manifest.json", ARCHIVE / "attempts.jsonl"]
    before = {str(p): digest(p) for p in protected}
    write(OUTPUT / "original-dataset-seal.json", before)
    tasks = {t["id"]: t for t in json.loads((ARCHIVE / "dataset/tasks.json").read_text())["tasks"]}
    archive_rows = [json.loads(line) for line in (ARCHIVE / "attempts.jsonl").read_text().splitlines()]
    original_rows = [json.loads(line) for line in (active.parent / "attempts.jsonl").read_text().splitlines()]
    selected = []
    excluded = []
    for row in [r for r in original_rows if r["workload"] != "Filesystem"] + archive_rows:
        if not row["capture_complete"]:
            excluded.append({"task": row["task"], "reason": "capture_incomplete"})
            continue
        filesystem = row["workload"] == "Filesystem"
        source = ARCHIVE if filesystem else active.parent
        target = COLLECTION / "captures" / row["task"]
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = COLLECTION / "raw/formal" / row["task"]
        raw.parent.mkdir(parents=True, exist_ok=True)
        source_raw = (source / "raw/formal" / row["task"]).resolve()
        if filesystem:
            raw.mkdir()
            for p in source_raw.iterdir():
                (raw / p.name).symlink_to(p.resolve(), target_is_directory=p.is_dir())
        else:
            raw.symlink_to(source_raw, target_is_directory=True)
        if row.get("atg_exported"):
            shutil.copytree(source / row["directory"], target, copy_function=os.link)
        else:
            assert filesystem
            export_denied_case(tasks[row["task"]])
        if filesystem:
            path = target / "replay.json"
            spec = json.loads(path.read_text())
            public = json.loads((raw / "public-task.json").read_text())["tasks"][0]
            spec["workspace_source"] = public["prompt"].rsplit("The task directory is ", 1)[1]
            temporary = path.with_suffix(".json.tmp")
            write(temporary, spec)
            temporary.replace(path)
        source_model = json.loads((target / "source-result.json").read_text())["model"]
        selected.append({**row, "directory": "captures/" + row["task"], "atg_exported": True,
                         "format_error": None, "source_model": source_model,
                         "source_provider": "deepseek-official" if filesystem else row["source_provider"]})
    assert Counter(r["workload"] for r in selected) == {"Filesystem": 61, "Retail": 61, "ScientificComputation": 71}
    assert len(excluded) == 1
    (COLLECTION / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected))
    source_plan = ROOT / "traces/codex" / MODEL / "official-first-142-v1/2026-11-09/raw/plan.json"
    shutil.copy2(source_plan, COLLECTION / "raw/plan.json")
    manifest = {**json.loads(active.read_text()), "dataset": "scattered-routing-193-v1", "tasks": 193,
                "workloads": dict(Counter(r["workload"] for r in selected)),
                "source_models": [MODEL, "deepseek-flash"], "experiment_only": True,
                "components": [{"manifest": str(active.relative_to(catalog_path.parent)),
                                "workloads": ["Retail", "ScientificComputation"], "tasks": 132},
                               {"manifest": "scattered/filesystem/manifest.json", "workloads": ["Filesystem"], "tasks": 61}],
                "comparison_limit": "Archived Filesystem uses original DeepSeek official API calls; source model IDs and D remain unchanged. No task-model reruns."}
    write(COLLECTION / "manifest.json", manifest)
    entry = {"harness": "codex", "model": MODEL, "dataset": manifest["dataset"], "tasks": 193,
             "manifest": str((COLLECTION / "manifest.json").relative_to(catalog_path.parent)),
             "composed_from_existing_runs": True, "default_selection": False}
    catalog["runs"].append(entry)
    catalog.update(active_dataset=manifest["dataset"], active_manifest=entry["manifest"])
    write(CATALOG, catalog)
    rows, omitted, evidence = load_rows(CATALOG, "codex", MODEL, manifest["dataset"])
    assert len(rows) == 193 and not omitted
    rows = [{**r, "key": MODEL + "--" + r["task"]} for r in rows if r["workload"] == "Filesystem"]
    context = OUTPUT / "compact-image"
    payload = context / "replay"
    (payload / "filesystem").mkdir(parents=True)
    specs = {}
    for row in rows:
        folder = Path(row["directory"])
        spec = json.loads((folder / "replay.json").read_text())
        public = json.loads((COLLECTION / "raw/formal" / row["task"] / "public-task.json").read_text())["tasks"][0]
        spec["workspace_source"] = public["prompt"].rsplit("The task directory is ", 1)[1]
        specs[row["key"]] = spec
        fixture = tasks[row["task"]]["input_sha256"]
        shared = payload / "filesystem-shared" / fixture
        if not shared.exists():
            shutil.copytree(folder / "inputs", shared, copy_function=os.link)
        target = payload / "filesystem" / row["task"]
        target.mkdir()
        (target / "inputs").symlink_to("../../filesystem-shared/" + fixture)
    write(payload / "tasks.json", specs)
    for name in ["cloud_replay_tools.py", "atsuite_sdk/state.py"]:
        target = context / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / "experiments/e3/cloud_replay_tools.py" if name == "cloud_replay_tools.py" else ROOT / name, target)
    (context / "Dockerfile").write_text("FROM e3-codex-replay:20261109-final\nCOPY replay /app/replay\n"
                                       "COPY cloud_replay_tools.py /app/cloud_replay_tools.py\n"
                                       "COPY atsuite_sdk/state.py /app/atsuite_sdk/state.py\n")
    write(OUTPUT / "selection.json", {"rows": rows, "excluded": excluded, "source_sha256": evidence,
          "cloud_replays_planned": 122, "model_calls": 0, "catalog": str(CATALOG),
          "policy": "61 complete successful archived traces, including two audited original access denials. Original full-snapshot backend; real cloud tools and original waits."})
    producer = OUTPUT / "producer-source"
    producer.mkdir()
    for name in ["cloud_replay_scattered.py", "cloud_replay.py", "cloud_replay_report.py", "cloud_replay_tools.py", "cloud_replay_retail.py"]:
        shutil.copy2(ROOT / "experiments/e3" / name, producer / name)
    write(OUTPUT / "selection-seal.json", {"selection_sha256": digest(OUTPUT / "selection.json"),
          "payload_sha256": digest(payload / "tasks.json"),
          "source_sha256": {str(p): digest(p) for p in producer.iterdir()}})
    verify_defaults()
    return {"cloud_traces": len(rows), "cloud_executions": 122, "routing_tasks": 193, "excluded": excluded}


def verify_defaults() -> dict:
    """Prove the user's original catalog and Filesystem selection remain intact."""
    expected = json.loads((OUTPUT / "original-dataset-seal.json").read_text())
    actual = {p: digest(Path(p)) for p in expected}
    assert actual == expected, "Original dataset changed during the experiment"
    result = {"original_dataset_unchanged": True, "files_sha256": actual,
              "method": "Experiment-local --catalog; the default dataset was never replaced."}
    write(OUTPUT / "dataset-restoration.json", result)
    return result


def run(phase: str, concurrency: int) -> dict:
    """Bound admission and preserve failed receipts, without replaying completed jobs."""
    selection = json.loads((OUTPUT / "selection.json").read_text())
    seal = json.loads((OUTPUT / "selection-seal.json").read_text())
    assert digest(OUTPUT / "selection.json") == seal["selection_sha256"]
    assert digest(OUTPUT / "compact-image/replay/tasks.json") == seal["payload_sha256"]
    for path, expected in {**selection["source_sha256"], **seal["source_sha256"]}.items():
        assert digest(Path(path)) == expected, path
    rows = selection["rows"]
    assert len(rows) == 61
    if phase == "preflight":
        names = ["filesystem-official-standard-file_property-time_classification",
                 "filesystem-official-standard-votenet-debugging", "filesystem-derived-001",
                 "filesystem-official-standard-folder_structure-structure_analysis"]
        rows = [r for r in rows if r["task"] in names]
        assert len(rows) == len(names)
    else:
        checked = json.loads((OUTPUT / "preflight/summary.json").read_text())
        assert checked["planned"] == checked["completed"] == checked["passed"] == 8
    destination = OUTPUT / phase
    destination.mkdir(exist_ok=False)
    deployments = json.loads((OUTPUT / "deployments.json").read_text())
    outcomes = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        jobs = [pool.submit(measure, row, provider, deployments["Filesystem:" + provider], destination,
                            skip_waits=phase == "preflight") for row in rows for provider in PROVIDERS]
        for job in as_completed(jobs):
            result = job.result()
            outcomes.append(result)
            print(json.dumps({k: result.get(k) for k in ["key", "provider", "success", "latency_s", "error"]}), flush=True)
            write(destination / "status.json", {"planned": len(jobs), "completed": len(outcomes),
                                               "passed": sum(r["success"] for r in outcomes)})
            if not result["success"]:
                for pending in jobs:
                    pending.cancel()
                break
    outcomes = [json.loads(p.read_text()) for p in destination.glob("*/*/result.json")]
    summary = {"planned": len(rows) * 2, "completed": len(outcomes), "passed": sum(r["success"] for r in outcomes),
               "skip_waits": phase == "preflight", "model_calls": 0}
    write(destination / "summary.json", summary)
    verify_defaults()
    return summary


def main() -> None:
    """Run one auditable cloud stage; routing uses the existing CLI unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "deploy", "preflight", "formal", "collect", "report", "verify-defaults"])
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if args.action == "prepare":
        result = prepare()
    elif args.action == "deploy":
        result = deploy(output=OUTPUT, image_tag=IMAGE, workload="Filesystem", prefix="e3scattered")
    elif args.action in {"preflight", "formal"}:
        result = run(args.action, args.concurrency)
    elif args.action == "collect":
        result = collect(OUTPUT, "formal")
    elif args.action == "report":
        result = report(OUTPUT, "formal")
        rows = json.loads((OUTPUT / "formal/priced.json").read_text())["records"]
        pairs = {}
        for r in rows:
            pairs.setdefault(r["key"], {})[r["provider"]] = r
        plotted = []
        for key, pair in pairs.items():
            fc, session = [pair[p] for p in PROVIDERS]
            if not fc["success"] or not session["success"]:
                continue
            plotted.append({**fc, "winner": "ali_fc" if fc["cost"]["total_cny"] < session["cost"]["total_cny"] else "ali_agentrun",
                            "rho_MiB_s": fc["S_total_MiB"] / fc["D_llm_s"]})
        assert len(plotted) == 61
        scatter(plotted, OUTPUT / "formal/report")
    else:
        result = verify_defaults()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
