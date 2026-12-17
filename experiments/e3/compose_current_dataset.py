"""Archive the varied Filesystem cohort and compose the user's selected203 traces."""

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows, run as plot

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "traces"
OLD = TRACES / "codex/deepseek-v4.1-flash/three-workloads-213/2026-11-08"
NEW = TRACES / "codex/deepseek-v4.1-flash/official-first-142-v1/2026-11-09"
ARCHIVE = TRACES / "scattered/filesystem"
DATASET = TRACES / "datasets/combined-203-v1"
OUTPUT = TRACES / "codex/deepseek-v4.1-flash/combined-203-v1/2026-11-09"
MODEL = "deepseek-v4.1-flash"
COUNTS = {"Filesystem": 71, "Retail": 61, "ScientificComputation": 71}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def emit(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, value)


def index(source: Path) -> list[dict]:
    return [json.loads(line) for line in (source / "attempts.jsonl").read_text().splitlines()]


def move_with_alias(source: Path, target: Path) -> None:
    """Keep historical absolute evidence paths valid after physically archiving files."""
    if source.is_symlink():
        assert source.resolve() == target.resolve()
        return
    assert source.exists() and not target.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    source.symlink_to(target, target_is_directory=True)


def measurements(sources: list[tuple[Path, set[str], str]], destination: Path) -> None:
    """Select existing rows without recalculating their measured values."""
    destination.mkdir(parents=True, exist_ok=True)
    names = sorted({p.name for source, _, _ in sources for p in (source / "measurements").glob("*.csv")})
    for name in names:
        selected, fields = [], []
        for source, identities, provider in sources:
            path = source / "measurements" / name
            if not path.exists():
                continue
            with path.open() as stream:
                reader = csv.DictReader(stream)
                fields.extend(reader.fieldnames or [])
                selected.extend({**row, "source_model": read(source / "manifest.json")["model"],
                    "source_provider": provider} for row in reader if row.get("task") in identities)
        fields = list(dict.fromkeys([*fields, "source_model", "source_provider"]))
        with (destination / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
    with (destination / "state-accesses.jsonl").open("w") as stream:
        for source, identities, provider in sources:
            with (source / "measurements/state-accesses.jsonl").open() as incoming:
                for line in incoming:
                    row = json.loads(line)
                    if row["task"] in identities:
                        stream.write(json.dumps({**row, "source_provider": provider}) + "\n")


def main() -> None:
    catalog_path = TRACES / "catalog.json"
    if OUTPUT.exists() or ARCHIVE.exists() or DATASET.exists():
        raise FileExistsError("Preserve the existing collection; this composition runs once")
    old_plan, new_plan = read(OLD / "raw/plan.json"), read(NEW / "raw/plan.json")
    old_rows, new_rows = index(OLD), index(NEW)
    archive_tasks = [t for t in new_plan["tasks"] if t["workload"] == "Filesystem"]
    archive_ids = {t["id"] for t in archive_tasks}
    tasks = ([t for t in old_plan["tasks"] if t["workload"] == "Filesystem"]
        + [t for t in new_plan["tasks"] if t["workload"] == "Retail"]
        + [t for t in old_plan["tasks"] if t["workload"] == "ScientificComputation"])
    assert dict(Counter(t["workload"] for t in tasks)) == COUNTS
    assert len({t["id"] for t in tasks}) == 203 and len(archive_ids) == 62
    raw_new = (NEW / "raw").resolve()
    source_dataset = TRACES / "datasets/official-first-142-v1"
    original_files = [OLD / "manifest.json", OLD / "attempts.jsonl", OLD / "raw/plan.json",
        NEW / "manifest.json", NEW / "attempts.jsonl", NEW / "raw/plan.json", source_dataset / "plan.json"]
    before = {str(path): digest(path) for path in original_files}
    assert digest(OLD / "captures/shared/retail-db.json") == digest(NEW / "captures/shared/retail-db.json")

    move_with_alias(source_dataset / "filesystem", ARCHIVE / "dataset")
    for identity in sorted(archive_ids):
        move_with_alias(raw_new / "formal" / identity, ARCHIVE / "raw/formal" / identity)
        if (NEW / "captures" / identity).exists():
            move_with_alias(NEW / "captures" / identity, ARCHIVE / "captures" / identity)
    archive_rows = [r for r in new_rows if r["task"] in archive_ids]
    ARCHIVE.joinpath("attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in archive_rows))
    emit(ARCHIVE / "plan.json", {"tasks": archive_tasks, "counts": {"Filesystem": 62},
        "archived": True, "source_plan_sha256": before[str(NEW / "raw/plan.json")],
        "compatibility": "Original paths are symlinks to this archive; original bytes and captured paths are unchanged."})
    emit(ARCHIVE / "manifest.json", {"schema_version": 1, "harness": "codex", "model": "deepseek-flash",
        "provider": "deepseek-official", "dataset": "scattered-filesystem-v1", "tasks": 62,
        "workloads": {"Filesystem": 62}, "archived": True, "capture_status": "archived",
        "attempt_index": "attempts.jsonl", "captures_directory": "captures", "raw_directory": "raw",
        "task_manifest": "dataset/tasks.json", "format": "atsuite-atg-v1-with-native-evidence"})
    measurements([(NEW, archive_ids, "deepseek-official")], ARCHIVE / "measurements")
    (ARCHIVE / "README.txt").write_text("Archived varied Filesystem cohort: 62 successful tasks (33 official,29 derived).\n"
        "dataset/ contains the task definitions, inputs and graders; captures/ and raw/ retain the original traces.\n"
        "59 executable ATGs; two out-of-root-call exclusions and one incomplete observation remain in the index.\n"
        "Historical source paths are compatibility symlinks. This archive is excluded from combined-203-v1.\n")

    selected_rows, components, task_map = [], [], {t["id"]: t for t in tasks}
    for source, records, workloads, provider in ((OLD, old_rows, {"Filesystem", "ScientificComputation"}, "aliyun-bailian"),
                                                (NEW, new_rows, {"Retail"}, "deepseek-official")):
        identities = {r["task"] for r in records if r["workload"] in workloads}
        source_model = read(source / "manifest.json")["model"]
        components.append({"manifest": str((source / "manifest.json").relative_to(TRACES)),
            "workloads": sorted(workloads), "tasks": len(identities), "model": source_model,
            "provider": provider, "api_base_url": read(source / "raw/plan.json")["api_base_url"],
            "capture_plan_sha256": digest(source / "raw/plan.json")})
        for row in records:
            if row["task"] not in identities:
                continue
            assert row["business_passed"] and row["capture_complete"] and row["atg_exported"]
            identity = row["task"]
            source_case, target = source / row["directory"], OUTPUT / "captures" / identity
            target.mkdir(parents=True)
            for path in source_case.iterdir():
                if path.is_dir():
                    shutil.copytree(path, target / path.name)
                else:
                    shutil.copy2(path, target / path.name)
            raw_target = OUTPUT / "raw/formal" / identity
            raw_target.parent.mkdir(parents=True, exist_ok=True)
            raw_target.symlink_to((source / "raw/formal" / identity).resolve(), target_is_directory=True)
            selected_rows.append({**row, "directory": "captures/" + identity,
                "source_model": source_model, "source_provider": provider,
                "source_manifest": components[-1]["manifest"], "derived": task_map[identity].get("derived"),
                "source_result_sha256": digest(target / "source-result.json")})
    assert len(selected_rows) == 203 and not archive_ids.intersection(task_map)
    shared = OUTPUT / "captures/shared"
    shared.mkdir()
    shutil.copy2(NEW / "captures/shared/retail-db.json", shared / "retail-db.json")
    (OUTPUT / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected_rows))
    source_groups = [(OLD, {r["task"] for r in selected_rows if r["source_provider"] == "aliyun-bailian"}, "aliyun-bailian"),
                     (NEW, {r["task"] for r in selected_rows if r["source_provider"] == "deepseek-official"}, "deepseek-official")]
    measurements(source_groups, OUTPUT / "measurements")
    for workload, domain in (("Filesystem", "filesystem"), ("Retail", "retail"), ("ScientificComputation", "scientific")):
        subset = [t for t in tasks if t["workload"] == workload]
        emit(DATASET / domain / "tasks.json", {"workload": workload, "count": len(subset), "tasks": subset})
    (DATASET / "filesystem/inputs").symlink_to(TRACES / "datasets/easy-142/filesystem/inputs", target_is_directory=True)
    (DATASET / "scientific/inputs").symlink_to(TRACES / "datasets/scientific-71/inputs", target_is_directory=True)
    shutil.copy2(shared / "retail-db.json", DATASET / "retail/db.json")
    selection = {"dataset_revision": "combined-203-v1", "tasks": tasks, "counts": COUNTS,
        "passed_only": True, "composed_from_existing_runs": True, "components": components,
        "model_calls_during_composition": 0, "source_files": before,
        "asset_policy": "Reuse original sealed inputs and native traces; no matrix duplication or model reruns.",
        "comparison_limit": "Filesystem/scientific used Bailian; Retail used DeepSeek official API. Model API IDs, provider and capture settings remain per source; this is not a controlled provider comparison."}
    emit(DATASET / "plan.json", selection)
    emit(DATASET / "seal.json", {"plan_sha256": digest(DATASET / "plan.json")})
    emit(OUTPUT / "raw/plan.json", selection)
    emit(OUTPUT / "manifest.json", {"schema_version": 1, "harness": "codex", "model": MODEL,
        "model_label": "DeepSeek V4.1 Flash", "provider": "mixed-recorded-sources", "dataset": "combined-203-v1",
        "tasks": 203, "workloads": COUNTS, "capture_status": "complete", "passed_only": True,
        "attempt_index": "attempts.jsonl", "captures_directory": "captures", "raw_directory": "raw",
        "composed_from_existing_runs": True, "source_models": [MODEL, "deepseek-flash"],
        "components": components, "format": "atsuite-atg-v1-with-native-evidence",
        "measurements": "measurements", "comparison_limit": selection["comparison_limit"]})
    (OUTPUT / "README.txt").write_text("Current dataset: 203 successful native Codex + DeepSeek V4.1 Flash traces.\n"
        "Filesystem71: old easy-142; Retail61: latest official tasks; ScientificComputation71: old scientific suite.\n"
        "Varied new Filesystem62 archived at traces/scattered/filesystem/.\n" + selection["comparison_limit"] + "\n"
        "No model or cloud executions were performed during composition.\n")
    catalog = read(catalog_path)
    for entry in catalog["runs"]:
        if entry["manifest"] == str((NEW / "manifest.json").relative_to(TRACES)):
            entry.update(selected_workloads=["Retail"], tasks=61, source_tasks=123,
                         archived_workloads=["Filesystem"], role="source")
    catalog["datasets"].extend([
        {"id": "scattered-filesystem-v1", "directory": str((ARCHIVE / "dataset").relative_to(TRACES)),
         "counts": {"Filesystem": 62}, "archived": True},
        {"id": "combined-203-v1", "directory": str(DATASET.relative_to(TRACES)), "counts": COUNTS, "passed_only": True}])
    catalog["runs"].extend([
        {"harness": "codex", "model": "deepseek-flash", "dataset": "scattered-filesystem-v1", "tasks": 62,
         "manifest": str((ARCHIVE / "manifest.json").relative_to(TRACES)), "archived": True},
        {"harness": "codex", "model": MODEL, "dataset": "combined-203-v1", "tasks": 203,
         "manifest": str((OUTPUT / "manifest.json").relative_to(TRACES)), "composed_from_existing_runs": True,
         "passed_only": True, "capture_status": "complete", "format": "atsuite-atg-v1"}])
    catalog.update(active_dataset="combined-203-v1", active_model=MODEL,
                   active_manifest=str((OUTPUT / "manifest.json").relative_to(TRACES)))
    write(catalog_path, catalog)
    for name, checksum in before.items():
        assert digest(Path(name)) == checksum, name
    measured, excluded, evidence = load_rows(catalog_path, "codex", MODEL, "combined-203-v1")
    assert len(measured) == 203 and not excluded
    assert dict(Counter(r["workload"] for r in measured)) == COUNTS
    plot(catalog_path, OUTPUT / "figures", "codex", MODEL, "combined-203-v1")
    emit(OUTPUT / "composition-seal.json", {"model_calls": 0, "original_files_unchanged": before,
        "files": {str(p.relative_to(OUTPUT)): digest(p) for directory in (OUTPUT / "captures", OUTPUT / "measurements", OUTPUT / "figures")
                  for p in directory.rglob("*") if p.is_file()},
        "manifest_sha256": digest(OUTPUT / "manifest.json"), "index_sha256": digest(OUTPUT / "attempts.jsonl"),
        "dataset_plan_sha256": digest(DATASET / "plan.json"), "analysis_evidence": evidence})
    emit(ARCHIVE / "seal.json", {"manifest_sha256": digest(ARCHIVE / "manifest.json"),
        "plan_sha256": digest(ARCHIVE / "plan.json"), "index_sha256": digest(ARCHIVE / "attempts.jsonl")})
    note = ("当前数据集：datasets/combined-203-v1/（Filesystem71 + 新Retail61 + ScientificComputation71）。\n"
        "当前trace：codex/deepseek-v4.1-flash/combined-203-v1/2026-11-09/。\n"
        "新Filesystem62条已独立归档：scattered/filesystem/；旧路径保留兼容链接。\n"
        "以下为历史批次说明。\n\n")
    readme = TRACES / "README.txt"
    readme.write_text(note + readme.read_text())
    print(json.dumps({"dataset": str(DATASET), "traces": str(OUTPUT), "archive": str(ARCHIVE),
        "counts": COUNTS, "archived_Filesystem": 62, "model_calls": 0}), flush=True)


if __name__ == "__main__":
    main()
