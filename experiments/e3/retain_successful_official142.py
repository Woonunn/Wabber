"""Apply the user's successful-only selection to this completed capture and dataset."""

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from experiments.e3.capture_model import write
from experiments.e3.capture_official_142 import OUTPUT as RAW, ROOT
from experiments.e3.export_official_142 import OUTPUT
from experiments.e3.manifest import digest
from experiments.e3.prepare_official_142 import OUTPUT as DATASET


def retain():
    plan = json.loads((RAW / "plan.json").read_text())
    dataset = json.loads((DATASET / "plan.json").read_text())
    assert len(plan["tasks"]) == 142 and not plan.get("passed_only")
    rows = {p.parent.name: json.loads(p.read_text()) for p in (RAW / "formal").glob("*/probe-result.json")}
    assert len(rows) == 142 and set(rows) == {t["id"] for t in plan["tasks"]}
    passed = {identity for identity, row in rows.items() if row["success"]}
    failed = set(rows) - passed
    assert len(passed) == 123 and len(failed) == 19
    assert all(rows[i]["D_complete"] and rows[i]["validation"]["ok"] for i in passed)
    capture_hash, dataset_hash = digest(RAW / "plan.json"), digest(DATASET / "plan.json")
    receipt_hashes = {i: digest(RAW / "formal" / i / "probe-result.json") for i in passed}
    patch_path = RAW / "termination-patch.json"
    patch = json.loads(patch_path.read_text())
    original_patch_hash = digest(patch_path)
    retry_ids = {r["task"] for r in patch["archived_attempts"]}
    selected = [t for t in plan["tasks"] if t["id"] in passed]
    template_paths = {Path(t["verify"]).parent for t in selected if t["workload"] == "Filesystem"}

    for task in plan["tasks"]:
        if task["id"] not in failed:
            continue
        for parent in (RAW / "formal", OUTPUT / "captures"):
            path = parent / task["id"]
            assert path.parent == parent and path.is_relative_to(ROOT)
            if path.exists():
                shutil.rmtree(path)
        if task["workload"] == "Filesystem":
            if task["derived"]:
                inputs = Path(task["input_dir"])
                assert inputs.is_relative_to(DATASET / "filesystem/derived-inputs")
                shutil.rmtree(inputs)
                check = DATASET / "filesystem/checks" / ("derived-" + task["id"].rsplit("-", 1)[1] + ".log")
                check.unlink(missing_ok=True)
            template = Path(task["verify"]).parent
            if template not in template_paths and template.exists():
                assert template.is_relative_to(DATASET / "filesystem/templates")
                shutil.rmtree(template)
    for path in (RAW / "technical-attempts", OUTPUT / "technical-captures", OUTPUT / "measurements", OUTPUT / "figures"):
        if path.exists():
            shutil.rmtree(path)
    for name in ("summary.json", "attempts.jsonl", "REPORT.md", "conversion-seal.json", "manifest.json"):
        (OUTPUT / name).unlink(missing_ok=True)
    for path in [*RAW.glob("*.csv"), RAW / "state-accesses.jsonl", RAW / "summary.json", RAW / "temporary-cache-cleanup.json"]:
        path.unlink(missing_ok=True)
    for path in (ROOT / "results/e3-official142-preparation").glob("interim-export*.log"):
        path.unlink()

    for domain in ("filesystem", "retail"):
        tasks = [t for t in selected if t["workload"].lower() == domain]
        write(DATASET / domain / "tasks.json", {"count": len(tasks), "passed_only": True, "tasks": tasks})
        csv_path = DATASET / domain / "inventory.csv"
        with csv_path.open() as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            inventory = [row for row in reader if row["id"] in passed]
        with csv_path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(inventory)
    audit_path = DATASET / "retail-reference-audit.json"
    source_ids = {t["source_task_id"] for t in selected if t["workload"] == "Retail"}
    write(audit_path, [r for r in json.loads(audit_path.read_text()) if r["id"] in source_ids])
    counts = {w: {"official": sum(t["workload"] == w and not t["derived"] for t in selected),
                  "derived": sum(t["workload"] == w and t["derived"] for t in selected)}
              for w in ("Filesystem", "Retail")}
    selection = {"requested_by_user": True, "originally_attempted": 142, "retained": 123, "deleted": 19,
        "deleted_by_workload": dict(Counter(rows[i]["workload"] for i in failed)),
        "counts": counts, "retained_task_ids": sorted(passed), "original_capture_plan_sha256": capture_hash,
        "original_dataset_plan_sha256": dataset_hash, "original_runtime_patch_sha256": original_patch_hash,
        "technical_retries_before_selection": len(retry_ids),
        "policy": "Keep one selected validated successful attempt per task. User requested deletion of unsuccessful tasks, their runtime/trace directories and exclusive inputs; superseded technical attempts were also removed. Original protocol digests remain as historical identifiers; removed contents cannot be re-verified."}
    dataset.update(tasks=selected, passed_only=True, counts=counts, original_counts=dataset["counts"],
        originally_attempted=142, deleted_unsuccessful=19, original_selection=dataset["selection"],
        selection="User-requested successful-only subset. Success-conditioned profiling collection; not an unbiased benchmark score.")
    dataset["files"] = {name: digest(Path(name)) for name in dataset["files"] if Path(name).exists()}
    dataset["files"][str(Path(__file__).resolve())] = digest(Path(__file__))
    write(DATASET / "selection.json", selection)
    dataset["files"][str(DATASET / "selection.json")] = digest(DATASET / "selection.json")
    write(DATASET / "plan.json", dataset)
    write(DATASET / "seal.json", {"plan_sha256": digest(DATASET / "plan.json")})
    plan.update(tasks=selected, passed_only=True, counts=counts, originally_attempted=142,
        deleted_unsuccessful=19, source_capture_plan_sha256=capture_hash,
        original_dataset_plan_sha256=dataset_hash, dataset_plan_sha256=digest(DATASET / "plan.json"),
        files={**dataset["files"], str(DATASET / "plan.json"): digest(DATASET / "plan.json"),
               str(DATASET / "seal.json"): digest(DATASET / "seal.json")})
    write(RAW / "selection.json", selection)
    write(RAW / "plan.json", plan)
    write(RAW / "seal.json", {"plan_sha256": digest(RAW / "plan.json")})
    patch.update(archived_attempts=[], technical_retry_count=len(retry_ids),
        retained_retry_task_ids=sorted(retry_ids & passed), superseded_attempts_deleted_by_user=True)
    write(patch_path, patch)
    write(RAW / "status.json", {"planned": 123, "completed": 123, "successes": 123,
        "originally_attempted": 142, "deleted_unsuccessful": 19, "gate_errors": [], "passed_only": True})
    for identity, checksum in receipt_hashes.items():
        assert digest(RAW / "formal" / identity / "probe-result.json") == checksum, identity
    assert {p.name for p in (RAW / "formal").iterdir()} == passed
    assert all(not (OUTPUT / "captures" / identity).exists() for identity in failed)
    print(json.dumps(selection), flush=True)


if __name__ == "__main__":
    retain()
