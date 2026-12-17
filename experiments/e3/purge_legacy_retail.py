"""Permanently remove retired retail-easy task artifacts from local experiments."""

import csv
import io
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

from experiments.e3.capture_model import write
from experiments.e3.manifest import digest

ROOT = Path(__file__).resolve().parents[2]
RETIRED = re.compile(r"retail-easy-\d+")
SKIP = {".git", "node_modules", "site-packages", ".venv", "__pycache__", "codex-home", "dsh-home", ".cache"}
DROP = object()
IDENTITY = {"id", "task", "task_id", "arrival_id", "request_id", "key"}


def is_retired_deployment(key: str, deployment: dict) -> bool:
    """Keep official Retail environments, even inside a mixed historical cohort."""
    return key.startswith('Retail:') and deployment.get('name', '').startswith((
        'e3dsh-retail-20261111-', 'e3dshaws-retail-20261111-',
        'e3dshaws_retail_20261111-', 'e3codex-retail-'))


def strip_retired(value):
    """Remove entire retired records, including namespaced IDs and indexed maps."""
    if isinstance(value, dict):
        if any(isinstance(value.get(k), str) and RETIRED.search(value[k]) for k in IDENTITY):
            return DROP
        result = {}
        for key, item in value.items():
            if RETIRED.search(key):
                continue
            current = strip_retired(item)
            if current is not DROP:
                result[key] = current
        for key in ("tasks", "rows", "requests", "records"):
            rows = result.get(key)
            original = value.get(key)
            if isinstance(rows, list) and isinstance(original, list) and len(rows) != len(original):
                counts = Counter(r["workload"] for r in rows if isinstance(r, dict) and "workload" in r)
                for field in ("counts", "workloads", "dataset_counts"):
                    if field in result and isinstance(result[field], dict) and counts:
                        result[field] = dict(counts)
                if isinstance(result.get("tasks"), int):
                    result["tasks"] = len(rows)
                result["retired_retail_removed"] = True
        return result
    if isinstance(value, list):
        return [v for item in value if (v := strip_retired(item)) is not DROP]
    if isinstance(value, str) and RETIRED.search(value):
        return DROP
    return value


def paths(*, skip_cases=False):
    """Skip dependency caches and leave shared official benchmark sources intact."""
    for name in ("traces", "results", "figure"):
        for base, folders, files in os.walk(ROOT / name, followlinks=False):
            folders[:] = [n for n in folders if n not in SKIP]
            if skip_cases:
                folders[:] = [n for n in folders if not n.startswith(("filesystem-", "scientificcomputation-", "spectral-", "normal-", "retail-official-"))]
            yield Path(base), folders, files


def main() -> None:
    """Delete task payloads first, then remove their references and obsolete reports."""
    removed, changed, affected = [], [], set()
    inventory = ROOT / "results/retail-retirement-20261111/inventory.json"
    if inventory.exists():
        for name in json.loads(inventory.read_text())["directories"]:
            path = ROOT / name
            relative = path.relative_to(ROOT)
            if relative.parts[0] == "results":
                affected.add(ROOT / Path(*relative.parts[:2]))
            else:
                for parent in path.parents:
                    if parent == ROOT:
                        break
                    if (parent / "manifest.json").exists():
                        affected.add(parent)
                        break
    for base, folders, files in paths():
        for name in list(folders):
            path = base / name
            if RETIRED.search(name) or (name == "retail" and "easy-142" in base.name):
                if path.is_symlink():
                    path.unlink()
                else:
                    shutil.rmtree(path)
                removed.append(str(path.relative_to(ROOT)))
                folders.remove(name)
        for name in files:
            path = base / name
            if RETIRED.search(name):
                path.unlink()
                removed.append(str(path.relative_to(ROOT)))
    for base, _, files in paths(skip_cases=True):
        if base == ROOT / "results/retail-retirement-20261111":
            continue
        for name in files:
            path = base / name
            if path.is_symlink() or path.suffix not in {".json", ".jsonl", ".csv", ".md", ".txt", ".html", ".svg", ".log"}:
                continue
            text = path.read_text(errors="replace")
            if not RETIRED.search(text):
                continue
            relative = path.relative_to(ROOT)
            if relative.parts[0] == "results":
                affected.add(ROOT / Path(*relative.parts[:2]))
            else:
                for parent in path.parents:
                    if parent == ROOT:
                        break
                    if (parent / "manifest.json").exists():
                        affected.add(parent)
                        break
            if path.suffix == ".json":
                data = strip_retired(json.loads(text))
                if data is not DROP:
                    write(path, data)
                    changed.append(str(relative))
                    continue
            elif path.suffix == ".jsonl":
                lines = [line for line in text.splitlines() if not RETIRED.search(line)]
                path.write_text("\n".join(lines) + ("\n" if lines else ""))
                changed.append(str(relative))
                continue
            elif path.suffix == ".csv" and "cumulative" not in name and "requests" not in name:
                reader = csv.DictReader(io.StringIO(text))
                rows = [r for r in reader if not RETIRED.search(json.dumps(r))]
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                changed.append(str(relative))
                continue
            path.unlink()
            removed.append(str(relative))
    # Summaries/plots contain mixed totals without task IDs and cannot be reused after deletion.
    for folder in affected:
        for base, folders, files in os.walk(folder, followlinks=False):
            folders[:] = [n for n in folders if n not in SKIP and not n.startswith(("filesystem-", "scientificcomputation-", "spectral-", "normal-", "retail-official-"))]
            for name in files:
                path = Path(base) / name
                if path.is_symlink():
                    continue
                stale = (path.name.startswith("summary") or path.name in {
                    "collection-seal.json", "artifact-seal.json", "REPORT.md", "comparison.csv", "cumulative_cost.csv", "retail-db.json"}
                    or path.suffix in {".png", ".pdf", ".svg", ".html"}
                    or ("native" in path.parts and "retail" in path.name.lower()))
                if stale:
                    path.unlink()
                    removed.append(str(path.relative_to(ROOT)))
                elif path.suffix == '.json' and path.name.startswith('deployments'):
                    value = json.loads(path.read_text())
                    value = {k: v for k, v in value.items() if not is_retired_deployment(k, v)}
                    write(path, value)
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    for entry in catalog["runs"]:
        manifest_path = ROOT / "traces" / entry["manifest"]
        manifest = json.loads(manifest_path.read_text())
        index = manifest_path.parent / manifest["attempt_index"]
        rows = [json.loads(line) for line in index.read_text().splitlines() if line]
        if manifest.get("dataset") == "easy142-scientific71-v1" or (manifest_path.parent in affected):
            counts = dict(Counter(r["workload"] for r in rows))
            manifest.update(tasks=len(rows), workloads=counts, retired_workloads=["Retail"],
                retirement_notice="Legacy easy Retail records were permanently deleted at user request.")
            manifest["selected_replacements"] = {}
            summary_path = manifest_path.parent / "retained-summary.json"
            write(summary_path, {"tasks": len(rows), "workloads": counts,
                "business_passed": sum(r.get("business_passed", False) for r in rows),
                "capture_complete": sum(r.get("capture_complete", False) for r in rows),
                "retired_workloads": ["Retail"], "retirement_notice": manifest["retirement_notice"]})
            manifest["summary"] = summary_path.name
            write(manifest_path, manifest)
            entry.update(tasks=len(rows), workloads=counts, retired_workloads=["Retail"])
    for entry in catalog.get("datasets", []):
        if entry["id"] in {"easy-142", "easy142-scientific71-v1"}:
            entry.get("counts", {}).pop("Retail", None)
            entry["retired_workloads"] = ["Retail"]
    write(catalog_path, catalog)
    # Plan seals describe the retained task selection; never synthesize old receipt hashes.
    for base, _, files in paths(skip_cases=True):
        if "plan.json" in files and "seal.json" in files:
            plan_path, seal_path = base / "plan.json", base / "seal.json"
            if str(plan_path.relative_to(ROOT)) in changed:
                seal = json.loads(seal_path.read_text())
                seal["plan_sha256"] = digest(plan_path)
                seal["legacy_retail_permanently_removed"] = True
                write(seal_path, seal)
    destination = ROOT / "results/retail-retirement-20261111"
    destination.mkdir(exist_ok=True)
    write(destination / "deletion-summary.json", {"removed_paths": len(removed), "rewritten_files": len(changed),
        "affected_cohorts": sorted(str(p.relative_to(ROOT)) for p in affected),
        "policy": "No backup of deleted task records retained; Filesystem/Scientific and official Retail data kept.",
        "historical_aggregates_invalidated": True})
    print(json.dumps({"removed_paths": len(removed), "rewritten_files": len(changed), "affected_cohorts": len(affected)}))


if __name__ == "__main__":
    main()
