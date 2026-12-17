"""Freeze official-first Filesystem/Retail cohorts without model inference."""

import concurrent.futures
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.prepare_workload_71 import (
    MCPMARK, PILOT, RETAIL, ROOT, TEMPLATES, check_filesystem, variant_text,
)

OUTPUT = ROOT / "traces/datasets/official-first-142-v1"
AUDIT = ROOT / "results/e3-official142-preparation"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def download(row):
    """Validate archive paths before using upstream's timestamp-preserving unzip setup."""
    archive = AUDIT / "archives" / (row["category"] + ".zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        request = urllib.request.Request(row["url"], headers={
            "User-Agent": "Mozilla/5.0", "Referer": "https://mcpmark.ai/",
            "Range": f"bytes=0-{row['zip_bytes'] - 1}",
        })
        with urllib.request.urlopen(request, timeout=180) as response:
            contents = response.read()
        assert len(contents) == row["zip_bytes"], row
        archive.write_bytes(contents)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = Path(member.filename)
            assert not name.is_absolute() and ".." not in name.parts, name
            assert (member.external_attr >> 16) & 0o170000 != 0o120000, name
        assert bundle.testzip() is None
    fixtures = OUTPUT / "filesystem/official-inputs"
    fixtures.mkdir(parents=True, exist_ok=True)
    subprocess.run(["unzip", "-oq", str(archive), "-d", str(fixtures)], check=True)
    return {**row, "sha256": digest(archive)}


def inventory(directory):
    return {str(p.relative_to(directory)): {
        "kind": "directory" if p.is_dir() else "file", "mode": p.stat().st_mode & 0o777,
        "mtime_ns": p.stat().st_mtime_ns,
        **({"bytes": p.stat().st_size, "sha256": digest(p)} if p.is_file() else {}),
    } for p in sorted(directory.rglob("*"))}


def select_retail(tasks, audit, count=71):
    """Cover reference operation families, including read-only cases, before seeded filling."""
    viable = {r["id"]: r for r in audit if r["error"] is None}
    groups = defaultdict(list)
    rank = lambda i: fingerprint(["official-first-v1-seed17", i])
    for identity, row in viable.items():
        groups[tuple(sorted(set(row["mutators"])))].append(identity)
    selected = {min(values, key=rank) for values in groups.values()}
    assert len(selected) <= count <= len(viable)
    selected.update(sorted(set(viable) - selected, key=rank)[:count - len(selected)])
    assert len(selected) == count
    return [t for t in tasks if t["id"] in selected]


def prepare():
    if (OUTPUT / "plan.json").exists():
        raise FileExistsError("Preserve the existing sealed cohort")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for directory in ("filesystem/input-metadata", "filesystem/checks", "retail"):
        (OUTPUT / directory).mkdir(parents=True, exist_ok=True)
    index = json.loads((AUDIT / "filesystem-archive-index.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        archives = list(pool.map(download, index))
    write(OUTPUT / "filesystem/archives.json", archives)
    inputs_root = OUTPUT / "filesystem/official-inputs"
    print(json.dumps({"extracted": [p.name for p in inputs_root.iterdir()]}), flush=True)
    filesystem = []
    originals = sorted((MCPMARK / "tasks/filesystem").glob("*/*/*/description.md"))
    assert len(originals) == 40
    for description in originals:
        source = description.parent
        template = str(source.relative_to(MCPMARK / "tasks/filesystem"))
        frozen = OUTPUT / "filesystem/templates" / template
        frozen.mkdir(parents=True, exist_ok=True)
        for name in ("description.md", "verify.py", "meta.json"):
            shutil.copy2(source / name, frozen / name)
        fixture = inputs_root / source.parent.name
        assert fixture.is_dir(), fixture
        contents = inventory(fixture)
        identity = "filesystem-official-" + template.replace("/", "-")
        task = {"id": identity, "workload": "Filesystem", "derived": False,
            "source_task_id": template, "source_template": template,
            "prompt": description.read_text(), "input_dir": str(fixture),
            "verify": str(frozen / "verify.py"), "grader_revision": "upstream-unmodified",
            "upstream_verify_sha256": digest(source / "verify.py"),
            "input_file_count": sum(x["kind"] == "file" for x in contents.values()),
            "input_bytes": sum(x.get("bytes", 0) for x in contents.values()),
            "input_sha256": fingerprint(contents)}
        assert digest(frozen / "verify.py") == task["upstream_verify_sha256"]
        filesystem.append(task)
    for category in sorted(inputs_root / row["category"] for row in index):
        write(OUTPUT / "filesystem/input-metadata" / (category.name + ".json"), inventory(category))
    base = inputs_root / "file_context"
    for number in range(31):
        template, seed = TEMPLATES[number % len(TEMPLATES)], 142100 + number
        fixture = OUTPUT / "filesystem/derived-inputs" / f"{number + 1:03d}"
        shutil.copytree(base, fixture)
        for path in sorted(fixture.glob("*.txt")):
            text = path.read_text()
            changed = variant_text(text, seed)
            assert text != changed, path
            path.write_text(changed)
        parent = next(t for t in filesystem if t["source_template"] == template and not t["derived"])
        check_filesystem(template, fixture, Path(parent["verify"]),
                         OUTPUT / "filesystem/checks" / f"derived-{number + 1:03d}.log")
        contents = inventory(fixture)
        filesystem.append({**parent, "id": f"filesystem-derived-{number + 1:03d}",
            "derived": True, "parent_task_id": parent["id"], "seed": seed,
            "input_dir": str(fixture), "input_sha256": fingerprint(contents),
            "derivation": "Seeded equal-byte-length word substitution; original prompt and grader unchanged; preserve whitespace, word counts and duplicate topology.",
            "offline_validation": {"unchanged_rejected": True, "witness_accepted": True, "corrupt_rejected": True}})
    audit = json.loads((AUDIT / "retail-reference-audit.json").read_text())
    official = json.loads((RETAIL / "tasks.json").read_text())
    split = json.loads((RETAIL / "split_tasks.json").read_text())
    by_id = {r["id"]: r for r in audit}
    retail = [{"id": "retail-official-" + t["id"], "workload": "Retail", "derived": False,
        "official_task": t, "source_task_id": t["id"],
        "source_split": next(k for k in ("train", "test") if t["id"] in split[k]),
        "mutation_family": sorted(set(by_id[t["id"]]["mutators"]))} for t in select_retail(official, audit)]
    assert len(filesystem) == len(retail) == 71
    assert sum(not t["derived"] for t in filesystem + retail) == 111
    shutil.copy2(AUDIT / "retail-reference-audit.json", OUTPUT / "retail-reference-audit.json")
    for name, tasks in (("filesystem", filesystem), ("retail", retail)):
        write(OUTPUT / name / "tasks.json", {"count": 71, "tasks": tasks})
        with (OUTPUT / name / "inventory.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "derived", "source_task_id", "source_template", "source_split", "input_bytes", "mutation_family"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(tasks)
    tasks = filesystem + retail
    random.Random(17).shuffle(tasks)
    producers = [Path(__file__), ROOT / "experiments/e3/capture_official_142.py",
        ROOT / "experiments/e3/codex_gpt_oss.py", ROOT / "experiments/e3/codex_capture.py",
        ROOT / "experiments/e3/codex_bailian_capture.py", ROOT / "experiments/e3/workload_pilot.py",
        ROOT / "experiments/e3/pilot_tools.py", ROOT / "experiments/e3/omp_api_timing.py",
        ROOT / "experiments/e3/responses_tools.py", ROOT / "benchmarks/DataSciBench/langgraph_agent/model_client.py"]
    producers += [RETAIL / name for name in ("tasks.json", "split_tasks.json", "db.json", "policy.md")]
    producers += list((PILOT / "sources/tau2-bench/src/tau2/domains/retail").glob("*.py"))
    producers += [p for p in OUTPUT.rglob("*") if p.is_file()]
    plan = {"dataset_revision": "official-first-142-v1", "tasks": tasks, "preflight": [],
        "model": "deepseek-flash", "model_label": "DeepSeek-V4.1-Flash", "provider": "deepseek-official",
        "api_base_url": "https://api.deepseek.com", "api_key_env": "DEEPSEEK_API_KEY",
        "model_settings": {"max_output_tokens": 16384, "parallel_tool_calls": False, "store": False, "reasoning": {"effort": "high"}},
        "retail_user_model": {"provider": "deepseek", "name": "deepseek-flash", "seed": 17,
            "temperature": 0, "top_p": 1, "max_tokens": 2048, "thinking": "disabled", "retries": 1},
        "concurrency": 4, "attempts_per_task": 1,
        "counts": {"Filesystem": {"official": 40, "derived": 31}, "Retail": {"official": 71, "derived": 0}},
        "source_commits": {"mcpmark": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=MCPMARK, text=True).strip(),
            "tau2": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PILOT / "sources/tau2-bench", text=True).strip()},
        "codex_version": subprocess.check_output(["codex", "--version"], text=True).strip(),
        "selection": "All 40 upstream Filesystem tasks, then 31 deterministic text variants over eight templates. Retail: cover viable reference operation sets including read-only, then SHA256-seed17 fill to71; preserve official scenarios and split labels. Exclude only reference replay errors64/105. Profiling cohort, not official split score.",
        "grading": "Filesystem unchanged official verifier. Retail exact complete DB after reference mutations, required-information substring checks and customer termination; not full official dialogue/policy/NL-assertion score.",
        "measurement": {"D": "Candidate HTTP request to full Responses SSE EOF; customer simulator, tools and scheduling excluded; not pure GPU thinking time.",
            "S": "Cumulative SDK logical state reads+writes, including repeated accesses; not peak memory or observed cloud transfer."},
        "runtime": "Fresh resident MCP session per task, install inputs once and preserve mutations between calls.",
        "files": {str(p.resolve()): digest(p) for p in producers}}
    write(OUTPUT / "plan.json", plan)
    write(OUTPUT / "seal.json", {"plan_sha256": digest(OUTPUT / "plan.json")})
    print(json.dumps({"output": str(OUTPUT), "counts": plan["counts"]}), flush=True)


if __name__ == "__main__":
    prepare()
