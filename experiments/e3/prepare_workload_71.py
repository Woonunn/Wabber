"""Prepare 71 Retail cases and 71 explicitly derived Filesystem inputs without inference."""

import argparse
import csv
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.filesystem_validation import REVISION, corrected_verifier
from experiments.e3.pilot_tools import source_imports

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "results/e3-workload-pilot"
MCPMARK = ROOT / "results/e3-factorial-selection/mcpmark"
FIXTURE = ROOT / "results/e3-factorial-selection/fixtures/file_context"
RETAIL = PILOT / "sources/tau2-bench/data/tau2/domains/retail"
OUTPUT = ROOT / "results/e3-workload-71"
TEMPLATES = [
    "standard/file_context/file_merging", "standard/file_context/duplicates_searching",
    "standard/file_context/uppercase", "standard/file_context/file_splitting",
    "standard/file_context/pattern_matching", "easy/file_context/uppercase",
    "easy/file_context/file_splitting", "easy/file_context/pattern_matching",
]
WORDS = """book desk file note page list name data task code plan path case team work tree time
paper table field order value index model state batch group input trace event graph store
record folder report system memory number result sample source update output review filter
archive dataset context content project storage request reading writing example account
document workflow analysis filename database metadata customer sequence operation reference
directory benchmark processing experiment collection information instruction computation""".split()


def variant_text(text: str, seed: int) -> str:
    """Vary relevant text while preserving bytes, whitespace, word counts and case style."""
    def replace(match: re.Match) -> str:
        word = match.group()
        candidates = [w for w in WORDS if len(w) == len(word) and w != word.lower()]
        if not candidates:
            return word
        index = int(hashlib.sha256(f"{seed}:{word.lower()}".encode()).hexdigest(), 16)
        replacement = candidates[index % len(candidates)]
        return replacement.upper() if word.isupper() else replacement.capitalize() if word.istitle() else replacement

    result = re.sub(r"[A-Za-z]{4,}", replace, text)
    assert len(result.encode()) == len(text.encode()) and len(result.split()) == len(text.split())
    return result


def choose_retail(tasks: list[dict], audit: list[dict], count: int = 71) -> list[dict]:
    """Cover all viable transaction families before proportional deterministic sampling."""
    by_id = {t["id"]: t for t in tasks}
    viable = {r["id"]: r for r in audit if not r["error"] and r["mutators"]}
    groups = defaultdict(list)
    for identity, row in viable.items():
        groups[tuple(sorted(set(row["mutators"])))].append(identity)
    rank = lambda identity: hashlib.sha256(f"retail-71-seed-17:{identity}".encode()).hexdigest()
    for values in groups.values():
        values.sort(key=rank)
    # Prior pilot task 24 is read-only; this collection targets transactions with state updates.
    selected = {i for i in ("0", "2", "3", "16", "17", "22", "40") if i in viable}
    for values in groups.values():
        if not selected.intersection(values):
            selected.add(values[0])
    if not len(selected) <= count <= len(viable):
        raise ValueError("Requested count cannot cover the viable transaction families")
    remaining = {key: [i for i in values if i not in selected] for key, values in groups.items()}
    slots = count - len(selected)
    total = sum(map(len, remaining.values()))
    quotas = {key: slots * len(values) / total if total else 0 for key, values in remaining.items()}
    allocation = {key: int(value) for key, value in quotas.items()}
    order = sorted(remaining, key=lambda key: (-(quotas[key] - allocation[key]), key))
    for key in order[:slots - sum(allocation.values())]:
        allocation[key] += 1
    for key, values in remaining.items():
        selected.update(values[:allocation[key]])
    assert len(selected) == count
    assert {tuple(sorted(set(viable[i]["mutators"]))) for i in selected} == set(groups)
    result = [by_id[i] for i in sorted(selected, key=int)]
    assert len({json.dumps(t["user_scenario"], sort_keys=True) for t in result}) == count
    return result


def retail_tasks(output: Path) -> tuple[list[dict], dict]:
    """Check official schemas and replay reference mutations against fresh local DB copies."""
    (output / "retail").mkdir(parents=True, exist_ok=True)
    source_imports(PILOT)
    from tau2.data_model.tasks import Task
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools

    tasks = json.loads((RETAIL / "tasks.json").read_text())
    db = RetailDB.load(str(RETAIL / "db.json"))
    audit = []
    for task in tasks:
        Task.model_validate(task)
        assert task.get("initial_state") is None
        tool = RetailTools(db.model_copy(deep=True))
        error, mutators = None, []
        try:
            for action in task["evaluation_criteria"].get("actions", []):
                function = tool.tools[action["name"]]
                if getattr(function, "__mutates_state__", False):
                    mutators.append(action["name"])
                    function(**action["arguments"])
        except (ValueError, KeyError) as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        audit.append({"id": task["id"], "mutators": mutators, "error": error})
    selected = choose_retail(tasks, audit)
    lookup = {r["id"]: r for r in audit}
    split = json.loads((RETAIL / "split_tasks.json").read_text())
    rows = [{"id": "retail-" + t["id"], "workload": "Retail", "derived": False,
             "official_task": t, "source_task_id": t["id"],
             "source_split": next(k for k in ("train", "test") if t["id"] in split[k]),
             "mutation_family": sorted(set(lookup[t["id"]]["mutators"]))} for t in selected]
    write(output / "retail/replay-audit.json", audit)
    return rows, {"source_count": len(tasks), "replay_pass": sum(r["error"] is None for r in audit),
                  "eligible_transactions": sum(not r["error"] and bool(r["mutators"]) for r in audit),
                  "excluded_replay_errors": [r for r in audit if r["error"]],
                  "selected_families": dict(Counter(" + ".join(r["mutation_family"]) for r in rows)),
                  "selection": "Unmodified official scenarios with at least one DB mutation; cover every viable "
                               "mutation family, retain seven applicable pilot cases, then proportional largest-"
                               "remainder allocation with SHA256 seed-17 ranking. No agent outcomes used. "
                               "Preserve original train/test labels; this is a profiling subset, not an official split.",
                  "validation_limit": "Schema plus local reference-mutator replay only; no agent, user simulator, "
                                      "dialogue-policy score, S or D measured."}


def solve_filesystem(template: str, directory: Path, verifier: Path) -> None:
    """Construct a private offline witness; never place answers in agent input fixtures."""
    family = template.rsplit("/", 1)[1]
    easy = template.startswith("easy/")
    if family == "file_merging":
        selected = sorted(sorted(directory.glob("*.txt"), key=lambda p: (p.stat().st_size, p.name))[:10])
        (directory / "merged_content.txt").write_text("\n\n".join(p.name + "\n" + p.read_text().rstrip("\n") for p in selected))
    elif family == "duplicates_searching":
        by_content = defaultdict(list)
        for path in directory.glob("*.txt"):
            by_content[path.read_bytes()].append(path)
        (directory / "duplicates").mkdir()
        for paths in by_content.values():
            if len(paths) > 1:
                for path in paths:
                    path.rename(directory / "duplicates" / path.name)
    elif family == "uppercase":
        (directory / "uppercase").mkdir()
        counts = []
        for i in range(1, 6 if easy else 11):
            name = f"file_{i:02d}.txt"
            text = (directory / name).read_text()
            (directory / "uppercase" / name).write_text(text.upper())
            counts.append(f"{name}:{len(text.split())}")
        if not easy:
            (directory / "uppercase/answer.txt").write_text("\n".join(counts) + "\n")
    elif family == "file_splitting":
        text = (directory / "large_file.txt").read_text()
        pieces = 3 if easy else 10
        assert len(text) % pieces == 0
        width = len(text) // pieces
        (directory / "split").mkdir()
        for i in range(pieces):
            (directory / "split" / f"split_{i + 1:02d}.txt").write_text(text[i * width:(i + 1) * width])
    elif family == "pattern_matching":
        # The official helper defines longest-substring tie/position semantics.
        matches = runpy.run_path(str(verifier))["find_30_plus_char_matches"](directory)
        assert 0 < len(matches) < 20
        lines = sorted(matches) if easy else [f"{name},{position}" for name, position in sorted(matches.items())]
        (directory / "answer.txt").write_text("\n".join(lines) + "\n")
    else:
        raise ValueError("Unsupported official template: " + template)


def check_filesystem(template: str, fixture: Path, verifier: Path, log: Path) -> None:
    """Check rejection before work, acceptance of a witness, and rejection after corruption."""
    with tempfile.TemporaryDirectory(prefix="e3-fs-check-") as temporary:
        directory = Path(temporary) / "workspace"
        shutil.copytree(fixture, directory)
        def verify() -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, str(verifier)], cwd=directory, capture_output=True,
                                  text=True, env={**os.environ, "FILESYSTEM_TEST_DIR": str(directory)}, timeout=30)
        initial = verify()
        assert initial.returncode == 1, (template, "verifier must reject unchanged input", initial.stdout)
        solve_filesystem(template, directory, verifier)
        solved = verify()
        assert solved.returncode == 0, (template, solved.stdout, solved.stderr)
        family = template.rsplit("/", 1)[1]
        target = {"file_merging": "merged_content.txt", "duplicates_searching": "duplicates/file_01.txt",
                  "uppercase": "uppercase/file_01.txt", "file_splitting": "split/split_01.txt",
                  "pattern_matching": "answer.txt"}[family]
        (directory / target).write_text("deliberately incorrect output\n")
        damaged = verify()
        assert damaged.returncode == 1, (template, "verifier accepted corrupt output")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("[unchanged input: rejected]\n" + initial.stdout + "\n[offline witness: accepted]\n" + solved.stdout
                       + "\n[corrupt output: rejected]\n" + damaged.stdout)


def filesystem_tasks(output: Path) -> tuple[list[dict], dict]:
    """Materialize 71 input instances across eight official small-text templates."""
    originals = {p.name: p.read_text() for p in sorted(FIXTURE.iterdir()) if p.is_file()}
    original_duplicates = sorted(sorted(name for name, text in originals.items() if text == value)
                                 for value in set(originals.values()))
    rows = []
    for index in range(71):
        template = TEMPLATES[index % len(TEMPLATES)]
        identity, seed = f"filesystem-{index + 1:03d}", 71001 + index
        source = MCPMARK / "tasks/filesystem" / template
        frozen = output / "filesystem/templates" / template
        frozen.mkdir(parents=True, exist_ok=True)
        for name in ("description.md", "verify.py", "meta.json"):
            shutil.copyfile(source / name, frozen / name)
        shutil.copyfile(source / "verify.py", frozen / "verify-upstream.py")
        (frozen / "verify.py").write_text(corrected_verifier(template, (source / "verify.py").read_text()))
        fixture = output / "filesystem/inputs" / identity
        fixture.mkdir(parents=True)
        contents = {name: variant_text(text, seed) for name, text in originals.items()}
        assert all(contents[name] != text for name, text in originals.items())
        groups = sorted(sorted(name for name, text in contents.items() if text == value) for value in set(contents.values()))
        assert groups == original_duplicates
        for name, text in contents.items():
            (fixture / name).write_text(text)
        check_filesystem(template, fixture, frozen / "verify.py", output / "filesystem/checks" / (identity + ".log"))
        hashes = {p.name: digest(p) for p in sorted(fixture.iterdir())}
        rows.append({"id": identity, "workload": "Filesystem", "derived": True, "seed": seed,
                     "source_template": template, "prompt": (frozen / "description.md").read_text(),
                     "input_dir": str(fixture), "verify": str(frozen / "verify.py"),
                     "grader_revision": REVISION, "upstream_verify_sha256": digest(source / "verify.py"),
                     "input_file_count": len(hashes), "input_bytes": sum(p.stat().st_size for p in fixture.iterdir()),
                     "input_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                     "offline_validation": {"unchanged_rejected": True, "witness_accepted": True, "corrupt_rejected": True}})
    assert len({r["input_sha256"] for r in rows}) == 71
    return rows, {"official_available": {"standard": 30, "easy": 10},
                  "instances": 71, "official_templates": len(TEMPLATES),
                  "template_counts": dict(Counter(r["source_template"] for r in rows)),
                  "derivation": "Seeded equal-length English-word substitution of the official file_context "
                                "fixture. All relevant files change. Preserve names, byte lengths, whitespace, "
                                "word counts and duplicate-group topology; descriptions unchanged. Verifiers use "
                                "the declared filesystem-contract-v2 patch; upstream originals retained beside them. "
                                "Input scale is controlled a priori, not selected using S/D or model outcomes.",
                  "validation_limit": "Offline witnesses establish executable task/verifier compatibility, "
                                      "not agent success or S/D clusters. 71 instances are not 71 task templates."}


def main(output: Path = OUTPUT) -> None:
    """Write separate public task inventories and a source/input seal without touching prior runs."""
    output = output.resolve()
    if (output / "retail/tasks.json").exists() or (output / "filesystem/tasks.json").exists():
        raise FileExistsError("Preserve the existing task collection; choose a new output directory")
    retail, retail_summary = retail_tasks(output)
    filesystem, filesystem_summary = filesystem_tasks(output)
    assert len(retail) == len(filesystem) == 71
    for name, rows in (("retail", retail), ("filesystem", filesystem)):
        write(output / name / "tasks.json", {"workload": rows[0]["workload"], "count": len(rows), "tasks": rows})
        with (output / name / "inventory.csv").open("w") as stream:
            fields = ["id", "derived", "source_task_id", "source_template", "seed", "input_file_count", "input_bytes"]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    files = [Path(__file__), ROOT / "experiments/e3/filesystem_validation.py", ROOT / "experiments/e3/pilot_tools.py", RETAIL / "tasks.json", RETAIL / "db.json",
             RETAIL / "policy.md", RETAIL / "split_tasks.json"]
    files += list((PILOT / "sources/tau2-bench/src/tau2/domains/retail").glob("*.py"))
    files += [p for p in (MCPMARK / "tasks/filesystem").rglob("*") if p.is_file()]
    files += [p for p in FIXTURE.iterdir() if p.is_file()]
    files += [p for p in output.rglob("*") if p.is_file()]
    provenance = {"retail_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PILOT / "sources/tau2-bench", text=True).strip(),
                  "mcpmark_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=MCPMARK, text=True).strip(),
                  "retail": retail_summary, "filesystem": filesystem_summary,
                  "runtime": "Independent fresh resident MCP Session per task; install the selected fixture once "
                             "before agent work, preserve state between tool calls; never copy input over mutations.",
                  "api_calls": 0, "api_cost": 0, "files": {str(p.resolve()): digest(p) for p in files}}
    write(output / "provenance.json", provenance)
    write(output / "seal.json", {"provenance_sha256": digest(output / "provenance.json")})
    print(json.dumps({"retail": len(retail), "filesystem_instances": len(filesystem),
                      "filesystem_templates": len(TEMPLATES), "api_calls": 0, "output": str(output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
