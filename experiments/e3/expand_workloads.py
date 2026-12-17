"""Build a separate expansion of combined-203-v1 from pinned, public tasks."""

import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from experiments.e3.manifest import digest
from experiments.e3.stateful import prepare_scientific

ROOT = Path(__file__).resolve().parents[2]
REVISION = os.environ.get("WABBER_EXPANSION_REVISION", "v1")
if REVISION not in {"v1", "v2"}:
    raise ValueError("Unknown expansion revision")
FIRST_DATA = ROOT / "traces/datasets/workload-expansion-v1"
DATA = FIRST_DATA.with_name(f"workload-expansion-{REVISION}")
FAMILY_TARGET = 96
BASE = ROOT / "traces/datasets/combined-203-v1/plan.json"
SOURCES = ROOT / "results/e3-expansion-sources"
ORIGINAL = ROOT / "traces/scattered/filesystem/dataset/official-inputs"
MCP_COMMIT = "cd45b7f57923b9b3985467f5139927575f83141c"
DB_COMMIT = "d1e4a10db08c87075c78972e48ecc182be03e2d5"
FS_COUNT = 24
FAMILIES = {
    "media-size": "standard/file_property/size_classification",
    "paper-count": "easy/papers/papers_counting",
    "contract-comments": "standard/legal_document/dispute_review",
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def manifest(directory):
    return {
        p.relative_to(directory).as_posix(): digest(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def verify_files(workspace, expected):
    files = manifest(workspace)
    name = expected.get("output")
    if name:
        if name not in files:
            return False
        del files[name]
        actual = [
            line.strip().replace(" ", "")
            for line in (workspace / name).read_text().splitlines()
            if line.strip()
        ]
        if sorted(actual) != sorted(expected["lines"]):
            return False
    return files == expected["files"]


def filesystem(family, index):
    seed = 65000 + index
    rng = random.Random(f"{family}/{seed}")
    ident = f"exp-fs-{family}-{index:03}"
    root = DATA / "filesystem" / ident
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    if family == "media-size":
        originals = sorted((ORIGINAL / "file_property").glob("*"))
        for p in rng.sample(originals, rng.randint(5, len(originals))):
            if p.is_file():
                shutil.copyfile(
                    p, inputs / f"asset-{rng.randrange(100000):05}{p.suffix}"
                )
        sizes = sorted({p.stat().st_size for p in inputs.iterdir()})
        first, second = sorted(rng.sample(range(len(sizes) - 1), 2))
        low, high = sizes[first] + 1, sizes[second + 1] - 1
        prompt = (
            f"Classify all files by byte size. Move each to small_files/ if smaller than {low} bytes, "
            f"medium_files/ if {low} through {high} bytes inclusive, or large_files/ otherwise. "
            "Create the directories. Preserve filenames and contents."
        )
        golden = {}
        for p in inputs.iterdir():
            n = p.stat().st_size
            category = (
                "small_files"
                if n < low
                else "medium_files"
                if n <= high
                else "large_files"
            )
            golden[category + "/" + p.name] = digest(p)
        expected = {"files": golden}
    elif family == "paper-count":
        originals = sorted((ORIGINAL / "papers").glob("*.html"))
        papers = rng.sample(originals, 15 + 2 * ((index - 1) % FS_COUNT))
        for p in papers:
            shutil.copyfile(p, inputs / p.name)
        prompt = "Count the HTML files in this directory. Write just the number to count.txt. Leave the inputs unchanged."
        expected = {
            "files": manifest(inputs),
            "output": "count.txt",
            "lines": [str(len(papers))],
        }
    else:
        authors = [
            "Bill Harvey",
            "Michelle Jackson",
            "David Russel",
            "Tony Taylor",
            "All parties",
        ]
        pattern = re.compile(r"\[(?:" + "|".join(authors) + r")\s*:")
        clauses = Counter()
        for version in sorted(rng.sample(range(1, 10), 3)):
            src = next(
                (ORIGINAL / "legal_document/legal_files").glob(f"*_v{version}.txt")
            )
            sections = re.split(r"(?m)(?=^\d+\.\d+\s)", src.read_text())[1:]
            marked = [t for t in sections if pattern.search(t)]
            others = [t for t in sections if not pattern.search(t)]
            chosen = rng.sample(marked, min(2, len(marked))) + rng.sample(
                others, min(3, len(others))
            )
            rng.shuffle(chosen)
            (inputs / f"agreement-v{version}.txt").write_text("\n".join(chosen))
            for section in chosen:
                count = len(pattern.findall(section))
                if count:
                    clauses[re.match(r"\d+\.\d+", section)[0]] += count
        assert clauses
        prompt = (
            "Review all supplied excerpts of the stock purchase agreement. Count bracketed reviewer notes "
            f"from {', '.join(authors)} by numbered clause across versions. Count repeated occurrences. "
            "Write dispute_review.txt, one X.X:count line per commented clause only. Leave inputs unchanged."
        )
        expected = {
            "files": manifest(inputs),
            "output": "dispute_review.txt",
            "lines": [f"{k}:{v}" for k, v in clauses.items()],
        }
    write(root / "reference.json", expected)
    grader = root / "verify.py"
    grader.write_text(
        "import json, os, sys\nfrom pathlib import Path\nsys.path.insert(0, "
        + repr(str(ROOT))
        + ")\nfrom experiments.e3.expand_workloads import verify_files\n"
        "ok = verify_files(Path(os.environ['FILESYSTEM_TEST_DIR']), json.loads(Path(__file__).with_name('reference.json').read_text()))\nraise SystemExit(0 if ok else 1)\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        witness = Path(tmp) / "ws"
        shutil.copytree(inputs, witness)
        assert not verify_files(witness, expected)
        if "output" in expected:
            (witness / expected["output"]).write_text(
                "\n".join(expected["lines"]) + "\n"
            )
        else:
            for target in expected["files"]:
                dest = witness / target
                dest.parent.mkdir(exist_ok=True)
                (witness / dest.name).rename(dest)
        assert verify_files(witness, expected)
        next(p for p in witness.rglob("*") if p.is_file()).unlink()
        assert not verify_files(witness, expected)
    return {
        "id": ident,
        "workload": "Filesystem",
        "family": family,
        "derived": True,
        "seed": seed,
        "source_template": FAMILIES[family],
        "prompt": prompt,
        "input_dir": str(inputs),
        "verify": str(grader),
        "input_sha256": manifest(inputs),
        "reference_sha256": digest(root / "reference.json"),
    }


def ident_sql(s):
    return '"' + s.replace('"', '""') + '"'


def create_db(spec, path):
    db = sqlite3.connect(path)
    try:
        table = spec["table"]
        info = table["table_info"]
        name = ident_sql(table["table_name"])
        types = {
            "integer": "INTEGER",
            "int": "INTEGER",
            "real": "REAL",
            "float": "REAL",
            "number": "REAL",
        }
        columns = [
            ident_sql(c["name"]) + " " + types.get(c["type"].lower(), "TEXT")
            for c in info["columns"]
        ]
        db.execute("CREATE TABLE " + name + " (" + ",".join(columns) + ")")
        db.executemany(
            "INSERT INTO " + name + " VALUES (" + ",".join("?" for _ in columns) + ")",
            info["rows"],
        )
        db.commit()
    finally:
        db.close()


def answer_values(values):
    def normalize(x):
        s = str(x).strip()
        if re.fullmatch(r"-?\d+(?:\.0+)?", s):
            return s.split(".")[0]
        return s

    return sorted(normalize(x) for x in values)


def databases(existing=(), target=12, source_name="standard"):
    repo = SOURCES / "AgentBench"
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        == DB_COMMIT
    )
    src = repo / "data/dbbench" / (source_name + ".jsonl")
    source_digest = digest(src)
    names = {r["table_name"] for r in existing}
    prompts = {r["prompt"] for r in existing}
    tasks = []
    for idx, line in enumerate(src.read_text().splitlines()):
        spec = json.loads(line)
        sql = (spec.get("sql") or {}).get("query", "")
        if not sql.lstrip().lower().startswith("select") or not spec["label"]:
            continue
        table_name = spec["table"]["table_name"]
        if table_name in names or spec["description"] in prompts:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "task.sqlite"
            try:
                create_db(spec, db)
                with closing(sqlite3.connect(db)) as connection:
                    got = connection.execute(sql).fetchall()
            except (sqlite3.Error, TypeError):
                continue
            if (
                not got
                or any(len(row) != 1 for row in got)
                or answer_values([r[0] for r in got]) != answer_values(spec["label"])
            ):
                continue
            # Use independently published tasks with different tables.
            names.add(table_name)
            prompts.add(spec["description"])
            ident = f"exp-dbbench-{source_name}-{idx:03}"
            dest = DATA / "database" / ident
            dest.mkdir(parents=True)
            shutil.copyfile(db, dest / "task.sqlite")
            write(dest / "source.json", spec)
        tasks.append(
            {
                "id": ident,
                "workload": "AgentBenchDB",
                "family": "sql-lookup",
                "derived": False,
                "source_row": idx,
                "source_sha256": source_digest,
                "prompt": spec["description"],
                "table_name": spec["table"]["table_name"],
                "columns": [c["name"] for c in spec["table"]["table_info"]["columns"]],
                "database": str(dest / "task.sqlite"),
                "database_sha256": digest(dest / "task.sqlite"),
                "labels": spec["label"],
            }
        )
        if len(tasks) == target:
            break
    return tasks


def navigation(seeds=range(42, 48)):
    from minigrid.utils.baby_ai_bot import BabyAIBot
    import gymnasium as gym

    tasks = []
    for env_id in ("BabyAI-GoToRedBallGrey-v0", "BabyAI-PutNextLocalS5N3-v0"):
        for seed in seeds:
            env = gym.make(env_id)
            try:
                ob, _ = env.reset(seed=seed)
                bot = BabyAIBot(env.unwrapped)
                recent = None
                for step in range(env.unwrapped.max_steps):
                    recent = bot.replan(recent)
                    _, reward, done, truncated, _ = env.step(recent)
                    if done or truncated:
                        break
                assert reward > 0, (env_id, seed)
                tasks.append(
                    {
                        "id": f"exp-babyai-{env_id.lower()}-{seed}",
                        "workload": "BabyAI",
                        "family": "grid-navigation",
                        "env": env_id,
                        "seed": seed,
                        "prompt": ob["mission"],
                        "oracle_steps": step + 1,
                    }
                )
            finally:
                env.close()
    return tasks


def main():
    mcpmark = ROOT / "results/e3-factorial-selection/mcpmark"
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=mcpmark, text=True
        ).strip()
        == MCP_COMMIT
    )
    sys.path.append(str(SOURCES / "babyai-deps"))
    DATA.mkdir(parents=True, exist_ok=False)
    try:
        build_plan()
    except BaseException:
        shutil.rmtree(DATA)
        raise
    register_dataset()


def register_dataset():
    """Publish only the input revision; the active four-platform measurement bank stays pinned."""
    plan = json.loads((DATA / "plan.json").read_text())
    assert (
        digest(DATA / "plan.json")
        == json.loads((DATA / "seal.json").read_text())["plan_sha256"]
    )
    path = ROOT / "traces/catalog.json"
    catalog = json.loads(path.read_text())
    entry = {
        "id": DATA.name,
        "directory": "datasets/" + DATA.name,
        "counts": plan["counts"],
        "passed_only": False,
    }
    matches = [d for d in catalog["datasets"] if d["id"] == DATA.name]
    if matches:
        if matches != [entry]:
            raise ValueError("Conflicting dataset revision")
        return
    catalog["datasets"].append(entry)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(catalog, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.chmod(stream.name, path.stat().st_mode & 0o777)
    Path(stream.name).replace(path)


def build_plan():
    import numpy as np

    previous = []
    if REVISION == "v2":
        prior = json.loads((FIRST_DATA / "plan.json").read_text())
        assert (
            digest(FIRST_DATA / "plan.json")
            == json.loads((FIRST_DATA / "seal.json").read_text())["plan_sha256"]
        )
        previous_ids = set(prior["added_ids"])
        previous = [t for t in prior["tasks"] if t["id"] in previous_ids]
    first, last = (25, FAMILY_TARGET) if previous else (1, FS_COUNT)
    tasks = [filesystem(f, i) for f in FAMILIES for i in range(first, last + 1)]
    spec = prepare_scientific(
        DATA / "science", [512], seeds=range(25000 + first, 25001 + last)
    )
    for d in spec["tasks"]:
        with np.load(d["verification"]["input_npz"]) as v:
            a, b = v["A"], v["B"]
            x = np.linalg.solve(a, b)
            assert np.linalg.norm(a @ x - b) / np.linalg.norm(b) < 1e-9
        tasks.append(
            {
                "id": d["task_id"],
                "workload": "ScientificComputation",
                "family": "medium-svd",
                "definition": d,
                "prompt": d["prompt"],
            }
        )
    dbs = [t for t in previous if t["workload"] == "AgentBenchDB"]
    target = FAMILY_TARGET if previous else 12
    for source in ("standard", "db_out_new"):
        batch = databases(dbs, target - len(dbs), source)
        tasks.extend(batch)
        dbs.extend(batch)
        if len(dbs) == target:
            break
    assert len(dbs) == target
    tasks.extend(
        navigation(range(48, 42 + FAMILY_TARGET // 2)) if previous else navigation()
    )
    tasks = previous + tasks
    if previous:
        counts = Counter(t["family"] for t in tasks)
        assert len(counts) == 6 and set(counts.values()) == {FAMILY_TARGET}

    base = json.loads(BASE.read_text())["tasks"]
    all_tasks = base + tasks
    assert len({r["id"] for r in all_tasks}) == len(all_tasks)
    write(
        DATA / "plan.json",
        {
            "dataset_revision": DATA.name,
            "tasks": all_tasks,
            "base_sha256": digest(BASE),
            "added_ids": [r["id"] for r in tasks],
            "added_counts": dict(Counter(r["workload"] for r in tasks)),
            "counts": dict(Counter(r["workload"] for r in all_tasks)),
            "mcpmark_commit": MCP_COMMIT,
            "agentbench_commit": DB_COMMIT,
            "babyai_package": "minigrid==3.0.0",
        },
    )
    write(DATA / "seal.json", {"plan_sha256": digest(DATA / "plan.json")})
    print(len(all_tasks), Counter(r["workload"] for r in tasks))


if __name__ == "__main__":
    main()
