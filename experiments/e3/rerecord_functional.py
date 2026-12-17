"""Rerecord just the previous selection's timing-ambiguous cases on the official DeepSeek endpoint."""

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import os
import sqlite3
import subprocess
import sys
import tempfile

from experiments.e3 import capture_expansion as pilot
from experiments.e3 import expansion_replay as replay
from experiments.e3.expand_workloads import ROOT, write
from experiments.e3.manifest import digest

PARENT = replay.BANK / "replay-selection.json"
BANK = replay.BANK.with_name("workload-expansion-v5")
PRIOR_PLAN = ROOT / "traces/datasets/workload-expansion-v4/plan.json"
LEDGER = pilot.FIRST_RUN / "budget.sqlite"


def source():
    parent = replay.read(PARENT)
    assert digest(PRIOR_PLAN) == parent["plan_sha256"]
    plan = replay.read(PRIOR_PLAN)
    ids = parent["functional_only"]
    tasks = {t["id"]: t for t in plan["tasks"] if t["id"] in ids}
    assert len(ids) == len(tasks) == 85 and set(ids).isdisjoint(
        t["id"] for t in parent["cases"]
    )
    return parent, plan, tasks


def record(task):
    case = task["id"]
    raw = BANK / "recordings" / case
    if not raw.exists():
        with tempfile.TemporaryDirectory(prefix="wab-exp-") as tmp:
            env = dict(
                os.environ,
                ATSUITE_RUNTIME="mcp",
                PROVIDER="",
                ATSUITE_SESSION_ROOT=tmp,
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            )
            p = subprocess.run(
                [sys.executable, "-m", __spec__.name, "worker", case],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            if p.returncode:
                raise RuntimeError(p.stderr[-1800:])
    # Reuse the paid recording if export or verification is retried.
    replay.export(task, raw, bank=BANK)
    print(case, replay.read(raw / "result.json")["pass"], flush=True)


def publish(parent, plan, tasks):
    dest = BANK / "captures"
    eligible = [
        {**r, "directory": os.path.relpath(PARENT.parent / r["directory"], BANK)}
        for r in parent["cases"]
    ]
    previous_count = len(eligible)
    failed = []
    records = []
    api_count = cost = 0
    for case in tasks:
        folder = dest / case
        raw = BANK / "recordings" / case
        result = replay.read(raw / "result.json")
        spec = replay.read(folder / "replay.json")
        graph = replay.read(folder / "trace.atg.json")
        ver = replay.read(folder / "verification.json")
        assert (
            spec["measurement"]["original_tool_outputs"]
            and spec["measurement"]["exact_wait_placement"]
        )
        assert ver["tool_outputs_checked"] and ver["trace_sha256"] == digest(
            folder / "trace.atg.json"
        )
        assert (
            ver["replay_sha256"] == digest(folder / "replay.json")
            and ver["business_passed"] == result["pass"]
        )
        assert spec["source_result_sha256"] == digest(raw / "result.json") and spec[
            "source_tools_sha256"
        ] == digest(raw / "tools.json")
        tools = [n for n in graph["nodes"] if n["type"] == "tool_use"]
        replay.seal_native(
            raw, folder, graph, tools, {**ver, "exact_wait_placement": True}, spec
        )
        for file in sorted(raw.glob("api-*.json")):
            receipt = replay.read(file)
            assert (
                receipt["endpoint"] == pilot.ENDPOINT
                and receipt["response"]["model"] == pilot.MODEL
            )
            api_count += 1
            cost += receipt["upper_micro_cny"]
        row = {
            "id": case,
            "workload": spec["workload"],
            "source": "official-deepseek-rerun",
            "directory": "captures/" + case,
            "trace_sha256": ver["trace_sha256"],
        }
        records.append(
            {**row, "business_passed": result["pass"], "llm_calls": result["llm_calls"]}
        )
        if result["pass"]:
            eligible.append(row)
        else:
            failed.append(case)
    marker = replay.read(BANK / "batch.json")
    with closing(sqlite3.connect(LEDGER)) as db:
        n, confirmed, spent = db.execute(
            "SELECT count(*),count(usage),sum(hold) FROM calls WHERE rowid>?",
            (marker["last_rowid"],),
        ).fetchone()
    assert n == confirmed == api_count and spent == cost
    cumulative = marker["previous_micro_cny"] + spent
    assert cumulative <= replay.LIMIT_CNY * 1_000_000
    for row in eligible:
        assert digest(BANK / row["directory"] / "trace.atg.json") == row["trace_sha256"]
    kept = [t for t in plan["tasks"] if t["id"] not in failed]
    assert {t["id"] for t in kept} == {r["id"] for r in eligible} and len(kept) == len(
        eligible
    )
    revision = PRIOR_PLAN.parent.with_name(BANK.name)
    revision.mkdir(exist_ok=True)
    added_ids = set(plan["added_ids"])
    added = [t for t in kept if t["id"] in added_ids]
    new_plan = {
        **plan,
        "dataset_revision": revision.name,
        "tasks": kept,
        "added_ids": [t["id"] for t in added],
        "added_counts": dict(Counter(t["workload"] for t in added)),
        "counts": dict(Counter(t["workload"] for t in kept)),
    }
    write(revision / "plan.json", new_plan)
    write(
        revision / "seal.json",
        {
            "plan_sha256": digest(revision / "plan.json"),
            "parent_plan_sha256": digest(PRIOR_PLAN),
        },
    )
    selection = {
        **parent,
        "dataset": revision.name,
        "plan_sha256": digest(revision / "plan.json"),
        "parent_selection_sha256": digest(PARENT),
        "cases": eligible,
        "eligible_count": len(eligible),
        "excluded_failed": sorted(set(parent["excluded_failed"]) | set(failed)),
        "functional_only": [],
        "rerun_attempts": len(records),
        "rerun_passed": len(eligible) - previous_count,
        "rerun_failed": failed,
        "rerun_api_calls": api_count,
        "rerun_upper_cny": cost / 1e6,
        "rerun_rate_cny_per_million": {"all_input": 2, "output": 8},
        "rate_source": "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/",
        "upper_cny_cumulative": cumulative / 1e6,
        "model_api_calls_cumulative": parent["model_api_calls_cumulative"] + n,
    }
    write(
        BANK / "manifest.json",
        {
            "cases": records,
            "provider": "deepseek-official",
            "endpoint": pilot.ENDPOINT,
            "attempts_per_case": 1,
        },
    )
    write(BANK / "replay-selection.json", selection)
    catalog_file = ROOT / "traces/catalog.json"
    catalog = replay.read(catalog_file)
    entry = {
        "id": revision.name,
        "directory": "datasets/" + revision.name,
        "counts": new_plan["counts"],
        "passed_only": True,
    }
    existing = [e for e in catalog["datasets"] if e["id"] == revision.name]
    if not existing:
        catalog["datasets"].append(entry)
        temp = catalog_file.with_suffix(".rerun.tmp")
        write(temp, catalog)
        temp.replace(catalog_file)
    else:
        assert existing == [entry]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker"))
    parser.add_argument("case", nargs="?")
    args = parser.parse_args()
    parent, plan, tasks = source()
    if args.action == "worker":
        pilot.RUN = BANK / "recordings"
        pilot.REVISION = "v2"
        # Official peak rates, counting all input tokens as cache misses.
        pilot.INPUT_RATE, pilot.OUTPUT_RATE = 2, 8
        pilot.RESERVE = pilot.INPUT_RATE * 2**20 + pilot.OUTPUT_RATE * 2048
        pilot.LIMIT = replay.LIMIT_CNY * 1_000_000
        asyncio.run(pilot.capture(tasks[args.case], full=True))
        return
    for name in ["recordings", "staging", "captures"]:
        (BANK / name).mkdir(parents=True, exist_ok=True)
    with (BANK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (BANK / "replay-selection.json").exists():
            saved = replay.read(BANK / "replay-selection.json")
            if saved["parent_selection_sha256"] != digest(PARENT):
                raise ValueError("Parent selection changed after sealing")
            return
        if not (BANK / "batch.json").exists():
            with closing(sqlite3.connect(LEDGER)) as db:
                last, spent, n, confirmed = db.execute(
                    "SELECT max(rowid),sum(hold),count(*),count(usage) FROM calls"
                ).fetchone()
            assert (
                n == confirmed == parent["model_api_calls_cumulative"]
                and round(parent["upper_cny_cumulative"] * 1e6) == spent
            )
            write(
                BANK / "batch.json",
                {
                    "last_rowid": last,
                    "previous_micro_cny": spent,
                    "ids": list(tasks),
                    "parent_sha256": digest(PARENT),
                    "endpoint": pilot.ENDPOINT,
                    "model": pilot.MODEL,
                    "budget_cny": replay.LIMIT_CNY,
                },
            )
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(record, tasks.values()))
        publish(parent, plan, tasks)


if __name__ == "__main__":
    main()
