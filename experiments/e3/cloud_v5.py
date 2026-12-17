"""Run the frozen v5 selection with real waits and checkpoint every provider receipt."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from dotenv import load_dotenv

from experiments.e3.cloud_replay import ROOT, measure, write
from experiments.e3.manifest import digest

OUT = ROOT / "results/e3-four-cloud-v5"
SOURCE = (
    ROOT
    / "traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v5/replay-selection.json"
)
BASE = ROOT / "results/e3-codex-cloud-success-20261109"
AWS = BASE / "aws-deepseek-3008-20261110"
HIGH = BASE / "aws-deepseek-remaining-20261110"
RETAIL = ROOT / "results/e3-codex-cloud-retail-new-20261109"
PROVIDERS = ("ali_fc", "ali_agentrun", "aws_lambda", "aws_agentcore")


def read(path):
    return json.loads(path.read_text())


def prepare():
    source = read(SOURCE)
    path = OUT / "selection.json"
    if path.exists():
        data = read(path)
        assert data["source_sha256"] == digest(SOURCE)
        return data["rows"]
    rows = []
    for case in source["cases"]:
        d = (SOURCE.parent / case["directory"]).resolve()
        graph = read(d / "trace.atg.json")
        spec = read(d / "replay.json")
        assert (
            digest(d / "trace.atg.json") == case["trace_sha256"]
            and spec["original_business_passed"]
        )
        m = graph["measurement"]
        accesses = [
            a
            for n in graph["nodes"]
            for a in n.get("metadata", {}).get("logical_state", {}).get("accesses", [])
        ]
        rows.append(
            {
                "key": "deepseek-v4.1-flash--" + case["id"],
                "task": case["id"],
                "model": "deepseek-v4.1-flash",
                "harness": spec["harness"],
                "directory": str(d),
                "workload": case["workload"],
                "cohort": "base" if case["source"] == "archived" else "expanded",
                "source_trace_sha256": case["trace_sha256"],
                "business_passed": True,
                "D_llm_s": m["candidate_D_s"],
                "tool_calls": m["tool_calls"],
                "S_total_MiB": sum(a["bytes"] for a in accesses) / 2**20,
            }
        )
    assert (
        len(rows) == len({r["task"] for r in rows}) == source["eligible_count"] == 742
    )
    write(
        path,
        {
            "rows": rows,
            "source_sha256": digest(SOURCE),
            "providers": PROVIDERS,
            "planned": len(rows) * 4,
        },
    )
    return rows


def deployments(cohort):
    if cohort == "expanded":
        return read(OUT / "expanded-deployments.json")
    return {
        **read(RETAIL / "combined/deployments.json"),
        **read(AWS / "deployments.json"),
    }


def run(cohort, provider, workload, workers, generation="", tail=0, case=None):
    if cohort != "expanded":
        raise SystemExit("Original cohort closed by user instruction")
    rows = [r for r in prepare() if r["cohort"] == cohort and r["workload"] == workload]
    if not rows:
        return
    dep = deployments(cohort)[workload + ":" + provider]
    short = min(rows, key=lambda r: (r["tool_calls"], r["D_llm_s"]))

    def execute(row, phase):
        directory = OUT / phase
        p = directory / row["key"] / provider / "result.json"
        if p.exists():
            return read(p)
        if p.parent.exists():
            return {"success": False, "in_flight": True}
        try:
            res = measure(
                row, provider, dep, directory, skip_waits=phase.startswith("check")
            )
        except FileExistsError:
            if p.parent.is_dir():
                return {"success": False, "in_flight": True}
            raise
        write(p.parent / "deployment.json", dep)
        print(
            row["task"],
            provider,
            phase,
            res["success"],
            (res.get("error") or {}).get("message", "")[:120],
            flush=True,
        )
        return res

    phase = "check-" + cohort + generation
    if (
        not execute(short, phase)["success"]
        and not execute(short, phase + "-recheck")["success"]
    ):
        return
    if case:
        rows = [r for r in rows if r["task"] == case]
        if not rows:
            raise ValueError(case)
    if tail:
        rows = list(reversed(rows[-tail:]))
    # Stop admitting more requests after consecutive failures. Retain each receipt.
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(rows), workers):
            results = list(
                pool.map(lambda r: execute(r, "formal"), rows[i : i + workers])
            )
            if all(not r["success"] and not r.get("in_flight") for r in results):
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--cohort", choices=["expanded"], default="expanded")
    parser.add_argument("--provider", choices=PROVIDERS)
    parser.add_argument("--workload")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--generation", default="")
    parser.add_argument("--tail", type=int, default=0)
    parser.add_argument("--case")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    OUT.mkdir(exist_ok=True)
    if args.action == "prepare":
        prepare()
    else:
        run(
            args.cohort,
            args.provider,
            args.workload,
            args.workers,
            args.generation,
            args.tail,
            args.case,
        )
