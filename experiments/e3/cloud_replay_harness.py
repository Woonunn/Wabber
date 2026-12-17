"""Measure DeepSeek Harness traces on Aliyun and memory-screened AWS targets."""

import argparse
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import boto3
from dotenv import load_dotenv

from experiments.e3 import cloud_replay_aws as aws
from experiments.e3 import cloud_replay_report as ali_report
from experiments.e3.cloud_replay import ROOT, WORKLOADS, measure, write
from experiments.e3.cloud_replay_retail import deploy as deploy_ali_workload
from experiments.e3.evidence import number, usage_index
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows

OUTPUT = ROOT / "results/e3-deepseek-harness-cloud-20261111"
HARNESS = "deepseek-harness"
MODEL = "deepseek-v4.1-flash"
ALI = ("ali_fc", "ali_agentrun")
AWS = ("aws_lambda", "aws_agentcore")
PREFIX = "e3dsh-20261111"


def prepare() -> dict:
    """Preserve the selected Harness traces; overlay only their immutable payload."""
    rows, excluded, evidence = load_rows(ROOT / "traces/catalog.json", HARNESS, MODEL, "easy142-scientific71-v1")
    assert len(rows) == 213 and not excluded
    assert Counter(r["workload"] for r in rows) == dict.fromkeys(WORKLOADS, 71)
    context = OUTPUT / "image"
    context.mkdir(parents=True, exist_ok=False)
    payload = context / "replay"
    payload.mkdir()
    specs = {}
    for row in rows:
        row["key"] = MODEL + "--" + row["task"]
        source = Path(row["directory"])
        spec = json.loads((source / "replay.json").read_text())
        assert spec["harness"] == HARNESS and spec["model"] == MODEL
        specs[row["key"]] = spec
        if row["workload"] == "Filesystem":
            target = payload / "filesystem" / row["task"] / "inputs"
            shutil.copytree(source / "inputs", target)
        elif row["workload"] == "Retail":
            database = (source / spec["initial_state"]["file"]).resolve()
            assert digest(database) == digest(aws.PREVIOUS / "compact-image/replay/retail-db.json")
            evidence[str(database)] = digest(database)
        else:
            solution = source / "solution.npz"
            assert solution.exists()
            (payload / "solutions").mkdir(exist_ok=True)
            shutil.copy2(solution, payload / "solutions" / (row["key"] + ".npz"))
            evidence[str(solution)] = digest(solution)
    write(payload / "tasks.json", specs)
    shutil.copy2(ROOT / "experiments/e3/cloud_replay_tools.py", context / "cloud_replay_tools.py")
    bases = {"ali": "e3-codex-replay:20261109-final", "aws_lambda": "e3codex-aws-20261110-aws_lambda:latest",
             "aws_agentcore": "e3codex-aws-20261110-aws_agentcore-retail:latest"}
    base_ids = {}
    for provider, base in bases.items():
        base_ids[provider] = subprocess.check_output(["docker", "image", "inspect", base, "--format", "{{.Id}}"], text=True).strip()
        (context / ("Dockerfile." + provider)).write_text(
            f"FROM {base}\nCOPY replay /app/replay\nCOPY cloud_replay_tools.py /app/cloud_replay_tools.py\n")
    selection = {"rows": rows, "excluded": excluded, "harness": HARNESS, "model": MODEL,
        "dataset": "easy142-scientific71-v1", "source_sha256": evidence, "base_images": base_ids,
        "counts": dict(Counter(r["workload"] for r in rows)), "planned_four_platform_executions": 852,
        "model_calls": 0, "policy": "Frozen original DSH decisions and waits; real tools and independent final state checks. AWS over-limit cohort is deferred for later credentials."}
    write(OUTPUT / "selection.json", selection)
    write(OUTPUT / "selection-seal.json", {"selection_sha256": digest(OUTPUT / "selection.json"),
        "files": {str(p.relative_to(context)): digest(p) for p in context.rglob("*") if p.is_file()}})
    return {"tasks": len(rows), "harness": HARNESS, "counts": selection["counts"]}


def build() -> dict:
    """Reuse validated SDK/tool images rather than rebuilding runtime dependencies."""
    for provider in ("ali", *AWS):
        cmd = ["docker", "build", "--platform", "linux/arm64" if provider == "aws_agentcore" else "linux/amd64",
               "-f", str(OUTPUT / "image" / ("Dockerfile." + provider)), "-t", PREFIX + "-" + provider, str(OUTPUT / "image")]
        subprocess.run(cmd, check=True)
    return {"built": [PREFIX + "-" + p for p in ("ali", *AWS)]}


def deploy_ali() -> dict:
    """Clone six dedicated Aliyun functions; leave the Codex deployments intact."""
    for workload in WORKLOADS:
        short = {"Filesystem": "fs", "Retail": "retail", "ScientificComputation": "sci"}[workload]
        deploy_ali_workload(output=OUTPUT, image_tag=PREFIX + "-ali", workload=workload, prefix="e3dsh-" + short + "-20261111")
    return {"deployments": len(json.loads((OUTPUT / "deployments.json").read_text()))}


def selected_rows(family: str) -> list[dict]:
    """Never classify missing or uncertain memory evidence as safe."""
    selection = json.loads((OUTPUT / "selection.json").read_text())
    if family == "aws":
        allowed = set(json.loads((OUTPUT / "memory-partition.json").read_text())["regular_tasks"])
        return [r for r in selection["rows"] if r["task"] in allowed]
    return selection["rows"]


def run(family: str, phase: str, concurrency: int) -> dict:
    """Resume completed receipts while retaining all real state/cleanup evidence."""
    selection = json.loads((OUTPUT / "selection.json").read_text())
    seal = json.loads((OUTPUT / "selection-seal.json").read_text())
    assert digest(OUTPUT / "selection.json") == seal["selection_sha256"]
    for name, checksum in selection["source_sha256"].items():
        assert digest(Path(name)) == checksum, name
    rows = selected_rows(family)
    providers = ALI if family == "ali" else AWS
    deployments = json.loads((OUTPUT / ("deployments.json" if family == "ali" else "aws-regular/deployments.json")).read_text())
    if family == "aws":
        account = boto3.client("sts").get_caller_identity()["Account"]
        assert all(d["account_id"] == account for d in deployments.values())
        selected = json.loads((OUTPUT / "aws-regular/selection.json").read_text())
        assert {r["task"] for r in rows} == {r["task"] for r in selected["rows"]}
        assert digest(OUTPUT / "memory-partition.json") == selected["source_sha256"][str(OUTPUT / "memory-partition.json")]
    if phase == "preflight":
        tasks = {max((r for r in rows if r["workload"] == w), key=lambda r: (r["S_total_MiB"], r["tool_calls"]))["task"]
                 for w in {r["workload"] for r in rows}}
        if family == "aws":
            memory = json.loads((OUTPUT / "memory-partition.json").read_text())["memory_mb"]
            tasks.add(max(rows, key=lambda r: memory[r["task"]])["task"])
        else:
            for row in rows:
                graph = json.loads((Path(row["directory"]) / "trace.atg.json").read_text())
                if any(n["name"] == "read_media_file" for n in graph["nodes"]):
                    tasks.add(row["task"])
        rows = [r for r in rows if r["task"] in tasks]
    elif not json.loads((OUTPUT / (family + "-preflight-summary.json")).read_text())["all_successful"]:
        raise ValueError("All family preflight checks must pass before formal execution")
    destination = OUTPUT / ("preflight-" + family if phase == "preflight" else "formal")
    destination.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        jobs = []
        for row in rows:
            for provider in providers:
                path = destination / row["key"] / provider / "result.json"
                if path.exists():
                    results.append(json.loads(path.read_text()))
                else:
                    jobs.append(pool.submit(measure, row, provider, deployments[row["workload"] + ":" + provider],
                                            destination, skip_waits=phase == "preflight"))
        for job in as_completed(jobs):
            receipt = job.result()
            results.append(receipt)
            print(json.dumps({k: receipt.get(k) for k in ["key", "provider", "success", "error", "latency_s"]}), flush=True)
            write(OUTPUT / (family + "-" + phase + "-status.json"), {"planned": len(rows) * 2,
                "completed": len(results), "passed": sum(r["success"] for r in results)})
    summary = {"planned": len(rows) * 2, "completed": len(results), "passed": sum(r["success"] for r in results),
               "all_successful": len(results) == len(rows) * 2 and all(r["success"] for r in results)}
    write(OUTPUT / (family + "-" + phase + "-summary.json"), summary)
    return summary


def collect_ali(phase: str) -> dict:
    """Price only attributed native Aliyun IDs in the original receipt schema."""
    prefix = "preflight-ali" if phase == "preflight" else "formal"
    ali_report.collect(OUTPUT, prefix)
    deployments = json.loads((OUTPUT / "deployments.json").read_text())
    indexes = {key: ali_report._native_index(json.loads((OUTPUT / prefix / "native" / (d["name"] + ".json")).read_text())["events"])
               for key, d in deployments.items()}
    records = []
    for p in (OUTPUT / prefix).glob("*/*/result.json"):
        row = json.loads(p.read_text())
        if row["provider"] in ALI:
            key = row["workload"] + ":" + row["provider"]
            records.append({**row, "cost": ali_report.price(row, deployments[key], indexes[key])})
    write(OUTPUT / prefix / "priced.json", {"records": records})
    return {"records": len(records), "priced": sum(not r["cost"]["missing"] for r in records)}


def partition(limit_mb: float = 3008) -> dict:
    """Use this Harness's own request peaks, including initialization and verification."""
    rows = json.loads((OUTPUT / "selection.json").read_text())["rows"]
    records = json.loads((OUTPUT / "formal/priced.json").read_text())["records"]
    fc = {r["task"]: r for r in records if r["provider"] == "ali_fc"}
    deployments = json.loads((OUTPUT / "deployments.json").read_text())
    native = {w: ali_report._native_index(json.loads((OUTPUT / "formal/native" / (deployments[w + ":ali_fc"]["name"] + ".json")).read_text())["events"]) for w in WORKLOADS}
    peaks, regular, deferred, unknown = {}, [], [], []
    for row in rows:
        receipt = fc[row["task"]]
        assert receipt["success"] and not receipt["cost"]["missing"]
        peak = request_memory_peak(receipt, native[row["workload"]])
        if peak is None:
            unknown.append(row["task"])
            continue
        peaks[row["task"]] = peak
        (regular if peak <= limit_mb else deferred).append(row["task"])
    result = {"limit_mb": limit_mb, "harness": HARNESS, "memory_mb": peaks, "regular_tasks": sorted(regular),
        "over_limit_tasks": sorted(deferred), "memory_unknown_tasks": sorted(unknown),
        "basis": "This Harness's native Ali FC per-request memoryUsageMB maximum across initialize/tools/final validation; AWS boundary cases require preflight.",
        "current_account_id": boto3.client("sts").get_caller_identity()["Account"], "higher_memory_account_deferred_by_user": True}
    assert len(regular) + len(deferred) + len(unknown) == len(rows)
    write(OUTPUT / "memory-partition.json", result)
    return {"regular_tasks": len(regular), "over_limit_tasks": len(deferred), "unknown_tasks": len(unknown)}


def request_memory_peak(receipt: dict, index: dict) -> float | None:
    """Require valid peak evidence for every initialize, tool and verification call."""
    ids = [receipt.get("initialize", {}).get("provider_request_id"), *receipt["native_request_ids"],
           receipt.get("verification", {}).get("provider_request_id")]
    peaks = []
    for rid in ids:
        values = [number(e.get("memoryusagemb")) for e in index.get(rid, [])]
        valid = [v for v in values if v is not None and v >= 0]
        if not rid or not valid:
            return None
        peaks.append(max(valid))
    return max(peaks)


def aws_context() -> None:
    """Isolate AWS selection/deployment bookkeeping from all existing Codex data."""
    aws.OUTPUT = OUTPUT / "aws-regular"
    aws.PREVIOUS = OUTPUT
    aws.RETAIL = OUTPUT


def deploy_aws() -> dict:
    """Deploy only the current account's memory-screened cohort at 3008 MB."""
    aws_context()
    aws.OUTPUT.mkdir(exist_ok=True)
    selection = json.loads((OUTPUT / "selection.json").read_text())
    selected = {**selection, "rows": selected_rows("aws"), "account_id": os.environ["AWS_ACCOUNT_ID"],
                "image_tag_prefix": PREFIX, "deployment_name_prefix": "e3dshaws", "deployment_date": "20261111"}
    selected["source_sha256"] = {**selection["source_sha256"],
        str(OUTPUT / "memory-partition.json"): digest(OUTPUT / "memory-partition.json")}
    write(aws.OUTPUT / "selection.json", selected)
    return aws.deploy(3008)


def collect_aws(phase: str) -> dict:
    """Keep AWS logs/prices beside Aliyun and disclose every pending Session log."""
    from atsuite.aws.CloudWatch import AWSCloudWatch
    prefix = "preflight-aws" if phase == "preflight" else "formal"
    deployments = json.loads((OUTPUT / "aws-regular/deployments.json").read_text())
    account = boto3.client("sts").get_caller_identity()["Account"]
    assert all(d["account_id"] == account for d in deployments.values())
    records = [json.loads(p.read_text()) for p in (OUTPUT / prefix).glob("*/*/result.json") if p.parent.name in AWS]
    monitor, indexes = AWSCloudWatch(os.environ.get("AWS_REGION", "us-east-1")), {}
    native = OUTPUT / prefix / "native"
    native.mkdir(exist_ok=True)
    for key, d in deployments.items():
        group = [r for r in records if r["workload"] == d["workload"] and r["provider"] == d["provider"]]
        if not group:
            continue
        start = min(r["started_epoch_s"] for r in group) - 120
        end = time.time() + 180
        name = d.get("usage_log_group") or d["log_group"]
        events = monitor._filter_log_group_events(name, datetime.fromtimestamp(start, UTC), datetime.fromtimestamp(end, UTC))
        path = native / (d["name"] + ".json")
        write(path, {"events": events, "log_group": name, "start_epoch_s": start, "end_epoch_s": end})
        indexes[key] = usage_index(path, d["provider"])
    fx = json.loads((ROOT / "results/e3-two-arm/initial-final/config.json").read_text())["routing"]["fx"]
    priced = [{**r, "cost": aws.price_aws(r, deployments[r["workload"] + ":" + r["provider"]], indexes[r["workload"] + ":" + r["provider"]], fx)} for r in records]
    write(OUTPUT / prefix / "priced-aws.json", {"records": priced})
    ali = json.loads((OUTPUT / prefix.replace("preflight-aws", "preflight-ali") / "priced.json").read_text())["records"]
    selected = {r["task"] for r in priced}
    ali = [r for r in ali if r["task"] in selected]
    write(OUTPUT / prefix / "priced-four-platform.json", {"records": ali + priced})
    summary = {"executions": len(priced), "priced": sum(not r["cost"]["missing"] for r in priced),
        "missing": dict(Counter(m for r in priced for m in r["cost"]["missing"])),
        "providers": {p: {"executions": len(g := [r for r in priced if r["provider"] == p]),
            "total_usd": sum(r["cost"]["total_usd"] for r in g) if all(r["cost"]["total_usd"] is not None for r in g) else None} for p in AWS}}
    write(OUTPUT / ("aws-" + phase + "-pricing-summary.json"), summary)
    return summary


def main() -> None:
    """Run explicit resumable phases, without invoking the task model."""
    global OUTPUT
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "build", "deploy-ali", "run-ali", "collect-ali", "partition", "deploy-aws", "run-aws", "collect-aws"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phase", choices=["preflight", "formal"], default="formal")
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    if args.action in {"prepare", "build", "deploy-ali", "partition", "deploy-aws"}:
        result = {"prepare": prepare, "build": build, "deploy-ali": deploy_ali, "partition": partition, "deploy-aws": deploy_aws}[args.action]()
    elif args.action.startswith("run-"):
        result = run(args.action[4:], args.phase, args.concurrency)
    else:
        result = collect_ali(args.phase) if args.action == "collect-ali" else collect_aws(args.phase)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
