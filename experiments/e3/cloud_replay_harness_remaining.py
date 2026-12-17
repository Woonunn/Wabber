"""Finish the sealed DeepSeek Harness AWS cohort in the higher-memory account."""

import json
import os
import shutil
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import boto3
from dotenv import load_dotenv

from experiments.e3 import cloud_replay_aws as aws
from experiments.e3.cloud_replay import ROOT, write
from experiments.e3.cloud_replay_harness import ALI, AWS, HARNESS, MODEL, OUTPUT
from experiments.e3.manifest import digest

HIGH = OUTPUT / "aws-high-memory"
MEMORY_MB = 6144


def prepare() -> dict:
    """Pin the pending tasks, account and original images before deployment."""
    pending = json.loads((OUTPUT / "deferred-aws-tasks.json").read_text())
    account = boto3.client("sts").get_caller_identity()["Account"]
    assert account == os.environ["AWS_ACCOUNT_ID"] != pending["current_account_id"]
    assert all(":" + account + ":" in os.environ[k] for k in ("AWS_LAMBDA_ROLE_ARN", "AWS_AGENTCORE_ROLE_ARN"))
    assert pending["pending_tasks"] == len(pending["rows"]) == 17
    assert pending["source_memory_partition_sha256"] == digest(OUTPUT / "memory-partition.json")
    original = json.loads((OUTPUT / "selection.json").read_text())
    previous_deployments = json.loads((OUTPUT / "aws-regular/deployments.json").read_text())
    evidence = {**original["source_sha256"],
        str(OUTPUT / "deferred-aws-tasks.json"): digest(OUTPUT / "deferred-aws-tasks.json"),
        str(OUTPUT / "memory-partition.json"): digest(OUTPUT / "memory-partition.json")}
    evidence[str(OUTPUT / "aws-regular/deployments.json")] = digest(OUTPUT / "aws-regular/deployments.json")
    selection = {**original, "rows": pending["rows"], "source_sha256": evidence, "account_id": account,
        "counts": dict(Counter(r["workload"] for r in pending["rows"])), "planned_four_platform_executions": 68,
        "cloud_replays_planned": 34, "image_tag_prefix": "e3dsh-20261111",
        "deployment_name_prefix": "e3dshaws_remaining", "deployment_date": "20261111",
        "runtime_images": {p: previous_deployments["ScientificComputation:" + p]["image_id"] for p in AWS},
        "lambda_memory_mb": MEMORY_MB, "policy": "Only previously deferred tasks; preserve completed executions."}
    HIGH.mkdir(exist_ok=True)
    if (HIGH / "selection.json").exists():
        assert json.loads((HIGH / "selection.json").read_text()) == selection
        return selection
    for name, checksum in json.loads((OUTPUT / "collection-seal.json").read_text())["files"].items():
        assert digest(OUTPUT / name) == checksum, name
    archive = HIGH / "prior-artifacts/current-account"
    for name in ("formal/priced-aws.json", "formal/priced-four-platform.json", "collection-seal.json", "README.md"):
        target = archive / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUTPUT / name, target)
    for row in selection["rows"]:
        assert row["harness"] == HARNESS and row["model"] == MODEL
        assert row["workload"] == "ScientificComputation"
        for provider in AWS:
            assert not (OUTPUT / "formal" / row["key"] / provider / "result.json").exists()
    write(HIGH / "selection.json", selection)
    write(HIGH / "selection-seal.json", {"selection_sha256": digest(HIGH / "selection.json")})
    tasks = {r["task"] for r in selection["rows"]}
    ali = [r for r in json.loads((OUTPUT / "formal/priced.json").read_text())["records"] if r["task"] in tasks]
    assert len(ali) == 34
    (HIGH / "formal").mkdir(exist_ok=True)
    write(HIGH / "formal/priced.json", {"records": ali})
    return selection


def check_account(selection: dict) -> None:
    """Reject credential changes between phases and verify actual Lambda memory."""
    assert boto3.client("sts").get_caller_identity()["Account"] == selection["account_id"]
    for d in json.loads((HIGH / "deployments.json").read_text()).values():
        assert d["account_id"] == selection["account_id"]
        assert d["image_id"] == selection["runtime_images"][d["provider"]]
        if d["provider"] == "aws_lambda":
            actual = boto3.client("lambda", region_name=d["region"]).get_function_configuration(FunctionName=d["name"])
            assert actual["MemorySize"] == d["memory_mb"] == MEMORY_MB
            assert actual["State"] == "Active"


def merge(selection: dict) -> dict:
    """Publish complete pairs only, preserving all previous execution identities."""
    incoming = json.loads((HIGH / "formal/priced-aws.json").read_text())["records"]
    expected = {(r["task"], p) for r in selection["rows"] for p in AWS}
    assert len(incoming) == len(expected) == 34
    assert {(r["task"], r["provider"]) for r in incoming} == expected
    for r in incoming:
        assert r["harness"] == HARNESS and r["model"] == MODEL
        assert r["success"] and not r["skip_waits"] and not r["cost"]["missing"]
        if r["provider"] == "aws_lambda":
            assert r["state_cleanup"]["snapshot_deleted"]
            assert all(m["memory_limit_mb"] == MEMORY_MB and m["memory_used_mb"] <= MEMORY_MB for m in r["cost"]["native_metrics"])
        else:
            assert any(x["provider_session_id"] == r["session"]["provider_session_id"] and x["http_status"] == 200 for x in r["release_receipts"])
    previous = json.loads((OUTPUT / "formal/priced-aws.json").read_text())["records"]
    merged = aws.merge_records(previous, incoming)
    assert len(merged) == 426 and all(r["success"] and not r["cost"]["missing"] for r in merged)
    ali = json.loads((OUTPUT / "formal/priced.json").read_text())["records"]
    paired = ali + merged
    assert len(paired) == 852
    by_task = Counter(r["task"] for r in paired)
    assert len(by_task) == 213 and set(by_task.values()) == {4}
    for r in incoming:
        source = HIGH / "formal" / r["key"] / r["provider"]
        target = OUTPUT / "formal" / r["key"] / r["provider"]
        if not target.exists():
            shutil.copytree(source, target)
        assert digest(target / "result.json") == digest(source / "result.json")
    for p in (HIGH / "formal/native").glob("*.json"):
        shutil.copy2(p, OUTPUT / "formal/native" / p.name)
    write(OUTPUT / "formal/priced-aws.json", {"records": merged})
    write(OUTPUT / "formal/priced-four-platform.json", {"records": paired})
    for name, checksum in selection["source_sha256"].items():
        assert digest(Path(name)) == checksum, name
    summary = {"harness": HARNESS, "model": MODEL, "fully_paired_four_platform_tasks": 213,
        "successful_priced_executions": 852, "remaining_aws_tasks": 0, "added_aws_tasks": 17,
        "added_aws_executions": 34, "high_memory_account_id": selection["account_id"],
        "high_memory_lambda_mb": MEMORY_MB, "model_calls": 0,
        "providers": {p: {"executions": len(g := [r for r in paired if r["provider"] == p]),
            "total_cny": str(sum((Decimal(str(r["cost"]["total_cny"])) for r in g), Decimal(0))),
            **({"total_usd": str(sum((Decimal(str(r["cost"]["total_usd"])) for r in g), Decimal(0)))} if p in AWS else {})}
            for p in (*ALI, *AWS)},
        "limits": ["AWS Lambda uses 3008 MB for 196 tasks and 6144 MB for the remaining 17 tasks.",
            "Native usage tariff estimate, not invoice; same exclusions and archived FX as the original cohort.",
            "The original deferred manifest and current-account summary remain historical snapshots."]}
    write(OUTPUT / "summary-complete.json", summary)
    return summary


def main() -> None:
    """Deploy, preflight, replay and collect the remaining immutable traces."""
    load_dotenv(ROOT / ".env")
    selection = prepare()
    aws.OUTPUT = aws.PREVIOUS = aws.RETAIL = HIGH
    print(json.dumps({"stage": "deploy", "tasks": len(selection["rows"]), "account_id": selection["account_id"]}), flush=True)
    aws.deploy(MEMORY_MB)
    check_account(selection)
    for phase in ("preflight", "formal"):
        print(json.dumps({"stage": phase}), flush=True)
        check_account(selection)
        result = aws.run(phase, 12)
        assert result["all_successful"], result
    while True:
        check_account(selection)
        result = aws.collect("formal")
        print(json.dumps({"stage": "pricing", **result}), flush=True)
        if result["priced_executions"] == 34:
            break
        time.sleep(45)
    print(json.dumps({"stage": "complete", **merge(selection)}), flush=True)


if __name__ == "__main__":
    main()
