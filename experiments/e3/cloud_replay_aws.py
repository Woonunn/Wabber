"""Replay memory-screened DeepSeek traces on AWS beside their Aliyun evidence."""

import argparse
import base64
import copy
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import boto3
from dotenv import load_dotenv

from experiments.e3.cloud_replay import ROOT, WORKLOADS, measure, write
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows

PREVIOUS = ROOT / "results/e3-codex-cloud-success-20261109"
RETAIL = ROOT / "results/e3-codex-cloud-retail-new-20261109"
INITIAL_OUTPUT = PREVIOUS / "aws-deepseek-3008-20261110"
OUTPUT = INITIAL_OUTPUT
PROVIDERS = ("aws_lambda", "aws_agentcore")
MODEL = "deepseek-v4.1-flash"


def cohort(workload: str) -> Path:
    """Keep each AWS receipt next to the same trace's existing Aliyun receipts."""
    return RETAIL if workload == "Retail" else PREVIOUS


def prepare() -> dict:
    """Seal the conservative 3008 MB exclusion without changing original captures."""
    if (OUTPUT / "selection.json").exists():
        raise FileExistsError("Preserve the existing AWS selection")
    rows, excluded, evidence = load_rows(ROOT / "traces/catalog.json", "codex", MODEL, "combined-203-v1")
    memory_path = ROOT / "results/e3-deepseek-memory-over-3008-20261110.json"
    memory = json.loads(memory_path.read_text())
    blocked = set(memory["conservative_risk_tasks"])
    assert len(rows) == 203 and len(blocked) == 24 and not excluded
    assert blocked <= {row["task"] for row in rows}
    rows = [{**row, "key": MODEL + "--" + row["task"]} for row in rows if row["task"] not in blocked]
    assert len(rows) == 179
    OUTPUT.mkdir(parents=True, exist_ok=False)
    context = OUTPUT / "image"
    context.mkdir()
    old = PREVIOUS / "compact-image"
    for name in ("atsuite_sdk", "mcp"):
        shutil.copytree(old / name, context / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "atsuite/aws/s3.py", context / "atsuite_sdk/s3.py")
    for name in ("cloud_scientific.py", "implementation.py", "atsuite-manifest.json"):
        shutil.copy2(old / name, context / name)
    # Keep the latest Retail read-only synchronization fix used by its Aliyun cohort.
    shutil.copy2(RETAIL / "compact-image/cloud_replay_tools.py", context / "cloud_replay_tools.py")
    shutil.copytree(old / "replay", context / "replay", copy_function=os.link)
    specs = {row["key"]: json.loads((Path(row["directory"]) / "replay.json").read_text()) for row in rows}
    (context / "replay/tasks.json").unlink()
    write(context / "replay/tasks.json", specs)
    evidence[str(memory_path)] = digest(memory_path)
    selection = {"rows": rows, "excluded": sorted(blocked), "source_sha256": evidence,
        "model": MODEL, "dataset": "combined-203-v1", "counts": dict(Counter(r["workload"] for r in rows)),
        "cloud_replays_planned": len(rows) * 2, "model_calls": 0,
        "policy": "Exclude 20 request-confirmed plus 4 uncertain instance-only >3008 MB tasks; run the remaining 179 on both AWS providers.",
        "ali_cohorts": {w: str(cohort(w)) for w in WORKLOADS}}
    write(OUTPUT / "selection.json", selection)
    write(OUTPUT / "selection-seal.json", {"selection_sha256": digest(OUTPUT / "selection.json"),
        "files": {str(p.relative_to(context)): digest(p) for p in context.rglob("*") if p.is_file()}})
    return {k: v for k, v in selection.items() if k not in {"rows", "source_sha256", "excluded"}}


def prepare_remaining(previous_run: Path) -> dict:
    """Seal only previously excluded tasks and overlay the validated AWS images."""
    previous = json.loads((previous_run / "selection.json").read_text())
    rows, omitted, evidence = load_rows(ROOT / "traces/catalog.json", "codex", MODEL, "combined-203-v1")
    blocked = set(previous["excluded"])
    assert not omitted and blocked and len(rows) == len(previous["rows"]) + len(blocked)
    rows = [{**r, "key": MODEL + "--" + r["task"]} for r in rows if r["task"] in blocked]
    assert len(rows) == len(blocked)
    for row in rows:
        for provider in PROVIDERS:
            if (cohort(row["workload"]) / "formal" / row["key"] / provider / "result.json").exists():
                raise FileExistsError("Task already has an AWS execution: " + row["task"])
    context = OUTPUT / "image"
    context.mkdir(parents=True, exist_ok=False)
    tasks = {r["key"]: json.loads((Path(r["directory"]) / "replay.json").read_text()) for r in rows}
    write(context / "tasks.json", tasks)
    prefix = "e3codex-aws-remaining-20261110"
    images = {}
    for provider in PROVIDERS:
        base = "e3codex-aws-20261110-" + provider
        images[provider] = subprocess.check_output(
            ["docker", "image", "inspect", base, "--format", "{{.Id}}"], text=True).strip()
        (context / ("Dockerfile." + provider)).write_text(
            f"FROM {base}:latest\nCOPY tasks.json /app/replay/tasks.json\n")
    evidence[str((previous_run / "selection.json").resolve())] = digest(previous_run / "selection.json")
    selection = {"rows": rows, "excluded": [], "source_sha256": evidence, "model": MODEL,
        "dataset": "combined-203-v1", "counts": dict(Counter(r["workload"] for r in rows)),
        "cloud_replays_planned": len(rows) * 2, "model_calls": 0,
        "previous_run": str(previous_run.resolve()), "image_tag_prefix": prefix,
        "deployment_name_prefix": "e3codexaws_remaining", "base_images": images,
        "account_id": boto3.client("sts").get_caller_identity()["Account"],
        "policy": "Run previously memory-excluded tasks only; preserve original successful AWS executions.",
        "ali_cohorts": {w: str(cohort(w)) for w in WORKLOADS}}
    write(OUTPUT / "selection.json", selection)
    write(OUTPUT / "selection-seal.json", {"selection_sha256": digest(OUTPUT / "selection.json"),
        "files": {str(p.relative_to(context)): digest(p) for p in context.rglob("*") if p.is_file()}})
    return {"tasks": len(rows), "planned": len(rows) * 2, "image_tag_prefix": prefix}


def deploy(memory_mb: int = 3008) -> dict:
    """Create dedicated AWS targets without rebinding prior experiment functions."""
    from experiments.exp1.runner.deploy_e1a import agentcore_usage_delivery

    region = os.environ.get("AWS_REGION", "us-east-1")
    account = os.environ["AWS_ACCOUNT_ID"]
    if boto3.client("sts").get_caller_identity()["Account"] != account:
        raise ValueError("Configured and active AWS accounts differ")
    if not 128 <= memory_mb <= 10240:
        raise ValueError("Lambda memory must be between 128 and 10240 MB")
    selection = json.loads((OUTPUT / "selection.json").read_text())
    if selection.get("account_id", account) != account:
        raise ValueError("The sealed selection belongs to another AWS account")
    workloads = sorted({row["workload"] for row in selection["rows"]})
    repository = os.environ["ECR_REPOSITORY_NAME"]
    ecr = boto3.client("ecr", region_name=region)
    auth = ecr.get_authorization_token()["authorizationData"][0]
    username, password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    subprocess.run(["docker", "login", "--username", username, "--password-stdin", auth["proxyEndpoint"]],
                   input=password.encode(), check=True)
    images = {}
    for provider in PROVIDERS:
        tag = selection.get("image_tag_prefix", "e3codex-aws-20261110") + "-" + provider
        image_id = subprocess.check_output(["docker", "image", "inspect", tag, "--format", "{{.Id}}"], text=True).strip()
        uri = f"{account}.dkr.ecr.{region}.amazonaws.com/{repository}:{tag}-{image_id.split(':')[1][:12]}"
        subprocess.run(["docker", "tag", tag, uri], check=True)
        subprocess.run(["docker", "push", uri], check=True)
        tag_name = uri.rsplit(":", 1)[1]
        native = ecr.batch_get_image(repositoryName=repository, imageIds=[{"imageTag": tag_name}])["images"][0]
        manifest = json.loads(native["imageManifest"])
        if "manifests" in manifest:
            architecture = "amd64" if provider == "aws_lambda" else "arm64"
            children = [item for item in manifest["manifests"] if item.get("platform", {}).get("architecture") == architecture]
            if len(children) != 1:
                raise ValueError("AWS image must contain exactly one matching runtime architecture")
            image_digest = children[0]["digest"]
        else:
            image_digest = native["imageId"]["imageDigest"]
        # Lambda requires a single image manifest rather than a provenance/architecture index.
        images[provider] = {"image": uri.rsplit(":", 1)[0] + "@" + image_digest,
                            "image_id": image_id, "image_digest": image_digest}
    path = OUTPUT / "deployments.json"
    deployments = json.loads(path.read_text()) if path.exists() else {}
    lamb = boto3.client("lambda", region_name=region)
    agent = boto3.client("bedrock-agentcore-control", region_name=region)
    for workload in workloads:
        short = {"Filesystem": "fs", "Retail": "retail", "ScientificComputation": "sci"}[workload]
        common = {"PROJECT": f"uaibs-{account}", "E3_REPLAY_WORKLOAD": workload,
                  "ATSUITE_ALLOW_STATE_BOOTSTRAP": "false", "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}
        for provider in PROVIDERS:
            key = workload + ":" + provider
            if key in deployments:
                previous = deployments[key]
                if previous.get("account_id", previous["image"].split(".")[0]) != account:
                    raise ValueError("Deployment belongs to another AWS account; use a separate --output")
                if previous["image"] == images[provider]["image"]:
                    if provider == "aws_lambda" and previous["memory_mb"] != memory_mb:
                        raise ValueError("Preserve the deployed memory configuration; use a separate --output")
                    continue
                if provider == "aws_lambda":
                    lamb.update_function_code(FunctionName=previous["name"], ImageUri=images[provider]["image"])
                    lamb.get_waiter("function_updated_v2").wait(FunctionName=previous["name"])
                else:
                    actual = agent.get_agent_runtime(agentRuntimeId=previous["name"])
                    agent.update_agent_runtime(agentRuntimeId=previous["name"],
                        agentRuntimeArtifact={"containerConfiguration": {"containerUri": images[provider]["image"]}},
                        roleArn=actual["roleArn"], networkConfiguration=actual["networkConfiguration"],
                        protocolConfiguration=actual["protocolConfiguration"], environmentVariables=actual["environmentVariables"],
                        lifecycleConfiguration=actual["lifecycleConfiguration"])
                    deadline = time.monotonic() + 900
                    while True:
                        actual = agent.get_agent_runtime(agentRuntimeId=previous["name"])
                        if actual["status"] == "READY":
                            break
                        if actual["status"] == "FAILED" or time.monotonic() > deadline:
                            raise RuntimeError("AgentCore update did not become ready")
                        time.sleep(10)
                deployments[key] = {**previous, **images[provider]}
                write(path, deployments)
                print(json.dumps({"updated": key}), flush=True)
                continue
            name = selection.get("deployment_name_prefix", "e3codexaws") + "_" + short + "_" + selection.get("deployment_date", "20261110")
            if provider == "aws_lambda":
                name = name.replace("_", "-") + "-lambda"
                env = {**common, "PROVIDER": provider, "ATSUITE_RUNTIME": "function", "ATSUITE_STATE_SERVICE": name}
                lamb.create_function(FunctionName=name, Role=os.environ["AWS_LAMBDA_ROLE_ARN"],
                    Code={"ImageUri": images[provider]["image"]}, PackageType="Image", Architectures=["x86_64"],
                    MemorySize=memory_mb, Timeout=900, EphemeralStorage={"Size": 2048}, Environment={"Variables": env})
                lamb.get_waiter("function_active_v2").wait(FunctionName=name)
                url = lamb.create_function_url_config(FunctionName=name, AuthType="AWS_IAM")["FunctionUrl"]
                deployment = {"name": name, "endpoint": url, "memory_mb": memory_mb, "disk_mb": 2048,
                              "cpu": None, "log_group": "/aws/lambda/" + name}
            else:
                env = {**common, "PROVIDER": provider, "ATSUITE_RUNTIME": "mcp", "ATSUITE_STATE_SERVICE": name}
                created = agent.create_agent_runtime(agentRuntimeName=name,
                    agentRuntimeArtifact={"containerConfiguration": {"containerUri": images[provider]["image"]}},
                    roleArn=os.environ["AWS_AGENTCORE_ROLE_ARN"], networkConfiguration={"networkMode": "PUBLIC"},
                    protocolConfiguration={"serverProtocol": "MCP"}, environmentVariables=env,
                    lifecycleConfiguration={"idleRuntimeSessionTimeout": 300, "maxLifetime": 900})
                runtime_id = created["agentRuntimeId"]
                deadline = time.monotonic() + 900
                while True:
                    actual = agent.get_agent_runtime(agentRuntimeId=runtime_id)
                    if actual["status"] == "READY":
                        break
                    if actual["status"] == "FAILED" or time.monotonic() > deadline:
                        raise RuntimeError(str({k: actual.get(k) for k in ["status", "failureReason"]}))
                    print(json.dumps({"runtime": runtime_id, "status": actual["status"]}), flush=True)
                    time.sleep(10)
                try:
                    agent.create_agent_runtime_endpoint(agentRuntimeId=runtime_id, name="DEFAULT")
                except agent.exceptions.ConflictException:
                    pass
                delivery = agentcore_usage_delivery(actual["agentRuntimeArn"], runtime_id, region)
                url = f"https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{quote(actual['agentRuntimeArn'], safe='')}/invocations?qualifier=DEFAULT"
                deployment = {"name": runtime_id, "runtime_name": name, "runtime_arn": actual["agentRuntimeArn"],
                    "endpoint": url, "cpu": None, "memory_mb": None, "disk_mb": None,
                    "resource_basis": "Native on-demand AgentCore allocation; price measured usage, not requested resources",
                    "usage_log_group": delivery["log_group"], "usage_delivery": delivery}
            deployments[key] = {**deployment, **images[provider], "provider": provider, "workload": workload,
                                "region": region, "account_id": account, "state_bucket": common["PROJECT"]}
            write(path, deployments)
            print(json.dumps({"deployed": key, "name": deployment["name"]}), flush=True)
    for workload in workloads:
        name = "deployments-aws.json" if OUTPUT == INITIAL_OUTPUT else "deployments-" + OUTPUT.name + ".json"
        destination = cohort(workload) / name
        current = json.loads(destination.read_text()) if destination.exists() else {}
        current.update({k: v for k, v in deployments.items() if v["workload"] == workload})
        write(destination, current)
    return deployments


def run(phase: str, concurrency: int) -> dict:
    """Preserve identical waits/results and retain every attempt's native receipt."""
    selection = json.loads((OUTPUT / "selection.json").read_text())
    seal = json.loads((OUTPUT / "selection-seal.json").read_text())
    assert digest(OUTPUT / "selection.json") == seal["selection_sha256"]
    for name, checksum in selection["source_sha256"].items():
        assert digest(Path(name)) == checksum, name
    deployments = json.loads((OUTPUT / "deployments.json").read_text())
    rows = selection["rows"]
    if phase == "preflight":
        rows = [max((r for r in rows if r["workload"] == w), key=lambda r: (r["S_total_MiB"], r["tool_calls"]))
                for w in sorted({r["workload"] for r in rows})]
    elif not json.loads((OUTPUT / "preflight-summary.json").read_text())["all_successful"]:
        raise RuntimeError("All AWS preflight executions must succeed first")
    jobs, results = {}, []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for row in rows:
            for provider in PROVIDERS:
                destination = cohort(row["workload"]) / ("preflight-aws" if phase == "preflight" else "formal")
                result_path = destination / row["key"] / provider / "result.json"
                if result_path.exists():
                    results.append(json.loads(result_path.read_text()))
                    continue
                jobs[pool.submit(measure, row, provider, deployments[row["workload"] + ":" + provider],
                                 destination, skip_waits=phase == "preflight")] = row["key"], provider
        for job in as_completed(jobs):
            result = job.result()
            results.append(result)
            print(json.dumps({k: result.get(k) for k in ["key", "provider", "success", "latency_s", "error"]}), flush=True)
            write(OUTPUT / (phase + "-status.json"), {"planned": len(rows) * 2, "completed": len(results),
                                                     "passed": sum(r["success"] for r in results)})
    summary = {"planned": len(rows) * 2, "completed": len(results), "passed": sum(r["success"] for r in results),
               "all_successful": len(results) == len(rows) * 2 and all(r["success"] for r in results), "model_calls": 0}
    write(OUTPUT / (phase + "-summary.json"), summary)
    return summary


def _terminal_usage_in_stop_interval(events, session_id, stop_started_s, stop_ack_s):
    """A final fractional meter interval can end while the successful stop call is in flight."""
    ticks = {}
    for event in events:
        data = json.loads(event["message"])
        if data["attributes"].get("session.id") != session_id:
            continue
        ms = data["event_timestamp"]
        elapsed = data["attributes"].get("time_elapsed_seconds")
        if not isinstance(elapsed, (float, int)) or not 0 < elapsed <= 1:
            return False
        if ms in ticks and ticks[ms] != elapsed:
            return False
        ticks[ms] = elapsed
    times = sorted(ticks)
    if len(times) < 2 or not 0 < ticks[times[-1]] < 1 or not stop_started_s*1000 <= times[-1] <= stop_ack_s*1000:
        return False
    # AWS emits elapsed time to two decimal places, timestamps to millisecond precision.
    return all(abs((b-a) - 1000*ticks[b]) <= 11 for a,b in zip(times,times[1:]))


def price_aws(row: dict, deployment: dict, index: dict, fx: dict, *, allow_native_stop_interval=False) -> dict:
    """Use central AWS tariffs, retaining USD lines and explicit CNY normalization."""
    from atsuite.analysis.api import price_metrics
    from atsuite.analysis.model import ProviderMetric, RunContext, StateObservation
    from atsuite.aws.CloudWatch import AWSCloudWatch
    from experiments.e3.evidence import number
    from experiments.exp1.runner.provider_usage import session_usage

    provider = row["provider"]
    missing, metrics, state = [], [], []
    if provider == "aws_lambda":
        if row.get("release_error"):
            missing.append("Lambda snapshot cleanup failed; retained storage is not fully bounded")
        responses = [row.get("initialize", {}), *[t["response"] for t in row["tool_responses"]]]
        if row.get("verification"):
            responses.append(row["verification"])
        for response in responses:
            rid = response.get("provider_request_id")
            events = {e["message"]: e for e in index.get(rid, [])}
            if not rid or len(events) != 1:
                missing.append("Missing/conflicting Lambda REPORT: " + str(rid))
                continue
            fields = AWSCloudWatch._parse_lambda_logs(None, list(events.values()))
            if fields.get("billed_duration_ms") is None or fields.get("memory_limit_mb") != deployment["memory_mb"]:
                missing.append("Missing billed duration or mismatched memory: " + rid)
                continue
            metrics.append(ProviderMetric(rid, provider, "native_request", fields={
                **fields, "memory": deployment["memory_mb"], "disk": deployment["disk_mb"]}))
        syncs = [(t["response"].get("result") or {}).get("state_sync", {}) for t in row["tool_responses"]]
        syncs += [r.get("provider_metadata", {}).get("state_sync", {}) for r in
                  [row.get("initialize", {}), row.get("verification", {})]]
        reads = sum(bool(s.get("load_ms")) or bool(s.get("load_bytes")) for s in syncs)
        writes = sum(bool(s.get("save_bytes")) for s in syncs)
        maximum = max((max(s.get("save_bytes") or 0, s.get("load_bytes") or 0) for s in syncs), default=0)
        state.append(StateObservation(row["uid"], provider, "snapshot", size_gb=maximum / 1024**3,
            operation_count=reads + 2 * writes, started_at=row["started_epoch_s"], ended_at=row["completed_epoch_s"],
            metadata={"read_operations": reads, "write_operations": 2 * writes,
                      "basis": "Snapshot GET/PUT and writer-lock PUT; S3 DELETE is free"}))
        native_usage = {"requests": [metric.fields for metric in metrics], "snapshot_reads": reads,
                        "snapshot_writes": writes, "writer_lock_puts": writes,
                        "state_delete_operations": writes + 1, "max_snapshot_bytes": maximum}
    else:
        sid = row.get("session", {}).get("provider_session_id")
        native_usage = session_usage(index.get(sid, []), sid)
        native_usage.pop("raw_events")
        stops = [r for r in (row.get("release_receipts") or []) if r.get("provider_session_id") == sid and r.get("http_status") == 200]
        if not sid or native_usage["vcpu_hours"] is None or native_usage["memory_gb_hours"] is None:
            missing.append("Native AgentCore Session usage pending")
        elif not stops:
            missing.append("Successful StopRuntimeSession receipt missing")
        else:
            last = native_usage["residence"]["last_usage_epoch_ms"]
            stop_ack = max(r["closed_epoch_s"] for r in stops)
            if last is None or last < stop_ack * 1000:
                if allow_native_stop_interval and _terminal_usage_in_stop_interval(index.get(sid, []), sid, row["completed_epoch_s"], stop_ack):
                    native_usage["termination_basis"] = "Continuous native series ends in fractional tick during successful StopRuntimeSession; client acknowledgement received later."
                else:
                    missing.append("AgentCore termination-tail usage pending")
            metrics.append(ProviderMetric(sid, provider, "agentcore_usage", fields={
                **native_usage, "runtime_name": deployment["name"]}))
    context = RunContext(row["uid"], provider, "cloudwatch", "Codex AWS replay", row["task"], "", "")
    native_lines = [line.to_dict() for line in price_metrics(context, metrics, state)]
    if not metrics:
        missing.append("No attributable native priced metrics")
    usd = sum(line["amount"] for line in native_lines)
    rate = fx["rates"]["USD"]
    lines = []
    for line in native_lines:
        converted = copy.deepcopy(line)
        converted.update(amount=line["amount"] * rate, currency="CNY")
        converted["metadata"].update(native_amount=line["amount"], native_currency="USD", cny_per_usd=rate)
        lines.append(converted)
    syncs = [(t["response"].get("result") or {}).get("state_sync", {}) for t in row["tool_responses"]]
    return {"total_cny": usd * rate if not missing else None, "total_usd": usd if not missing else None,
            "currency": "CNY", "native_currency": "USD", "fx": fx, "missing": missing, "lines": lines,
            "native_lines": native_lines, "native_metrics": [metric.fields for metric in metrics],
            "native_usage": native_usage, "observed_subtotal_usd": usd,
            "physical_tool_state_bytes": sum((s.get("load_bytes") or 0) + (s.get("save_bytes") or 0) for s in syncs),
            "tool_state_sync_s": sum(s.get("total_ms", 0) for s in syncs) / 1000,
            "basis": "ATSuite AWS tariff applied to native REPORT/Session usage; USD retained and CNY normalized using archived comparison FX, not invoice",
            "excluded": "Task model APIs, log/image-registry charges, network transfer, and retention beyond recorded snapshot cleanup"}


def merge_records(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """Append new tasks without replacing a different execution of an old task."""
    merged = {}
    for row in [*existing, *incoming]:
        key = row["model"], row["task"], row["provider"]
        if key in merged and merged[key]["uid"] != row["uid"]:
            raise ValueError("Conflicting AWS execution for " + str(key))
        merged[key] = row
    return list(merged.values())


def collect(phase: str = "formal") -> dict:
    """Store AWS logs/priced records alongside Aliyun, preserving original files."""
    from atsuite.aws.CloudWatch import AWSCloudWatch
    from experiments.e3.evidence import usage_index

    deployments = json.loads((OUTPUT / "deployments.json").read_text())
    selection = json.loads((OUTPUT / "selection.json").read_text())
    prefix = "formal" if phase == "formal" else "preflight-aws"
    rows = []
    for row in selection["rows"]:
        for provider in PROVIDERS:
            path = cohort(row["workload"]) / prefix / row["key"] / provider / "result.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
    if not rows:
        raise ValueError("No AWS replay receipts")
    region = os.environ.get("AWS_REGION", "us-east-1")
    monitor = AWSCloudWatch(region)
    indexes = {}
    for key, deployment in deployments.items():
        owned = [r for r in rows if r["provider"] == deployment["provider"] and r["workload"] == deployment["workload"]]
        if not owned:
            continue
        start = min(r["started_epoch_s"] for r in owned) - 120
        end = max([time.time(), *[r["completed_epoch_s"] for r in owned],
                   *[s["closed_epoch_s"] for r in owned for s in (r.get("release_receipts") or [])]]) + 180
        group = deployment.get("usage_log_group") or deployment["log_group"]
        events = monitor._filter_log_group_events(group, datetime.fromtimestamp(start, UTC), datetime.fromtimestamp(end, UTC))
        native = cohort(deployment["workload"]) / prefix / "native"
        native.mkdir(exist_ok=True)
        path = native / (deployment["name"] + ".json")
        write(path, {"events": events, "start_epoch_s": start, "end_epoch_s": end,
                     "log_group": group, "scope": "Raw CloudWatch window; only attributed native IDs are priced"})
        indexes[key] = usage_index(path, deployment["provider"])
    fx = json.loads((ROOT / "results/e3-two-arm/initial-final/config.json").read_text())["routing"]["fx"]
    priced = [{**row, "cost": price_aws(row, deployments[row["workload"] + ":" + row["provider"]],
               indexes[row["workload"] + ":" + row["provider"]], fx)} for row in rows]
    for destination in (PREVIOUS, RETAIL):
        group = [r for r in priced if cohort(r["workload"]) == destination]
        if not group:
            continue
        if phase == "formal" and OUTPUT != INITIAL_OUTPUT:
            for name in ("priced-aws.json", "priced-four-platform.json"):
                original = destination / prefix / name
                archive = OUTPUT / "prior-artifacts" / destination.name / name
                if original.exists() and not archive.exists():
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(original, archive)
        if phase == "formal" or OUTPUT != INITIAL_OUTPUT:
            existing = destination / prefix / "priced-aws.json"
            group = merge_records(json.loads(existing.read_text())["records"] if existing.exists() else [], group)
        write(destination / prefix / "priced-aws.json", {"records": group})
        if phase == "formal":
            selected = {r["task"] for r in group}
            ali = [r for r in json.loads((destination / "formal/priced.json").read_text())["records"]
                   if r["model"] == MODEL and r["task"] in selected]
            assert len(ali) == len(selected) * 2
            write(destination / "formal/priced-four-platform.json", {"records": ali + group})
    summary = {"executions": len(priced), "successful_executions": sum(r["success"] for r in priced),
        "priced_executions": sum(r["cost"]["total_usd"] is not None for r in priced),
        "missing": dict(Counter(m for r in priced for m in r["cost"]["missing"])),
        "providers": {p: {"executions": len(group := [r for r in priced if r["provider"] == p]),
            "successes": sum(r["success"] for r in group),
            "priced": sum(r["cost"]["total_usd"] is not None for r in group),
            "total_usd": sum(r["cost"]["total_usd"] for r in group) if all(r["cost"]["total_usd"] is not None for r in group) else None,
            "observed_subtotal_usd": sum(r["cost"]["observed_subtotal_usd"] for r in group)} for p in PROVIDERS},
        "fx": fx, "model_calls": 0}
    write(OUTPUT / (phase + "-pricing-summary.json"), summary)
    return summary


def main() -> None:
    """Run an explicit phase; original Aliyun artifacts are never overwritten."""
    global OUTPUT
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "prepare-remaining", "deploy", "preflight", "formal", "collect"])
    parser.add_argument("--output", type=Path, default=INITIAL_OUTPUT)
    parser.add_argument("--previous-run", type=Path, default=INITIAL_OUTPUT)
    parser.add_argument("--memory-mb", type=int, default=3008)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--phase", choices=["preflight", "formal"], default="formal")
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    if args.action == "prepare":
        result = prepare()
    elif args.action == "prepare-remaining":
        result = prepare_remaining(args.previous_run)
    elif args.action == "deploy":
        result = deploy(args.memory_mb)
    elif args.action in {"preflight", "formal"}:
        result = run(args.action, args.concurrency)
    else:
        result = collect(args.phase)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
