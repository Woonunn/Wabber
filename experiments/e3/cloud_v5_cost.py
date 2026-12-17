"""Join fresh cloud receipts to SLS/CloudWatch native usage; keep absent prices null."""

import csv
import json
from collections import Counter, defaultdict
import os
import time
import boto3
from dotenv import load_dotenv
from alibabacloud_sls20201230.models import GetLogsRequest
from alibabacloud_tea_util.models import RuntimeOptions
from experiments.e3.cloud_v5 import (
    OUT,
    PROVIDERS,
    ROOT,
    prepare,
    deployments,
    read,
    write,
)
from experiments.e3.cloud_replay_report import price as ali_price
from experiments.e3.cloud_replay_aws import price_aws
from experiments.e3.evidence import usage_index


def collect(name, dep, p, records, *, category="native"):
    region = os.environ["AWS_REGION"]
    path = OUT / category / (name + ".json")
    path.parent.mkdir(exist_ok=True)
    start = int(min(r["started_epoch_s"] for r in records)) - 10
    end = int(time.time()) + 3
    events = []
    if p.startswith("ali"):
        from atsuite.ali.sls import AliSLS

        sls = AliSLS(dep["project"], os.environ["ATSUITE_ALI_SLS_LOCATION"])

        def chunk(a, b):
            res = sls.client.get_logs_with_options(
                sls.project,
                dep["logstore"],
                GetLogsRequest(
                    from_=a, to=b, query="* | SELECT * FROM log LIMIT 100000"
                ),
                {},
                RuntimeOptions(),
            )
            rows = res.body or []
            if len(rows) >= 100000:
                if b - a <= 1:
                    raise RuntimeError("Truncated SLS data")
                m = (a + b) // 2
                return chunk(a, m) + chunk(m, b)
            return rows

        for a in range(start, end, 600):
            events += chunk(a, min(end, a + 600))
    else:
        client = boto3.client("logs", region_name=region)
        kw = {
            "logGroupName": dep.get("usage_log_group") or dep["log_group"],
            "startTime": start * 1000,
            "endTime": end * 1000,
        }
        if p == "aws_lambda":
            kw["filterPattern"] = '"REPORT RequestId"'
        for page in client.get_paginator("filter_log_events").paginate(**kw):
            events.extend(page["events"])
    if path.exists():
        previous = read(path)
        start = min(start, previous["from_epoch"])
        merged = {
            e.get("eventId") or json.dumps(e, sort_keys=True): e
            for e in previous["events"]
        }
        merged.update(
            {e.get("eventId") or json.dumps(e, sort_keys=True): e for e in events}
        )
        events = list(merged.values())
    tmp = path.with_suffix(".tmp")
    write(tmp, {"events": events, "from_epoch": start, "to_epoch": end})
    tmp.replace(path)
    return usage_index(path, p)


def main(cohort="expanded", *, refresh=False):
    load_dotenv(ROOT / ".env")
    fx = read(ROOT / "results/e3-two-arm/initial-final/config.json")["routing"]["fx"]
    rows = [r for r in prepare() if r["cohort"] == cohort]
    jobs = {}
    groups = defaultdict(list)
    depmaps = {"base": deployments("base")}
    if (OUT / "expanded-deployments.json").exists():
        depmaps["expanded"] = deployments("expanded")
    fields = [
        "task",
        "workload",
        "cohort",
        "provider",
        "status",
        "success",
        "native_amount",
        "native_currency",
        "estimated_cny",
        "source_trace_sha256",
        "uid",
        "session_id",
        "llm_wait_s",
        "latency_s",
        "executed_tool_calls",
        "state_transfer_bytes",
        "native_receipt",
        "cost_evidence",
        "missing",
    ]
    for r in rows:
        for p in PROVIDERS:
            key = (r["task"], p)
            folder = OUT / "formal" / r["key"] / p
            f = folder / "result.json"
            jobs[key] = {
                "task": r["task"],
                "provider": p,
                "workload": r["workload"],
                "cohort": r["cohort"],
                "source_trace_sha256": r["source_trace_sha256"],
                "llm_wait_s": r["D_llm_s"],
                "status": "running" if folder.exists() else "pending",
            }
            if not f.exists():
                if (folder / "cancelled-before-dispatch").exists():
                    jobs[key]["status"] = "cancelled_before_dispatch"
                continue
            rec = read(f)
            j = jobs[key]
            j.update(
                success=rec["success"],
                uid=rec["uid"],
                latency_s=rec["latency_s"],
                executed_tool_calls=len(rec["tool_responses"]),
                session_id=rec.get("session", {}).get("provider_session_id"),
                native_receipt=str(f.relative_to(OUT)),
                status="usage_pending" if rec["success"] else "failed",
                missing=str(rec.get("error") or ""),
            )
            cost_path = folder / "cost.json"
            if (
                not refresh
                and cost_path.exists()
                and read(cost_path).get("total_cny") is not None
            ):
                apply_price(j, read(cost_path), cost_path, p)
                continue
            dep = depmaps[r["cohort"]].get(r["workload"] + ":" + p)
            if (folder / "deployment.json").exists():
                dep = read(folder / "deployment.json")
            if dep:
                groups[(dep["name"], p)].append((r, rec, dep, cost_path))

    def group(item):
        (name, p), items = item
        try:
            idx = collect(name, items[0][2], p, [i[1] for i in items])
        except Exception as e:
            print("log collection", name, type(e).__name__, str(e)[:120], flush=True)
            return
        for r, rec, dep, path in items:
            j = jobs[r["task"], p]
            try:
                cost = (
                    ali_price(rec, dep, idx)
                    if p.startswith("ali")
                    else price_aws(rec, dep, idx, fx, allow_native_stop_interval=True)
                )
                if rec.get("release_error") and p != "aws_lambda":
                    cost["missing"].append("Session or state cleanup unverified")
                    cost["total_cny"] = None
                write(path, cost)
                apply_price(j, cost, path, p)
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                j["missing"] += "; " + type(e).__name__ + ": " + str(e)[:160]

    for item in groups.items():
        group(item)
    prefix = "" if cohort == "expanded" else "original-incremental-"
    temp = OUT / (prefix + "task-platform-costs.tmp")
    with temp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(jobs.values())
    temp.replace(OUT / (prefix + "task-platform-costs.csv"))
    summary = {
        "planned": len(jobs),
        "statuses": dict(Counter(j["status"] for j in jobs.values())),
        "generated_epoch": time.time(),
        "model_calls": 0,
        "rate_basis": "repository ATSuite tariffs, native usage matched by request/session ID; historical FX; not invoice",
        "fx": fx,
        "ali_agentrun": "FC exclusive MCP session",
        "exclusions": "logs, registry, network, shared FC idle and minimum allocation",
    }
    if cohort == "expanded":
        by_task = {}
        for (task, provider), j in jobs.items():
            row = by_task.setdefault(
                task,
                {
                    "task": task,
                    "workload": j["workload"],
                    "llm_wait_s": j["llm_wait_s"],
                },
            )
            for suffix, field in (
                ("cny", "estimated_cny"),
                ("latency_s", "latency_s"),
                ("status", "status"),
            ):
                row[provider + "_" + suffix] = j.get(field)
        matrix = OUT / "task-cost-matrix.tmp"
        with matrix.open("w") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=next(iter(by_task.values())).keys()
            )
            writer.writeheader()
            writer.writerows(by_task.values())
        matrix.replace(OUT / "task-cost-matrix.csv")
        summary["fully_priced_tasks"] = sum(
            all(r[p + "_status"] == "priced" for p in PROVIDERS)
            for r in by_task.values()
        )
        summary["per_provider"] = {}
        for p in PROVIDERS:
            priced = [
                j
                for j in jobs.values()
                if j["provider"] == p and j["status"] == "priced"
            ]
            summary["per_provider"][p] = {
                "priced": len(priced),
                "priced_subtotal_cny": sum(j["estimated_cny"] for j in priced),
            }
    write(OUT / (prefix + "cost-summary.json"), summary)
    print(summary["statuses"], flush=True)


def apply_price(j, cost, path, p):
    j["cost_evidence"] = str(path.relative_to(OUT))
    j["estimated_cny"] = cost["total_cny"]
    j["native_currency"] = "CNY" if p.startswith("ali") else "USD"
    j["native_amount"] = (
        cost["total_cny"] if p.startswith("ali") else cost.get("total_usd")
    )
    j["state_transfer_bytes"] = cost.get("physical_tool_state_bytes")
    j["missing"] += "; ".join(cost.get("missing", []))
    if j["success"] and j["estimated_cny"] is not None:
        j["status"] = "priced"


if __name__ == "__main__":
    main("expanded")
    main("base")
