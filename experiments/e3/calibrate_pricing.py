"""Audit prices against measured native usage and archived tariffs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from atsuite.analysis.api import price_metrics
from atsuite.analysis.model import ProviderMetric, RunContext, StateObservation
from atsuite.provider_model.analytical import price_usage
from experiments.e3.manifest import digest

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = ("ali_fc", "ali_agentrun", "aws_lambda", "aws_agentcore")
DEFAULT_CLOUDS = [ROOT / "results" / name for name in (
    "e3-codex-cloud-success-20261109", "e3-codex-cloud-retail-new-20261109",
)]


def verify_native(rows: list[dict], cloud: Path, sources: dict) -> int:
    """Re-extract usage from sealed raw logs; never trust archived price amounts."""
    from experiments.e3.cloud_replay_aws import price_aws
    from experiments.e3.cloud_replay_report import price
    from experiments.e3.evidence import usage_index

    deployment_path = cloud / "deployments.json"
    deployments = json.loads(deployment_path.read_text())
    sources[str(deployment_path)] = digest(deployment_path)
    cache, lambda_index = {}, defaultdict(list)
    folder = cloud / "formal/native"
    for path in folder.glob("*-lambda.json"):
        sources[str(path)] = digest(path)
        for key, events in usage_index(path, "aws_lambda").items():
            lambda_index[key].extend(events)
    for row in rows:
        provider = row["provider"]
        if provider == "aws_lambda":
            m = row["cost"]["native_metrics"][0]
            deployment, index = {"memory_mb": m["memory"], "disk_mb": m["disk"]}, lambda_index
        else:
            deployment = ({"name": row["cost"]["native_metrics"][0]["runtime_name"]} if provider == "aws_agentcore"
                          else deployments[row["workload"] + ":" + provider])
            path = folder / (deployment["name"] + ".json")
            if path not in cache:
                if not path.exists():
                    raise ValueError("Missing raw usage log: " + str(path))
                sources[str(path)] = digest(path)
                cache[path] = usage_index(path, provider)
            index = cache[path]
        recomputed = (price_aws(row, deployment, index, row["cost"]["fx"]) if provider.startswith("aws_")
                      else price(row, deployment, index))
        if recomputed["missing"] or recomputed["native_metrics"] != row["cost"]["native_metrics"]:
            raise ValueError("Archived native counters differ from raw logs: " + row["uid"])
    return len(rows)


def responses(row: dict) -> list[dict]:
    """Include initialization and verification exactly once, outside tool topology."""
    return [row["initialize"], *[t["response"] for t in row["tool_responses"]], row["verification"]]


def sync(response: dict) -> dict:
    """Use the common envelope, falling back to the traced tool result."""
    return (response.get("result") or {}).get("state_sync", response.get("provider_metadata", {}).get("state_sync", {}))


def snapshot(row: dict) -> StateObservation | None:
    """Retain the collector's documented snapshot/lock approximation separately."""
    if row["provider"] not in {"ali_fc", "aws_lambda"}:
        return None
    transfers = [sync(r) for r in responses(row)]
    reads = sum(bool(s.get("load_ms")) or bool(s.get("load_bytes")) for s in transfers)
    writes = sum(bool(s.get("save_bytes")) for s in transfers)
    size = max((max(s.get("load_bytes", 0), s.get("save_bytes", 0)) for s in transfers), default=0)
    writes = 3 * writes + 1 if row["provider"] == "ali_fc" else 2 * writes
    return StateObservation(row["uid"], row["provider"], "snapshot", size_gb=size / 2**30,
        operation_count=reads + writes, started_at=row["started_epoch_s"], ended_at=row["completed_epoch_s"],
        metadata={"read_operations": reads, "write_operations": writes})


def native_usage(row: dict) -> dict:
    """Convert sealed provider counters into explicit units; never read saved prices."""
    provider, metrics = row["provider"], row["cost"]["native_metrics"]
    if not metrics or row["cost"]["missing"] or not row["success"] or row["skip_waits"]:
        raise ValueError("Incomplete native evidence: " + row["uid"])
    usage = dict.fromkeys(("cpu_s", "memory_gb_s", "disk_gb_s", "invocations", "read", "write",
                           "storage_gb_s", "transfer_gb"), 0.0)
    if provider == "aws_agentcore":
        if len(metrics) != 1 or not row.get("release_receipts"):
            raise ValueError("AgentCore needs one Session usage aggregate and release evidence")
        usage.update(cpu_s=metrics[0]["vcpu_hours"] * 3600, memory_gb_s=metrics[0]["memory_gb_hours"] * 3600)
    else:
        if provider != "ali_agentrun" and len(metrics) != row["tool_calls"] + 2:
            raise ValueError("Native invocations must include initialization and verification")
        for m in metrics:
            if provider == "aws_lambda":
                active = m["billed_duration_ms"] / 1000
                resident = active
                free_disk = .5
            else:
                active = math.ceil(m["duration_ms"]) / 1000
                resident = max(active, math.ceil(m.get("session_duration_ms", m["duration_ms"])) / 1000)
                free_disk = 10
                usage["cpu_s"] += m["cpu"] * active
            usage["memory_gb_s"] += m["memory"] / 1024 * resident
            usage["disk_gb_s"] += max(0, m["disk"] / 1024 - free_disk) * resident
            usage["invocations"] += m.get("request_count", 1)
    state = snapshot(row)
    if state:
        usage.update(read=state.metadata["read_operations"], write=state.metadata["write_operations"],
                     storage_gb_s=state.size_gb * (state.ended_at - state.started_at))
    return usage


def reference_cost(usage: dict, provider: str) -> float:
    """Independent equations from docs/billing.zh.md, excluding account allowances."""
    u = usage
    if provider.startswith("ali_"):
        return (.00011 * u["cpu_s"] + .0000165 * u["memory_gb_s"] + .0000055 * u["disk_gb_s"]
                + .000000825 * u["invocations"] + .000001 * (u["read"] + u["write"])
                + .126 / (30 * 24 * 3600) * u["storage_gb_s"])
    storage = .0000004 * u["read"] + .000005 * u["write"] + .023 / (30 * 24 * 3600) * u["storage_gb_s"]
    if provider == "aws_lambda":
        return .0000166667 * u["memory_gb_s"] + .0000000309 * u["disk_gb_s"] + .0000002 * u["invocations"] + storage
    return .0895 / 3600 * u["cpu_s"] + .00945 / 3600 * u["memory_gb_s"] + storage


def native_price(row: dict) -> float:
    """Exercise the public analysis pricing entry point on the sealed counters."""
    provider = row["provider"]
    metrics = [ProviderMetric(str(i), provider, "agentcore_usage" if provider == "aws_agentcore" else "native_request", fields=m)
               for i, m in enumerate(row["cost"]["native_metrics"])]
    state = snapshot(row)
    context = RunContext(row["uid"], provider, "", "pricing audit", row["task"], "", "")
    return sum(line.amount for line in price_metrics(context, metrics, [state] if state else []))


def error_summary(rows: list[dict]) -> dict:
    """Report per-request failures; a small total error cannot hide large outliers."""
    errors = sorted(abs(r["estimate"] / r["reference"] - 1) for r in rows)
    return {"count": len(rows), "within_10pct": sum(e <= .1 + 1e-12 for e in errors),
            "all_within_10pct": bool(rows) and all(e <= .1 + 1e-12 for e in errors),
            "mape": sum(errors) / len(errors) if errors else None,
            "p90_ape": errors[math.ceil(.9 * len(errors)) - 1] if errors else None,
            "max_ape": max(errors, default=None),
            "total_relative_error": abs(sum(r["estimate"] * r.get("cny_per_unit", 1) for r in rows)
                                        / sum(r["reference"] * r.get("cny_per_unit", 1) for r in rows) - 1) if rows else None}


def audit(clouds: list[Path], output: Path) -> dict:
    """Compare the native pricing paths with an independent tariff calculation."""
    output.mkdir(parents=True, exist_ok=False)
    cards = json.loads((ROOT / "experiments/exp1/configs/stage6-tariffs.json").read_text())
    records, sources, verified = {}, {}, 0
    for cloud in clouds:
        path = cloud / "formal/priced-four-platform.json"
        sources[str(path)] = digest(path)
        rows = [r for r in json.loads(path.read_text())["records"] if r["model"] == "deepseek-v4.1-flash"]
        verified += verify_native(rows, cloud, sources)
        for row in rows:
            key = row["task"], row["provider"]
            if key in records:
                raise ValueError("Duplicate matched execution")
            records[key] = row
    tasks = sorted({t for t, _ in records})
    if set(records) != {(t, p) for t in tasks for p in PROVIDERS}:
        raise ValueError("Every task needs all four platforms")
    units = {key: native_usage(r) for key, r in records.items()}
    native = []
    for key, row in records.items():
        ref = reference_cost(units[key], row["provider"])
        for method, estimate in (("analysis", native_price(row)), ("resource", price_usage(units[key], cards[row["provider"]])["total"])):
            native.append({"task": row["task"], "provider": row["provider"], "method": method,
                           "currency": cards[row["provider"]]["currency"],
                           "estimate": estimate, "reference": ref})
    summary = {"tasks": len(tasks), "native_executions": len(records), "raw_log_verified_executions": verified, "source_sha256": sources,
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__),
            ROOT / "atsuite/analysis/pricing.py", ROOT / "atsuite/provider_model/analytical.py",
            ROOT / "experiments/exp1/configs/stage6-tariffs.json",
            ROOT / "experiments/e3/cloud_replay_aws.py", ROOT / "experiments/e3/cloud_replay_report.py",
            ROOT / "docs/billing.zh.md"]},
        "native": {p: {method: error_summary([r for r in native if r["provider"] == p and r["method"] == method])
                       for method in ("analysis", "resource")} for p in PROVIDERS},
        "reference": "Independent public-rate equations applied to native resource counters, not an invoice or archived cost totals",
        "scope": "Native compute and traced snapshot storage; excludes unallocated FC shared idle/hourly minimum, network, logs, images and model APIs",
        "storage_limit": "Snapshot request classes/locks and maximum retained size are collector approximations; no storage API audit log is available"}
    for name, value in (("summary", summary), ("native", native)):
        (output / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> None:
    """Run the local native pricing audit, preserving sealed evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", type=Path, nargs="+", default=DEFAULT_CLOUDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.cloud, args.output), indent=2))


if __name__ == "__main__":
    main()
