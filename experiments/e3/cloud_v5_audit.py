"""Seal the expansion-only cost table after all four native reports arrive."""

import csv
from collections import Counter
from decimal import Decimal
import math
from experiments.e3.cloud_v5 import OUT, PROVIDERS, read, write
from experiments.e3.manifest import digest


def audit():
    selected = read(OUT / "expansion-selection.json")
    tasks = {r["task"]: r for r in selected["rows"]}
    source = {(t, p) for t in tasks for p in PROVIDERS}
    with (OUT / "task-platform-costs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {(r["task"], r["provider"]) for r in rows} == source and len(rows) == 2156
    evidence = {}
    uids = set()
    totals = Counter()
    native_totals = Counter()
    for row in rows:
        assert row["status"] == "priced", (row["task"], row["provider"], row["status"])
        f = OUT / row["native_receipt"]
        c = OUT / row["cost_evidence"]
        rec = read(f)
        cost = read(c)
        assert row["cohort"] == "expanded" and rec["cohort"] == "expanded"
        assert rec["source_trace_sha256"] == tasks[row["task"]]["source_trace_sha256"]
        assert not rec["skip_waits"] and rec["model_calls"] == 0 and rec["success"]
        assert not cost["missing"] and cost["total_cny"] >= 0
        assert rec["uid"] and rec["uid"] not in uids
        uids.add(rec["uid"])
        assert math.isclose(rec["replay_wait_sum_s"], rec["D_llm_s"], abs_tol=1e-6)
        assert math.isclose(
            float(row["estimated_cny"]),
            sum(line["amount"] for line in cost["lines"]),
            abs_tol=1e-9,
        )
        assert (
            len(rec["tool_responses"]) + len(rec.get("client_rejections", []))
            == rec["tool_calls"]
        )
        if row["provider"] in ("aws_agentcore", "ali_agentrun"):
            assert any(
                r.get("provider_session_id") == row["session_id"]
                and r.get("http_status") in (200, 202, 204, 404)
                for r in rec["release_receipts"]
            )
        evidence[row["native_receipt"]] = digest(f)
        evidence[row["cost_evidence"]] = digest(c)
        totals[row["provider"]] += Decimal(row["estimated_cny"])
        native_totals[row["provider"]] += Decimal(row["native_amount"])
    history = list(csv.DictReader((OUT / "original-203-historical.csv").open()))
    assert len(history) == 812 and not {r["task"] for r in history} & tasks.keys()
    for path in [
        OUT / "expansion-selection.json",
        OUT / "task-platform-costs.csv",
        OUT / "task-cost-matrix.csv",
        OUT / "original-203-historical.csv",
        *(OUT / "native").glob("*.json"),
    ]:
        evidence[str(path.relative_to(OUT))] = digest(path)
    write(
        OUT / "audit.json",
        {
            "tasks": len(tasks),
            "fully_priced_four_platform_tasks": len(tasks),
            "executions": len(rows),
            "workloads": dict(Counter(t["workload"] for t in tasks.values())),
            "total_cny": {k: str(v) for k, v in totals.items()},
            "native_amounts": {k: str(v) for k, v in native_totals.items()},
            "model_calls": 0,
            "sha256": evidence,
        },
    )


if __name__ == "__main__":
    audit()
