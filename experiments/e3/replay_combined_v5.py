"""Cold-start Wabber on one shuffled pass over the sealed original and expansion cost tables."""

import argparse
import copy
import csv
import json
import math
import random
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from atsuite.workload.context import describe_request
from atsuite.workload.descriptor import fingerprint
from experiments.e3 import capture_expansion as capture
from experiments.e3 import compare_four_platforms as four
from experiments.e3 import replay_codex_routing as codex
from experiments.e3.expansion_replay import local_task
from experiments.e3.manifest import digest
from experiments.e3.replay_routing import ROOT, read_json, replay

V5 = ROOT / "traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v5"
CLOUD = ROOT / "results/e3-four-cloud-v5"
ORIGINAL = ROOT / "results/e3-mixed-harness-wabber-406-20261111"
OLD_BANK = (
    ROOT
    / "results/e3-deepseek-four-platform-matched406-20261111/priced-four-platform.json"
)
OUT = ROOT / "results/e3-combined-742-cold-start-v5"
RETRIEVAL = ROOT / "experiments/exp1/configs/retrieval-siliconflow.json"
TARIFFS = ROOT / "experiments/exp1/configs/stage6-tariffs.json"
SEED = 9


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save_matrix(folder):
    """Keep task/trace identities and unrounded decimal strings from both source tables."""
    sources = [CLOUD / "original-203-historical.csv", CLOUD / "task-platform-costs.csv"]
    records = {}
    for cohort, path in zip(("original", "expansion"), sources):
        for r in table(path):
            task, provider = r["task"], r["provider"]
            row = records.setdefault(
                task,
                {
                    "task": task,
                    "cohort": cohort,
                    "workload": r["workload"],
                    "trace_sha256": r["source_trace_sha256"],
                },
            )
            assert (row["cohort"], row["workload"], row["trace_sha256"]) == (
                cohort,
                r["workload"],
                r["source_trace_sha256"],
            )
            assert provider in four.PROVIDERS and provider + "_cny" not in row
            row[provider + "_cny"] = r["estimated_cny"]
            row[provider + "_latency_s"] = r["latency_s"]
    assert len(records) == 742 and all(len(row) == 12 for row in records.values())
    name = folder / "merged-measurements.csv"
    fields = ["task", "cohort", "workload", "trace_sha256"] + [
        p + suffix for p in four.PROVIDERS for suffix in ("_cny", "_latency_s")
    ]
    four.write_csv(name, [{k: records[t][k] for k in fields} for t in sorted(records)])
    files = sources + [
        CLOUD / "audit.json",
        CLOUD / "cost-summary.json",
        CLOUD / "expanded-deployments.json",
        OLD_BANK,
        ROOT / "traces/datasets/workload-expansion-v5/plan.json",
        V5 / "replay-selection.json",
        RETRIEVAL,
        TARIFFS,
        ROOT / "results/e3-two-arm/initial-final/config.json",
        name,
    ]
    files.extend(
        ORIGINAL / s
        for s in ("plan.json", "contexts.json", "eligible-pools.json", "pools.json")
    )
    hashes = {
        str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): digest(p)
        for p in files
    }
    (folder / "input-seal.json").write_text(json.dumps(hashes, indent=2) + "\n")


def original_costs():
    """Read native currency line items for the 203 Codex tasks in the historical CSV."""
    try:
        import ijson
    except ImportError:
        records = (r for r in read_json(OLD_BANK)["records"] if r["harness"] == "codex")
        return {(r["task"], r["provider"]): r["cost"] for r in records}
    with OLD_BANK.open("rb") as stream:
        return {
            (r["task"], r["provider"]): r["cost"]
            for r in ijson.items(stream, "records.item", use_float=True)
            if r["harness"] == "codex"
        }


def direct_descriptor(task, directory, spec, request, template, implementation):
    w = task["workload"]
    public_files = []
    if w == "Filesystem":
        prompt = (
            task["prompt"]
            + "\nWorkspace: ${WORKSPACE}. Use only text/filesystem tools."
        )
        base = directory / "inputs"
        public_files = [
            {"name": p.relative_to(base).as_posix(), "bytes": p.stat().st_size}
            for p in sorted(base.rglob("*"))
            if p.is_file()
        ]
    elif w == "ScientificComputation":
        prompt = task["prompt"] + ' Return JSON {"solution_tensor":"name"}.'
        d = task["definition"]
        src = Path(d["verification"]["input_npz"])
        prob = d["problem"]
        public_files = [
            {
                "name": src.name,
                "bytes": src.stat().st_size,
                "rows": prob["size"],
                "columns": prob["size"],
                "features": prob["responses"],
            }
        ]
    else:
        if request:
            prompt = request["messages"][1]["content"]
        else:
            with tempfile.TemporaryDirectory() as tmp:
                _, prompt, _ = capture.register_extra(
                    local_task(spec, directory), Path(tmp)
                )
        if w == "AgentBenchDB":
            public_files = [
                {
                    "name": "task.sqlite",
                    "bytes": (directory / "task.sqlite").stat().st_size,
                }
            ]
    raw = request or template
    definitions = [f["function"] for f in raw["tools"]]
    tools = [
        {
            "name": d["name"],
            "definition": d,
            "implementation": {"id": w, "revision": implementation},
        }
        for d in definitions
    ]
    public = {
        "prompt": prompt,
        "tool_definitions": definitions,
        "readiness": {"inputs": {"files": public_files}},
    }
    model = {k: v for k, v in raw.items() if k not in ("messages", "tools", "model")}
    agent = {
        "model": {"name": raw["model"], **model},
        "max_iterations": capture.MAX_TURNS,
        "prediction_identity": {
            "tools": tools,
            "harness": {
                "id": "direct-chat-tools-v1",
                "revision": digest(Path(capture.__file__)),
            },
        },
    }
    return describe_request(public, agent, w, planning_mode="replay")


def trace_feedback(outcome):
    """Construct feedback only after selection, using that arm's measured tool spans for direct-chat."""
    directory = Path(outcome["directory"])
    graph = read_json(directory / "trace.atg.json")
    if outcome["cohort"] == "original":
        totals = Counter()
        for n in graph["nodes"]:
            for a in n.get("metadata", {}).get("logical_state", {}).get("accesses", []):
                totals[a["operation"]] += a["bytes"]
        return codex.canonical_trace(
            {
                **outcome,
                "S_read_bytes": totals["read"],
                "S_write_bytes": totals["write"],
            }
        )
    receipt = read_json(Path(outcome["receipt"]))
    tools = [
        s for s in receipt["invocation_spans"] if not s["metadata"].get("lifecycle")
    ]
    responses = receipt["tool_responses"]
    assert len(tools) == len(responses) and receipt["uid"] == outcome["uid"]
    by_node = {r["node_id"]: s for r, s in zip(responses, tools)}
    waits = iter(s for s in receipt["wait_spans"] if s["metadata"]["requested_ms"] > 0)
    spans = []
    for n in graph["nodes"]:
        if n["type"] not in ("llm", "tool_use"):
            continue
        metadata = {}
        if n["type"] == "llm":
            observed = next(waits)
            assert math.isclose(
                observed["metadata"]["requested_ms"], n["time"], abs_tol=1e-7
            )
            start = observed["start_ns"]
            end = observed["end_ns"]
            duration = n["time"] / 1000
            kind = "llm"
            status = "ok"
        else:
            kind = "tool"
            obs = by_node.get(n["id"])
            if obs is None:
                assert n.get("metadata", {}).get("rejected_json_args")
                start = end = spans[-1]["end_ns"]
                duration = 0
            else:
                assert obs["name"] == n["name"]
                start = obs["start_ns"]
                end = obs["end_ns"]
                duration = obs["duration_s"]
            logical = n["metadata"]["logical_state"]
            assert logical["complete"]
            metadata = {"logical_state": logical, "state_accesses": logical["accesses"]}
            status = (
                "error"
                if isinstance(n["output"], dict) and "tool_error" in n["output"]
                else "ok"
            )
        spans.append(
            {
                "id": str(n["id"]),
                "kind": kind,
                "name": n["name"],
                "duration_s": duration,
                "start_ns": start,
                "end_ns": end,
                "status": status,
                "metadata": metadata,
                "dependencies": [spans[-1]["id"]] if spans else [],
            }
        )
    assert next(waits, None) is None
    spans.append(
        {
            "id": "session",
            "kind": "session",
            "name": "direct-chat-tools-v1",
            "duration_s": receipt["latency_s"],
            "start_ns": round(receipt["started_epoch_s"] * 1e9),
            "end_ns": round(receipt["completed_epoch_s"] * 1e9),
            "status": "ok",
            "metadata": {},
        }
    )
    return {
        "schema_version": 1,
        "request_id": outcome["task"],
        "session_id": outcome["task"],
        "spans": spans,
        "source": "selected_arm_replay_feedback",
    }


def inputs():
    selection = read_json(V5 / "replay-selection.json")
    planpath = ROOT / "traces/datasets/workload-expansion-v5/plan.json"
    assert selection["plan_sha256"] == digest(planpath)
    definitions = {t["id"]: t for t in read_json(planpath)["tasks"]}
    refs = {r["id"]: r for r in selection["cases"]}
    assert definitions.keys() == refs.keys() and len(refs) == 742
    audit = read_json(CLOUD / "audit.json")
    paths = [CLOUD / "original-203-historical.csv", CLOUD / "task-platform-costs.csv"]
    assert all(digest(p) == audit["sha256"][p.name] for p in paths)
    pools = read_json(ORIGINAL / "pools.json")
    eligible = {}
    outcomes = {}
    contexts = {}
    fallback = {}
    templates = {}
    old_context = read_json(ORIGINAL / "contexts.json")
    old_eligible = read_json(ORIGINAL / "eligible-pools.json")
    costs = original_costs()
    deploy = read_json(CLOUD / "expanded-deployments.json")
    tariffs = read_json(TARIFFS)
    fx = read_json(CLOUD / "cost-summary.json")["fx"]
    rawdirs = [V5 / "recordings", V5.with_name("workload-expansion-v3") / "recordings"]
    for task, ref in refs.items():
        if ref["source"] == "archived":
            continue
        w = ref["workload"]
        if w not in templates:
            file = next(
                (
                    root / task / "api-00.json"
                    for root in rawdirs
                    if (root / task / "api-00.json").exists()
                ),
                None,
            )
            if file:
                templates[w] = read_json(file)["request"]
    assert len(templates) == 4
    for is_old, path in zip([True, False], paths):
        for row in table(path):
            task = row["task"]
            w = row["workload"]
            p = row["provider"]
            ref = refs[task]
            assert (ref["source"] == "archived") == is_old and ref[
                "trace_sha256"
            ] == row["source_trace_sha256"]
            folder = (V5 / ref["directory"]).resolve()
            if task not in contexts:
                assert digest(folder / "trace.atg.json") == ref["trace_sha256"]
                if is_old:
                    contexts[task] = old_context["codex--" + task]
                else:
                    req = next(
                        (
                            read_json(d / task / "api-00.json")["request"]
                            for d in rawdirs
                            if (d / task / "api-00.json").exists()
                        ),
                        None,
                    )
                    revision = fingerprint(
                        {
                            k: v["image"]
                            for k, v in deploy.items()
                            if k.startswith(w + ":")
                        }
                    )
                    contexts[task] = direct_descriptor(
                        definitions[task],
                        folder,
                        read_json(folder / "replay.json"),
                        req,
                        templates[w],
                        revision,
                    )
            if is_old:
                cost = costs[task, p]
                pool = next(
                    k
                    for k in old_eligible["codex--" + task]
                    if pools[k]["provider"] == p
                )
                evidence = str(OLD_BANK)
                receipt = None
            else:
                assert row["status"] == "priced" and row["success"] == "True"
                file = CLOUD / row["cost_evidence"]
                assert digest(file) == audit["sha256"][row["cost_evidence"]]
                cost = read_json(file)
                dep = deploy[w + ":" + p]
                env = fingerprint(dep)
                pool = p + "__" + w.lower() + "__" + env[:12]
                if pool not in pools:
                    card = copy.deepcopy(tariffs[p])
                    card["session_tail_s"] = 0
                    if p.startswith("ali_"):
                        card["free_disk_gb"] = 10
                    pools[pool] = {
                        "provider": p,
                        "environment": env,
                        "resources": {
                            k: dep.get(k) for k in ("cpu", "memory_mb", "disk_mb")
                        },
                        "instances": None,
                        "sessions_per_instance": 1
                        if p in ("ali_agentrun", "aws_agentcore")
                        else None,
                        "invocations_per_instance": 1
                        if p in ("ali_fc", "aws_lambda")
                        else None,
                        "billing": card,
                    }
                evidence = str(file)
                receipt = str(CLOUD / row["native_receipt"])
                assert digest(Path(receipt)) == audit["sha256"][row["native_receipt"]]
            amount = Decimal(row["estimated_cny"])
            assert not cost["missing"] and amount == Decimal(str(cost["total_cny"]))
            native = Decimal(str(cost.get("total_usd", amount)))
            currency = "USD" if p.startswith("aws_") else "CNY"
            lines = cost.get("native_lines", cost["lines"])
            assert all(l["currency"] == currency for l in lines) and math.isclose(
                float(native), sum(l["amount"] for l in lines), abs_tol=1e-10
            )
            if currency == "USD":
                assert cost["fx"] == fx
            if (task, p) in outcomes:
                raise ValueError("Duplicate outcome")
            if is_old:
                if task not in eligible:
                    g = read_json(folder / "trace.atg.json")["measurement"]
                    demand = (g["candidate_D_s"], g["tool_calls"])
                else:
                    sample = outcomes[task, eligible[task][0]]
                    demand = sample["D_llm_s"], sample["tool_calls"]
            else:
                demand = float(row["llm_wait_s"]), int(row["executed_tool_calls"])
            outcome = {
                "task": task,
                "workload": w,
                "cohort": "original" if is_old else "expansion",
                "success": True,
                "D_llm_s": demand[0],
                "tool_calls": demand[1],
                "uid": row["uid"],
                "latency_s": float(row["latency_s"]),
                "directory": str(folder),
                "receipt": receipt,
                "cost": amount,
                "cost_evidence": evidence,
                "native_cost": native,
                "native_currency": currency,
                "native_cost_components": lines,
            }
            eligible.setdefault(task, []).append(pool)
            outcomes[task, p] = outcomes[task, pool] = outcome
            if p == "ali_fc":
                fallback[task] = pool
    assert all(
        {pools[k]["provider"] for k in ks} == set(four.PROVIDERS) and len(ks) == 4
        for ks in eligible.values()
    )
    pools = {k: pools[k] for ks in eligible.values() for k in ks}
    slots = read_json(ORIGINAL / "plan.json")
    cycle = Decimal(str(slots["duration_ms"]))
    base = slots["requests"]
    ids = sorted(refs)
    random.Random(SEED).shuffle(ids)
    requests = []
    for i, t in enumerate(ids):
        s = base[i % len(base)]
        ms = cycle * (i // len(base)) + Decimal(str(s["relative_arrival_ms"]))
        requests.append(
            {
                "arrival_id": t,
                "task": t,
                "workload": refs[t]["workload"],
                "relative_arrival_ms": str(ms),
            }
        )
    duration = max(
        Decimal(requests[-1]["relative_arrival_ms"]), cycle * len(ids) / len(base)
    )
    return (
        {"requests": requests, "duration_ms": float(duration)},
        contexts,
        outcomes,
        pools,
        eligible,
        fallback,
        fx,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    plan, ctx, out, pools, eligible, fallback, fx = inputs()
    router = four.build_router(pools, ctx, read_json(RETRIEVAL), fx)
    assert (
        not router.workload.samples
        and not router.workload.initial_profiles
        and not router.provider.samples
        and not router.completed
    )
    print("Validated 742 costs x 4, zero prior observations", flush=True)
    rows = replay(
        plan,
        ctx,
        out,
        router,
        trace_feedback,
        args.output,
        providers=tuple(pools),
        eligible_pools=eligible,
        fallback_pools=fallback,
    )
    assert len(rows) == len(router.completed) == 742 and not router.active
    four.verify(rows, args.output, eligible)
    save_matrix(args.output)
    series, _, detail = four.compare(rows, out, pools, SEED)
    oracle = Decimal(0)
    for row, pt in zip(detail, series):
        t = row["task"]
        best = min(four.PROVIDERS, key=lambda p: out[t, p]["cost"])
        row.update(
            cohort=out[t, best]["cohort"],
            oracle_provider=best,
            oracle_cost_cny=str(out[t, best]["cost"]),
        )
        oracle += out[t, best]["cost"]
        pt["oracle_cny"] = str(oracle)
    four.write_csv(args.output / "requests.csv", detail)
    four.write_csv(args.output / "cumulative_cost.csv", series)
    (args.output / "arrival-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    finish(args.output, detail, series, router.exploration.config, plan)


def finish(folder, detail, series, policy, plan):
    from experiments.e3.combined_v5_report import report

    report(folder, detail, series, policy, plan)


if __name__ == "__main__":
    main()
