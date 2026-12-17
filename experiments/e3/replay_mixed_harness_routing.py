"""Replay a globally shuffled stream of 203 Codex and 203 DeepSeek Harness traces."""

import argparse
import copy
import json
import math
import random
import shutil
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from atsuite.workload.context import describe_request
from atsuite.workload.descriptor import compatibility_key, fingerprint
from experiments.e3 import compare_four_platforms as four
from experiments.e3 import replay_codex_routing as codex
from experiments.e3.cloud_replay_harness import HARNESS, MODEL, OUTPUT as HARNESS_CLOUD
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows, local_path
from experiments.e3.replay_routing import ROOT, read_json, replay

BANK = ROOT / 'results/e3-deepseek-four-platform-matched406-20261111'


def measurement_outcomes(rows: list[dict], measured: dict, fx: dict, tariffs: dict) -> tuple:
    """Admit only the frozen measured deployment and native currency per arm."""
    outcomes, pools, eligible, fallback = {}, {}, {}, {}
    for row in rows:
        task_id, workload = row['task'], row['workload']
        eligible[task_id] = []
        for provider in four.PROVIDERS:
            record = measured[row['harness'], task_id, provider]
            assert record['harness'] == row['harness'] and record['business_passed'] == row['business_passed']
            cost = codex.validate_measurement(row, record)
            deployment = record['deployment']
            assert deployment['provider'] == provider and deployment['workload'] == workload
            if provider.startswith('aws_') and record['cost']['fx'] != fx:
                raise ValueError('Measurement bank uses inconsistent FX')
            pool_key = provider + '__' + workload.lower() + '__' + fingerprint(deployment)[:12]
            card = copy.deepcopy(tariffs[provider])
            card['session_tail_s'] = 0
            if provider.startswith('ali_'):
                card['free_disk_gb'] = 10
            pools[pool_key] = {'provider': provider, 'environment': fingerprint(deployment),
                'resources': {k: deployment[k] for k in ('cpu', 'memory_mb', 'disk_mb')}, 'instances': None,
                'sessions_per_instance': 1 if provider in {'ali_agentrun', 'aws_agentcore'} else None,
                'invocations_per_instance': 1 if provider in {'ali_fc', 'aws_lambda'} else None, 'billing': card}
            native_lines = record['cost'].get('native_lines', record['cost']['lines'])
            native_cost = Decimal(str(record['cost'].get('total_usd', cost)))
            currency = 'USD' if provider.startswith('aws_') else 'CNY'
            assert native_cost.is_finite() and native_cost >= 0
            assert all(l['currency'] == currency for l in native_lines)
            assert math.isclose(float(native_cost), sum(l['amount'] for l in native_lines), abs_tol=1e-12)
            outcome = {**record, 'cost': cost, 'cost_components': record['cost']['lines'],
                'native_cost': native_cost, 'native_currency': currency, 'native_cost_components': native_lines,
                'cost_evidence': str(BANK / 'priced-four-platform.json')}
            outcomes[task_id, provider] = outcomes[task_id, pool_key] = outcome
            eligible[task_id].append(pool_key)
            if provider == 'ali_fc':
                fallback[task_id] = pool_key
    return outcomes, pools, eligible, fallback


def select_harness_rows(rows: list[dict], required: set[str]) -> tuple[list, list]:
    """Require the same task IDs as Codex; never substitute easy Retail samples."""
    available = {r["task"] for r in rows}
    missing = required - available
    if missing:
        raise ValueError(f"Harness lacks {len(missing)} matching Codex tasks; first: {sorted(missing)[0]}")
    return [r for r in rows if r["task"] in required], [r for r in rows if r["task"] not in required]


def harness_inputs(args: argparse.Namespace, fx: dict, required: set[str], measured: dict) -> tuple:
    """Describe real Harness inputs and join their own four-platform measurements."""
    rows, excluded, evidence = load_rows(args.catalog, HARNESS, MODEL, include_business_failures=True)
    assert not excluded
    rows, omitted = select_harness_rows(rows, required)
    paths = [HARNESS_CLOUD / "deployments.json", ROOT / "experiments/exp1/configs/stage6-tariffs.json"]
    evidence.update({str(p): digest(p) for p in paths})
    missing = {(HARNESS, r["task"], p) for r in rows for p in four.PROVIDERS} - measured.keys()
    if missing:
        raise ValueError(f"Harness lacks {len(missing)} matched cloud outcomes; first: {sorted(missing)[0]}")
    ali, tariffs = [read_json(p) for p in paths]
    manifest_cache, plans = {}, {}
    descriptors, traces = {}, {}
    outcomes, pools, eligible, fallback = measurement_outcomes(rows, measured, fx, tariffs)
    for row in rows:
        task_id, workload = row["task"], row["workload"]
        collection = local_path(args.catalog.parent, row["run"]).parent
        if collection not in manifest_cache:
            manifest_cache[collection] = read_json(collection / "manifest.json")
        manifest = manifest_cache[collection]
        replacement = manifest.get("selected_replacements", {}).get(task_id)
        plan_path = local_path(collection, replacement["replacement_plan"]) if replacement else collection / "raw/plan.json"
        if plan_path not in plans:
            plan = read_json(plan_path)
            plans[plan_path] = plan, {t["id"]: t for t in plan["tasks"]}
            evidence[str(plan_path)] = digest(plan_path)
        source_plan, tasks = plans[plan_path]
        public_path = plan_path.parent / "formal" / task_id / "public-task.json"
        public = read_json(public_path)["tasks"][0]
        evidence[str(public_path)] = digest(public_path)
        task = tasks[task_id]
        identity = {p: ali[workload + ":" + p]["image_id"] for p in ("ali_fc", "ali_agentrun")}
        tools = [{"name": d["name"], "definition": d,
            "implementation": {"id": workload, "revision": fingerprint(identity)}} for d in public["tool_definitions"]]
        harness_files = {k: v for k, v in source_plan["files"].items()
            if Path(k).name in {"capture_deepseek_harness.py", "capture_deepseek_retail61.py", "deepseek_harness_timing.py"}
            or "/@deepseek-ai/dsh/" in k or k.endswith("deepseek-harness/package-lock.json")}
        assert harness_files and source_plan["harness"] == HARNESS
        files = []
        if workload == "Filesystem":
            folder = Path(row["directory"]) / "inputs"
            files = [{"name": str(p.relative_to(folder)), "bytes": p.stat().st_size}
                     for p in sorted(folder.rglob("*")) if p.is_file()]
        elif workload == "ScientificComputation":
            files = task["definition"]["readiness"]["inputs"]["files"]
        public = {**public, "prompt": task.get("prompt", public["prompt"]), "readiness": {"inputs": {"files": files}}}
        agent = {"model": {"name": source_plan["model"], **source_plan["model_settings"]},
            "prediction_identity": {"tools": tools, "harness": {"id": HARNESS,
                "revision": fingerprint({"version": source_plan["harness_version"], "files": harness_files})}}}
        descriptors[task_id] = describe_request(public, agent, workload, planning_mode="replay")
        assert compatibility_key(descriptors[task_id]) is not None
        traces[task_id] = codex.canonical_trace(outcomes[task_id, "ali_fc"])
    requests = [{"arrival_id": r["task"], "task": r["task"], "workload": r["workload"]} for r in rows]
    return {"requests": requests}, outcomes, {"descriptors": descriptors, "traces": traces,
        "source_sha256": evidence, "omitted_retail_tasks": [r["task"] for r in omitted]}, pools, eligible, fallback


def combine(parts: list[tuple], slots: dict, seed: int) -> tuple:
    """Namespace overlapping task IDs and shuffle both Harnesses as one stream."""
    requests, outcomes, pools, eligible, fallback = [], {}, {}, {}, {}
    context = {"descriptors": {}, "traces": {}, "source_sha256": {}}
    for harness, plan, source_outcomes, source_context, source_pools, source_eligible, source_fallback in parts:
        for request in plan["requests"]:
            old = request["arrival_id"]
            rid = harness + "--" + old
            if rid in context["descriptors"]:
                raise ValueError("Duplicate namespaced arrival: " + rid)
            requests.append({**request, "arrival_id": rid, "harness": harness})
            context["descriptors"][rid] = source_context["descriptors"][old]
            context["traces"][rid] = source_context["traces"][request["task"]]
            eligible[rid], fallback[rid] = source_eligible[old], source_fallback[old]
            for provider in (*four.PROVIDERS, *source_eligible[old]):
                outcomes[rid, provider] = {**source_outcomes[old, provider], "arrival_id": rid, "harness": harness}
        for key, pool in source_pools.items():
            assert key not in pools or pools[key] == pool
            pools[key] = pool
        for path, checksum in source_context["source_sha256"].items():
            assert path not in context["source_sha256"] or context["source_sha256"][path] == checksum
            context["source_sha256"][path] = checksum
    if len(slots["requests"]) < len(requests):
        raise ValueError("Not enough arrival slots for the combined stream")
    requests.sort(key=lambda r: r["arrival_id"])
    random.Random(seed).shuffle(requests)
    requests = [{**r, "relative_arrival_ms": s["relative_arrival_ms"], "source_arrival_id": s["arrival_id"]}
                for r, s in zip(requests, slots["requests"])]
    return {"requests": requests, "duration_ms": slots["duration_ms"], "shuffle_seed": seed,
        "global_shuffle": True, "feedback_reset_between_harnesses": False}, outcomes, context, pools, eligible, fallback


def main() -> None:
    """Execute the existing router without cloud tools or task-model calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / ("e3-mixed-harness-routing-406-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")))
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--random-seed", type=int, default=9)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    load_dotenv(ROOT / ".env")
    base = codex.parse_args(["--model", MODEL, "--seed", str(args.seed), "--output", str(args.output)])
    args.catalog = base.catalog
    for name, checksum in read_json(BANK / 'collection-seal.json')['files'].items():
        assert digest(BANK / name) == checksum, name
    records = read_json(BANK / 'priced-four-platform.json')['records']
    measured = {(r['harness'], r['task'], r['provider']): r for r in records}
    assert len(measured) == len(records) == 1624
    fx = next(r['cost']['fx'] for r in records if r['provider'].startswith('aws_'))
    cp, _, source_outcomes, cc = codex.load_inputs(base)
    tariffs_path = ROOT / 'experiments/exp1/configs/stage6-tariffs.json'
    tariffs = read_json(tariffs_path)
    co, cpool, ce, cf = measurement_outcomes([source_outcomes[r['task'], 'ali_fc'] for r in cp['requests']], measured, fx, tariffs)
    hp, ho, hc, hpool, he, hf = harness_inputs(args, fx, {r["task"] for r in cp["requests"]}, measured)
    slots_path = ROOT / "results/e3-four-platform-routing-406-20261110/plan.json"
    plan, outcomes, context, pools, eligible, fallback = combine([
        ("codex", cp, co, cc, cpool, ce, cf), (HARNESS, hp, ho, hc, hpool, he, hf)], read_json(slots_path), args.seed)
    assert len(plan["requests"]) == 406 and Counter(r["harness"] for r in plan["requests"]) == {"codex": 203, HARNESS: 203}
    saved = read_json(BANK / 'requests406.json')
    if args.seed == saved['arrival_seed']:
        assert [(r['arrival_id'], str(r['relative_arrival_ms'])) for r in plan['requests']] == [(r['arrival_id'], str(r['relative_arrival_ms'])) for r in saved['requests']]
    retrieval = read_json(base.retrieval)
    assert retrieval["currency"] == "CNY"
    sources = [Path(__file__), Path(four.__file__), Path(codex.__file__), ROOT / "experiments/e3/replay_routing.py",
        base.retrieval, slots_path, BANK / 'priced-four-platform.json', BANK / 'requests406.json', tariffs_path,
        ROOT / "results/e3-two-arm/initial-final/config.json"]
    for folder in ("routing", "workload", "provider_model"):
        sources.extend((ROOT / "atsuite" / folder).glob("*.py"))
    seal = {**context["source_sha256"], **{str(p): digest(p) for p in sources}}
    inputs = args.output.with_name(args.output.name + "-inputs")
    inputs.mkdir(parents=True, exist_ok=False)
    input_summary = {"model": MODEL, "requests": 406, "harnesses": {"codex": 203, HARNESS: 203},
        "arrival_seed": args.seed, "random_seed": args.random_seed,
        "harness_selection": "Exactly the same 203 task IDs as the current Codex dataset",
        "original_business_failures": [r['arrival_id'] for r in saved['requests'] if not r['business_passed']],
        "measurement_bank": str(BANK),
        "omitted_harness_retail_tasks": hc["omitted_retail_tasks"],
        "limits": ["Both Harnesses must use the same 71 Filesystem, 61 official Retail and 71 ScientificComputation tasks.",
            "One globally shuffled stream; current compatibility gates retain real Harness and tool identities.",
            "Local measured-delay replay; only selected, completed outcomes become training feedback.",
            "No cloud tools or task-model APIs; context retrieval uses the configured embedding/rerank service.",
            "Uses archived native usage tariff estimates and FX, not invoice costs; original exclusions apply."]}
    for name, value in [("plan.json", plan), ("contexts.json", context["descriptors"]), ("pools.json", pools),
        ("eligible-pools.json", eligible), ("source-seal.json", seal), ("input-summary.json", input_summary)]:
        (inputs / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    for name in sources:
        target = inputs / 'executed-source' / name.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)
    print(json.dumps({"inputs": str(inputs), **input_summary}), flush=True)
    if args.validate_only:
        return
    router = four.build_router(pools, context["descriptors"], retrieval, fx)
    assert not router.workload.samples and not router.provider.samples
    started = time.perf_counter()
    rows = replay(plan, context["descriptors"], outcomes, router, lambda r: context["traces"][r["arrival_id"]],
        args.output, providers=tuple(pools), eligible_pools=eligible, fallback_pools=fallback)
    assert len(rows) == len(router.completed) == 406 and not router.active
    four.verify(rows, args.output, eligible)
    for row in rows:
        row["harness"] = outcomes[row["arrival_id"], "ali_fc"]["harness"]
        row['business_passed'] = outcomes[row['arrival_id'], 'ali_fc']['business_passed']
    series, comparison, per_request = four.compare(rows, outcomes, pools, args.random_seed)
    summary = {**comparison, **input_summary, "initial_history": 0, "feedback_mode": "measured",
        "retrieval_cost_complete": all(r["routing_cost_complete"] for r in rows),
        "retrieval_errors": dict(Counter(r["retrieval_error"] for r in rows if r["retrieval_error"])),
        "elapsed_local_s": time.perf_counter() - started, "cloud_tool_invocations": 0, "task_model_calls": 0,
        "policy": {"cost_weight": router.cost_weight, "latency_weight": router.latency_weight, "exploration": router.exploration.config},
        "harness_summaries": {h: {"requests": len(group := [r for r in per_request if r["harness"] == h]),
            "costs_cny": {s: str(sum((Decimal(r[s + "_cost_cny"]) for r in group), Decimal(0))) for s in four.LABELS},
            "selected_platforms": dict(Counter(r["selected_platform"] for r in group))} for h in ("codex", HARNESS)}}
    four.write_csv(args.output / "requests.csv", per_request)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    four.report(args.output, series, summary, draw_table=False)
    for p in inputs.iterdir():
        if p.is_dir():
            shutil.copytree(p, args.output / p.name)
        else:
            shutil.copy2(p, args.output / p.name)
    for name, checksum in seal.items():
        assert digest(Path(name)) == checksum, name
    print(json.dumps({"output": str(args.output), "requests": 406, "complete": True}), flush=True)


if __name__ == "__main__":
    main()
