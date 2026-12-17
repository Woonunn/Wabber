"""Paired, selected-feedback counterfactuals for the three proposed exploration rules."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from atsuite.routing.exploration import model_revision
from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.exploration_rules import RuleExperiment, arrival_family
from experiments.e3.replay_routing import replay

STRATEGIES = {
    "current": (),
    "payback": ("payback",),
    "pending": ("pending",),
    "retry": ("retry",),
    "combined": ("payback", "pending", "retry"),
}
OUTPUT = v5.ROOT / "results/e3-three-exploration-rules-v5"


def run(name, data, folder, *, configure_retriever=None):
    plan, contexts, outcomes, pools, eligible, fallback, fx = data
    old_rows = {r["task"]: r for r in v5.table(v5.OUT / "requests.csv")}
    sources = {r["arrival_id"]: r["task"] for r in plan["requests"]}
    assert len(sources) == len(plan["requests"]) and set(sources.values()) == set(
        old_rows
    )
    original_order = list(sources) == list(old_rows) and list(sources.values()) == list(
        old_rows
    )
    router = v5.four.build_router(pools, contexts, v5.read_json(v5.RETRIEVAL), fx)
    # The archived "current" arm is the pre-payback control.
    router.exploration.config["first_probe_payback"] = name == "payback"
    rules = (
        RuleExperiment(router.exploration.config, STRATEGIES[name])
        if name in ("pending", "retry", "combined")
        else None
    )
    if rules:
        router.exploration = rules
    decide, complete, predict = router.decide, router.complete, router.provider.predict
    families = {k: arrival_family(d) for k, d in contexts.items()}
    snapshots = {}
    observe_revision = {}
    pool_keys = {id(pool): k for k, pool in router.pools.items()}
    excluded = {
        "pools": [
            {
                "decision_cost": None,
                "latency": {"mean": None},
                "confidence": {
                    "cost": {"reliable": False},
                    "latency": {"reliable": False},
                },
            }
        ]
    }
    admissible = set()
    if original_order:
        with (v5.OUT / "decisions.jsonl").open() as stream:
            archived = {
                d["request_id"]: (d["history_ids"], d["retrieval"])
                for line in stream
                if (d := json.loads(line))
            }
    active_request = None
    selected_pools = {}
    select = router.workload.retriever.select

    def select_history(query, history):
        # Reuse the exact native retrieval only on identical visible histories.
        # The same trace, provider, arrival and completion reconstruct the same
        # behavioral profile. A changed compatible history invokes live retrieval.
        previous, record = archived[active_request]
        if len(history) == record["compatible_count"] and all(
            selected_pools[p["request_id"]]
            == old_rows[p["request_id"]]["selected_pool"]
            and p["completed_ns"]
            == int(old_rows[p["request_id"]]["virtual_completion_ns"])
            and p["completed_ns"] < int(old_rows[active_request]["virtual_arrival_ns"])
            for p in history
        ):
            indexed = {p["request_id"]: p for p in history}
            return [indexed[k] for k in previous], dict(record)
        return select(query, history)

    if original_order:
        router.workload.retriever.select = select_history
    if configure_retriever:
        configure_retriever(router.workload.retriever)

    def eligible_prediction(workload, group, *args, **kwargs):
        # The router masks unavailable deployments before ranking. Keep their
        # evidence/occupancy counters; only skip their unused numeric forecast.
        if pool_keys[id(group[0])] not in admissible:
            return excluded
        return predict(workload, group, *args, **kwargs)

    def dispatch(rid, *args, **kwargs):
        nonlocal admissible, active_request
        active_request = rid
        admissible = kwargs["allowed_pools"]
        if rules:
            rules.arrive(
                kwargs["as_of_ns"],
                families[rid],
                fallback[rid],
                model_revision(router.provider, router.pools),
            )
        decision = decide(rid, *args, **kwargs)
        selected_pools[rid] = decision["selected"]
        if rules:
            observe_revision[rid] = rules.revision
        # Use identical, measured per-request routing delay for all arms. The
        # selected cloud execution time and learned history still vary by policy.
        decision["prediction_overhead"]["total_latency_s"] = float(
            old_rows[sources[rid]]["routing_latency_s"]
        )
        selected_evidence = next(
            c["evidence"]
            for c in decision["candidates"]
            if c["key"] == decision["selected"]
        )
        snapshots[rid] = {
            "family": families[rid],
            "previous_visits": rules.previous_visits
            if rules
            else selected_evidence.get("first_probe", {}).get("previous_visits"),
            "rule_actions": sorted(set(rules.actions))
            if rules
            else [
                ("payback", c["key"])
                for c in decision["candidates"]
                if c["evidence"].get("first_probe", {}).get("deferred")
            ],
            "pending_at_selected": selected_evidence["pending_feedback"],
        }
        return decision

    def feedback(rid, *args, **kwargs):
        observation = complete(rid, *args, **kwargs)
        # replay() publishes the selected arm's complete cost one nanosecond later.
        key = router.decisions[rid]["selected"]
        if rules:
            currency = pools[key]["billing"]["currency"]
            rules.observe(
                kwargs["available_ns"] + 1,
                families[rid],
                key,
                kwargs["actual_cost"] * fx["rates"][currency],
                observe_revision.pop(rid),
            )
        # This single-pass experiment never reuses an ID. The models retain
        # all their historical observations after the dispatch snapshot is freed.
        del router.decisions[rid]
        return observation

    router.decide, router.complete, router.provider.predict = (
        dispatch,
        feedback,
        eligible_prediction,
    )
    assert (
        not router.completed
        and not router.provider.samples
        and not router.workload.samples
    )
    rows = replay(
        plan,
        contexts,
        outcomes,
        router,
        v5.trace_feedback,
        folder,
        providers=tuple(pools),
        eligible_pools=eligible,
        fallback_pools=fallback,
    )
    assert len(rows) == len(router.completed) == len(sources) and not router.active
    v5.four.verify(rows, folder, eligible)
    for r in rows:
        rid = r["arrival_id"]
        assert r["routing_cost_complete"] and not r["retrieval_error"]
        if name in {"pending", "combined"} and r["explored"]:
            assert snapshots[rid]["pending_at_selected"] == 0
        r.update(
            snapshots[rid], selected_platform=pools[r["selected_provider"]]["provider"]
        )
        r["rule_actions"] = json.dumps(r["rule_actions"])
    v5.four.write_csv(folder / "requests.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=STRATEGIES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    load_dotenv(v5.ROOT / ".env")
    run(args.strategy, v5.inputs(), args.output / args.strategy)


if __name__ == "__main__":
    main()
