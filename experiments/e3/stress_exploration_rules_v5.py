"""High-volume isolated selector test with held-out task IDs and delayed measured charges."""

import argparse
import bisect
import heapq
import random
from collections import Counter, defaultdict
from decimal import Decimal
from statistics import median

from atsuite.routing.exploration import Exploration
from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.exploration_rules import RuleExperiment, arrival_family
from experiments.e3.report_exploration_rules_v5 import recovery
from experiments.e3.test_exploration_rules_v5 import OUTPUT, STRATEGIES


def simulate(name, family, tasks, seed, config, contexts, eligibility, costs):
    extra = STRATEGIES[name]
    policy = RuleExperiment(config, extra) if extra else Exploration(config)
    prices = defaultdict(list)
    pending = Counter()
    events = []
    selections = []
    for i, task in enumerate(tasks):
        now = (i + 1) * 10**9
        while events and events[0][0] < now:
            stamp, _, key, price = heapq.heappop(events)
            pending[key] -= 1
            bisect.insort(prices[key], float(price))
            if extra:
                policy.observe(stamp, family, key, float(price), "fixed")
        opts = []
        for key in eligibility[task]:
            n = len(prices[key])
            opts.append(
                {
                    "key": key,
                    "objective_cost": median(prices[key]) if n else None,
                    "objective_latency": None,
                    "cost": {"basis": "predicted"} if n else {},
                    "currency": "CNY",
                    "flags": [],  # Elastic capacity in this selector-only stress test.
                    "reserved_cost": 0,
                    "execution_bounds": {"timeout_s": 900},
                    "evidence": {
                        "attempts": n,
                        "successes": n,
                        "pending_feedback": pending[key],
                    },
                }
            )
        ranked = [c for c in opts if c["objective_cost"] is not None]
        default = next(c for c in opts if c["key"].startswith("ali_fc__"))
        incumbent = (
            min(ranked, key=lambda c: (c["objective_cost"], c["key"]))
            if ranked
            else None
        )
        if extra:
            policy.arrive(now, family, default["key"], "fixed")
        if incumbent is None and not policy.opportunities(
            opts, None, cost_weight=1, latency_weight=0
        ):
            incumbent = default
        uid = f"{seed}-{family}-{i}"
        chosen, draw = policy.choose(
            uid, contexts[task], opts, incumbent, None, cost_weight=1, latency_weight=0
        )
        key = chosen["key"]
        if "pending" in extra and draw["explored"]:
            assert pending[key] == 0
        p = key.split("__")[0]
        row = costs[task]
        charge = Decimal(row[p + "_cny"])
        end = (
            now
            + 1
            + round(
                1e9 * (float(row[p + "_latency_s"]) + float(row["routing_delay_s"]))
            )
        )
        pending[key] += 1
        heapq.heappush(events, (end, i, key, charge))
        selections.append(charge)
    return selections


def main(seed):
    _, contexts, _, pools, eligibility, _, _ = v5.inputs()
    costs = {r["task"]: r for r in v5.table(v5.OUT / "merged-measurements.csv")}
    for r in v5.table(v5.OUT / "requests.csv"):
        costs[r["task"]]["routing_delay_s"] = r["routing_latency_s"]
    groups = defaultdict(list)
    for t in sorted(contexts):
        groups[arrival_family(contexts[t])].append(t)
    config = v5.read_json(v5.OUT / "summary.json")["policy"]
    output = []
    split_rows = []
    for family, members in sorted(groups.items()):
        if len(members) < 20:
            continue
        rng = random.Random(f"{seed}-{family}")
        shuffled = members.copy()
        rng.shuffle(shuffled)
        split = 2 * len(members) // 3
        learn, held = shuffled[:split], shuffled[split:]
        assert len(held) >= 7 and not set(learn) & set(held)
        split_rows.extend(
            {"family": family, "source": source, "task": t}
            for source, sample in (("first_1200", learn), ("last_1000", held))
            for t in sample
        )
        tasks = rng.choices(learn, k=1200) + rng.choices(held, k=1000)
        # Keep the real router's pool iteration order for the seeded draw.
        eligible = {t: [k for k in pools if k in eligibility[t]] for t in members}
        executions = {
            s: simulate(s, family, tasks, seed, config, contexts, eligible, costs)
            for s in STRATEGIES
        }
        executions["fc"] = [Decimal(costs[t]["ali_fc_cny"]) for t in tasks]
        for s in STRATEGIES:
            seq = executions[s]
            for target in ("current", "fc"):
                reference = executions[target]
                gains = [r - v for r, v in zip(reference, seq, strict=True)]
                output.append(
                    {
                        "family": family,
                        "workload": costs[members[0]]["workload"],
                        "train_ids": len(learn),
                        "heldout_ids": len(held),
                        "strategy": s,
                        "against": target,
                        "first_1200_cny": sum(seq[:1200]),
                        "last_1000_cny": sum(seq[1200:]),
                        "heldout_1000_saved_cny": sum(gains[1200:]),
                        "first_1200_saved_cny": sum(gains[:1200]),
                        **recovery(gains),
                    }
                )
        print(len(output) // 10, family, flush=True)
    suffix = "" if seed == 9 else f"-seed{seed}"
    v5.four.write_csv(OUTPUT / f"stress-splits{suffix}.csv", split_rows)
    v5.four.write_csv(OUTPUT / f"stress-payback{suffix}.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=9)
    main(parser.parse_args().seed)
