"""Globally shuffle two copies of each sealed v5 trace and run a cold Wabber."""

import argparse
import json
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.test_exploration_rules_v5 import STRATEGIES, run

OUT = v5.ROOT / "results/e3-doubled-1484-v5"


def doubled(data, seed=v5.SEED):
    base, contexts, outcomes, pools, eligible, fallback, fx = data
    slots = base["requests"]
    tasks = sorted(contexts) * 2
    assert len(slots) == len(set(tasks)) == 742
    random.Random(seed).shuffle(tasks)
    duration = Decimal(str(base["duration_ms"])).quantize(Decimal(".000001"))
    requests, ctx, bank, allowed, defaults = [], {}, {}, {}, {}
    occurrence = Counter()
    for i, task in enumerate(tasks):
        cycle, j = divmod(i, len(slots))
        rid = f"arrival-{i + 1:04d}"
        occurrence[task] += 1
        ms = duration * cycle + Decimal(str(slots[j]["relative_arrival_ms"]))
        requests.append(
            {
                "arrival_id": rid,
                "task": task,
                "occurrence": occurrence[task],
                "workload": outcomes[task, "ali_fc"]["workload"],
                "relative_arrival_ms": str(ms),
            }
        )
        ctx[rid], allowed[rid], defaults[rid] = (
            contexts[task],
            eligible[task],
            fallback[task],
        )
        for p in [*v5.four.PROVIDERS, *eligible[task]]:
            bank[rid, p] = outcomes[task, p]
    assert set(occurrence.values()) == {2}
    plan = {"requests": requests, "duration_ms": float(duration * 2), "seed": seed}
    return plan, ctx, bank, pools, allowed, defaults, fx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=STRATEGIES)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    load_dotenv(v5.ROOT / ".env")
    data = doubled(v5.inputs())
    args.output.mkdir(parents=True, exist_ok=True)
    # Identical seed and source tasks must give every policy the same manifest.
    target = args.output / "arrival-plan.json"
    payload = json.dumps(data[0], indent=2) + "\n"
    if target.exists():
        if target.read_text() != payload:
            raise ValueError(
                "Output directory already contains a different arrival plan"
            )
    else:
        temporary = args.output / f"arrival-plan-{args.strategy}.tmp"
        temporary.write_text(payload)
        temporary.replace(target)
    run(args.strategy, data, args.output / args.strategy)


if __name__ == "__main__":
    main()
