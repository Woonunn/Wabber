"""Isolate whether a previously expensive option can be rediscovered after its cost falls."""

from decimal import Decimal

from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.stress_exploration_rules_v5 import simulate
from experiments.e3.test_exploration_rules_v5 import OUTPUT, STRATEGIES


def main():
    # Same visible context, eligible providers, completion delay and random draw
    # per seed. Only the chosen arm ever reveals a price to the selector.
    config = v5.read_json(v5.OUT / "summary.json")["policy"]
    tasks = ["before"] * 1200 + ["after"] * 1000
    pools = dict.fromkeys(("before", "after"), ("ali_fc__demo", "aws_lambda__demo"))
    contexts = dict.fromkeys(pools)
    rows = []
    for regime, later in (("stable", "0.04"), ("unannounced_drop", "0.005")):
        costs = {
            stage: {
                "ali_fc_cny": "0.01",
                "aws_lambda_cny": price,
                "ali_fc_latency_s": 10,
                "aws_lambda_latency_s": 10,
                "routing_delay_s": 0,
            }
            for stage, price in (("before", "0.04"), ("after", later))
        }
        for seed in range(30):
            for name in STRATEGIES:
                result = simulate(
                    name, "same-inputs", tasks, seed, config, contexts, pools, costs
                )
                last = result[1200:]
                first = next(
                    (i for i, price in enumerate(last, 1) if price == Decimal(later)),
                    None,
                )
                rows.append(
                    {
                        "scenario": regime,
                        "seed": seed,
                        "strategy": name,
                        "early_b_probes": sum(
                            price == Decimal("0.04") for price in result[:1200]
                        ),
                        "first_b_after_boundary": first,
                        "last_1000_b_choices": sum(
                            price == Decimal(later) for price in last
                        ),
                        "last_1000_cny": sum(last),
                    }
                )
    v5.four.write_csv(OUTPUT / "synthetic-price-change.csv", rows)


if __name__ == "__main__":
    main()
