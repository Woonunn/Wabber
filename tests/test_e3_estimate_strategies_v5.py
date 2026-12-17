"""Regression checks for the cost-only replay. No cloud logs or model API needed."""

import unittest

from experiments.e3.estimate_strategies_v5 import (
    RULES,
    estimate,
    prices,
    simulate,
    weighted,
)


class PricingTests(unittest.TestCase):
    def test_missing_price_and_unscored_candidate(self):
        for rule in RULES:
            self.assertIsNone(estimate(rule, None, None, None, 0, None)[0])
            self.assertEqual(estimate(rule, 2, None, 0.8, 1, None)[0], 2)
            expected = None if rule == "no_formula" else 7
            self.assertEqual(estimate(rule, None, 7, None, 0, None)[0], expected)
        self.assertEqual(estimate("gate0.1", 2, 7, None, 1, None)[0], 2)
        self.assertEqual(estimate("gate0.1", 2, 7, 0.0, 1, None)[0], 7)

    def test_switch_mix_and_residual(self):
        self.assertAlmostEqual(
            weighted([0.033263428, 0.025294621, 0.037153435]), 0.0321173211632653
        )
        self.assertEqual(estimate("gate0.3", 2, 5, 0.3, 1, None)[0], 2)
        self.assertEqual(estimate("gate0.3", 2, 5, 0.29, 1, None)[0], 5)
        self.assertAlmostEqual(estimate("blend", 2, 5, 0.6, 2, None)[0], 3.8)
        self.assertEqual(estimate("residual", 2, 5, 0.2, 3, -6)[0], 0)

    def test_only_visible_and_same_platform_costs(self):
        task = {"keys": ["fc", "ar"], "model": "m", "group": "g"}
        seen = {
            str(j): {
                "t": "old",
                "key": "fc",
                "cost": j,
                "prices": {"fc": 2, "ar": 3},
                "error": j - 2,
            }
            for j in (1, 2, 3)
        }
        ranked = [("not_returned", 1.0), ("1", 0.6), ("2", 0.5), ("3", 0.4)]
        estimates = prices(task, ranked, seen, {"old": task}, {"old"})
        self.assertEqual(estimates["ar"], (None, 3, None, 0, None))
        self.assertEqual(
            estimates["fc"], (weighted([1, 2, 3]), 2, 0.6, 3, weighted([-1, 0, 1]))
        )
        no_profile = prices(task, ranked[:-1], seen, {"old": task}, set())
        self.assertEqual(no_profile["fc"], (weighted([1, 2]), None, 0.6, 2, None))

    def test_tied_completion_is_invisible(self):
        task = {
            "keys": ["fc"],
            "model": "m",
            "group": "g",
            "family": "x",
            "default": "fc",
            "arms": {"fc": {"prices": {"fc": 1}, "cost": 2, "delay": 5}},
        }
        steps = [
            {
                "rid": str(i),
                "now": now,
                "t": "t",
                "repeat": 1,
                "ranks": [("0", 0.85)] if i else [],
            }
            for i, now in enumerate([10, 16, 17])
        ]
        result = simulate(steps, {"t": task}, {"t": {"t"}}, "history", 9)
        self.assertEqual([r["priced"] for r in result], [0, 0, 1])
