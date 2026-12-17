"""Mixed replay must keep task identity, unbiased selection and one shared order."""

import unittest
from decimal import Decimal
from unittest.mock import patch

from experiments.e3.compare_four_platforms import PROVIDERS
from experiments.e3.replay_mixed_harness_routing import combine, measurement_outcomes, select_harness_rows


class MixedHarnessTests(unittest.TestCase):
    def test_bank_feedback_preserves_native_currency_and_business_failure(self):
        source = {'task': 't', 'workload': 'Retail', 'harness': 'deepseek-harness', 'business_passed': False}
        measured, tariffs = {}, {}
        for p in PROVIDERS:
            currency = 'USD' if p.startswith('aws_') else 'CNY'
            lines = [{'amount': .2, 'currency': currency}]
            cost = {'lines': [{'amount': 1.3, 'currency': 'CNY'}], 'fx': {'rates': {'USD': 6.5}}}
            if currency == 'USD':
                cost.update(native_lines=lines, total_usd=.2)
            else:
                cost['lines'] = lines
            measured['deepseek-harness', 't', p] = {**source, 'provider': p, 'cost': cost,
                'deployment': {'provider': p, 'workload': 'Retail', 'cpu': None, 'memory_mb': None, 'disk_mb': None}}
            tariffs[p] = {'currency': currency}
        with patch('experiments.e3.replay_mixed_harness_routing.codex.validate_measurement', return_value=Decimal('.2')):
            outcomes, pools, eligible, fallback = measurement_outcomes([source], measured, {'rates': {'USD': 6.5}}, tariffs)
        self.assertEqual(len(eligible['t']), 4)
        self.assertEqual(pools[fallback['t']]['provider'], 'ali_fc')
        self.assertEqual(outcomes['t', 'aws_lambda']['native_currency'], 'USD')
        self.assertEqual(outcomes['t', 'aws_lambda']['native_cost'], Decimal('.2'))
        self.assertFalse(outcomes['t', 'aws_lambda']['business_passed'])
        with patch('experiments.e3.replay_mixed_harness_routing.codex.validate_measurement', return_value=Decimal('.2')), self.assertRaisesRegex(ValueError, 'inconsistent FX'):
            measurement_outcomes([source], measured, {'rates': {'USD': 7}}, tariffs)

    def test_selection_requires_matching_ids_without_using_prices(self):
        rows = [{"task": f"{w}-{i}", "workload": w, "cost": i}
                for w in ("Filesystem", "Retail", "ScientificComputation") for i in range(71)]
        required = {r['task'] for r in rows if r['workload'] != 'Retail' or int(r['task'].rsplit('-', 1)[1]) < 61}
        selected, omitted = select_harness_rows(rows, required)
        self.assertEqual((selected, omitted), select_harness_rows(rows, required))
        self.assertEqual(len(selected), 203)
        self.assertEqual(len(omitted), 10)
        self.assertTrue(all(r["workload"] == "Retail" for r in omitted))
        changed = [{**r, "cost": -r["cost"]} for r in rows]
        self.assertEqual([r["task"] for r in selected], [r["task"] for r in select_harness_rows(changed, required)[0]])
        with self.assertRaisesRegex(ValueError, 'lacks 1 matching'):
            select_harness_rows(rows, required | {'retail-official-missing'})

    def test_overlapping_ids_keep_separate_outcomes_and_global_shuffled_slots(self):
        parts = []
        for harness, amount in (("codex", "1"), ("deepseek-harness", "2")):
            requests = [{"arrival_id": str(i), "task": str(i), "workload": "Retail"} for i in range(12)]
            outcome = {"cost": Decimal(amount)}
            outcomes = {(r["task"], p): outcome for r in requests for p in (*PROVIDERS, "pool")}
            context = {"descriptors": {r["task"]: {"harness": harness} for r in requests},
                "traces": {r["task"]: {"source": harness} for r in requests}, "source_sha256": {}}
            parts.append((harness, {"requests": requests}, outcomes, context, {"pool": {"provider": "ali_fc"}},
                {r["task"]: ["pool"] for r in requests}, {r["task"]: "pool" for r in requests}))
        slots = {"requests": [{"arrival_id": str(i), "relative_arrival_ms": i * 100} for i in range(24)], "duration_ms": 2400}
        result = combine(parts, slots, 9)
        self.assertEqual(result, combine(parts, slots, 9))
        plan, outcomes, context, _, eligible, _ = result
        self.assertEqual(len({r["arrival_id"] for r in plan["requests"]}), 24)
        self.assertEqual([r["relative_arrival_ms"] for r in plan["requests"]], list(range(0, 2400, 100)))
        harnesses = [r["harness"] for r in plan["requests"]]
        self.assertNotEqual(harnesses[:12], ["codex"] * 12)
        self.assertFalse(plan["feedback_reset_between_harnesses"])
        for r in plan["requests"]:
            self.assertEqual(context["descriptors"][r["arrival_id"]]["harness"], r["harness"])
            self.assertEqual(outcomes[r["arrival_id"], "pool"]["cost"], Decimal("1" if r["harness"] == "codex" else "2"))
            self.assertEqual(eligible[r["arrival_id"]], ["pool"])


if __name__ == "__main__":
    unittest.main()
