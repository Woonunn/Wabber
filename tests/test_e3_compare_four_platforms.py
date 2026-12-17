"""Four-arm comparison preserves selected costs and an independent random draw."""

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from experiments.e3.compare_four_platforms import PROVIDERS, append_shuffled_pass, compare, report
from experiments.e3.replay_routing import replay


class FourPlatformComparisonTests(unittest.TestCase):
    def test_second_pass_has_new_ids_same_tasks_shifted_slots_and_aliases(self):
        requests = [{"arrival_id": str(i), "task": str(i), "relative_arrival_ms": i * 10, "workload": "Retail"}
                    for i in range(5)]
        outcomes = {(r["arrival_id"], p): {"task": r["task"], "cost": Decimal("0.1")}
                    for r in requests for p in [*PROVIDERS, "pool"]}
        context = {"descriptors": {r["arrival_id"]: {"hint": r["task"]} for r in requests}}
        eligible = {r["arrival_id"]: ["pool"] for r in requests}
        fallback = {r["arrival_id"]: "pool" for r in requests}
        plan = append_shuffled_pass({"requests": requests, "duration_ms": 100}, outcomes, context, eligible, fallback, 10)
        self.assertEqual(plan["duration_ms"], 200)
        self.assertFalse(plan["feedback_reset_between_passes"])
        self.assertEqual(len({r["arrival_id"] for r in plan["requests"]}), 10)
        first, second = plan["requests"][:5], plan["requests"][5:]
        self.assertEqual([r["task"] for r in first], [r["task"] for r in requests])
        self.assertCountEqual([r["task"] for r in first], [r["task"] for r in second])
        self.assertNotEqual([r["task"] for r in first], [r["task"] for r in second])
        self.assertEqual([Decimal(r["relative_arrival_ms"]) for r in second], [Decimal(100 + i * 10) for i in range(5)])
        for r in second:
            self.assertIs(outcomes[r["arrival_id"], "pool"], outcomes[r["task"], "pool"])
            self.assertEqual(context["descriptors"][r["arrival_id"]], context["descriptors"][r["task"]])
            self.assertIsNot(context["descriptors"][r["arrival_id"]], context["descriptors"][r["task"]])
            self.assertEqual(eligible[r["arrival_id"]], ["pool"])

    def test_random_is_reproducible_and_all_six_prefixes_are_exact(self):
        rows = [{"arrival_id": str(i), "request_index": i, "workload": "Retail", "selected_provider": "pool",
                 "cost_cny": "0.2", "routing_model_cost_cny": "0.01"} for i in range(1, 10)]
        outcomes = {(r["arrival_id"], p): {"cost": Decimal(j) / 10}
                    for r in rows for j, p in enumerate(PROVIDERS, 1)}
        pools = {"pool": {"provider": "ali_agentrun"}}
        series, summary, records = compare(rows, outcomes, pools, 9)
        self.assertEqual((series, summary, records), compare(rows, outcomes, pools, 9))
        self.assertEqual(len(summary["strategies"]), 6)
        self.assertEqual(series[-1]["wabber_cny"], "1.89")
        for strategy in [*PROVIDERS, "random", "wabber"]:
            running = Decimal(0)
            for point, record in zip(series, records):
                running += Decimal(record[strategy + "_cost_cny"])
                self.assertEqual(Decimal(point[strategy + "_cny"]), running)
        for row in records:
            self.assertEqual(Decimal(row["random_cost_cny"]), outcomes[row["arrival_id"], row["random_provider"]]["cost"])
        _, partial, _ = compare([{**row, "routing_cost_complete": False} for row in rows], outcomes, pools, 9)
        wabber = next(r for r in partial["strategies"] if r["strategy"] == "wabber")
        self.assertFalse(wabber["cost_complete"])
        self.assertIsNone(wabber["saving_vs_random_pct"])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report(output, series, {**summary, "limits": [], "passes": 2, "pass_boundary_request": 4}, draw_table=False)
            self.assertTrue((output / "cumulative_cost.png").exists())
            self.assertFalse(list(output.glob("comparison_table.*")))
            self.assertFalse((output / "comparison.csv").exists())

    def test_aws_replay_feedback_stays_usd_and_only_measured_pools_are_admitted(self):
        charges, feedback, controls = [], [], []
        def decide(rid, *args, **kwargs):
            controls.append(kwargs)
            return {"selected": "aws_pool", "reason": "fixture", "prediction_overhead": {"cost": 0, "total_latency_s": 0},
                "exploration": {"explored": False}, "workload": {"sample_count": 0, "match_basis": "fixture",
                "retrieval": {}, "low_confidence": True, "missing_context": [], "joint_profiles": []}, "candidates": []}
        def complete(rid, trace, **kwargs):
            charges.append(kwargs["actual_cost"])
            return {"measurements": {"latency_s": 1}}
        router = SimpleNamespace(decide=decide, complete=complete, provider=SimpleNamespace(update=feedback.append))
        chosen = {"cost": Decimal("6.5"), "native_cost": Decimal("1"), "native_currency": "USD",
                  "native_cost_components": [{"category": "cpu", "amount": 1, "currency": "USD"}],
                  "latency_s": 1, "success": True, "directory": "fixture"}
        outcomes = {("t", p): chosen for p in ["aws_pool", "ali_fc", "ali_agentrun"]}
        with tempfile.TemporaryDirectory() as directory:
            rows = replay({"requests": [{"arrival_id": "t", "task": "t", "workload": "Retail", "relative_arrival_ms": 0}],
                           "duration_ms": 1000}, {"t": {}}, outcomes, router,
                lambda r: {"spans": [{"start_ns": 0, "end_ns": 1}]}, Path(directory) / "run",
                providers=("aws_pool",), eligible_pools={"t": ["aws_pool"]}, fallback_pools={"t": "aws_pool"})
        self.assertEqual(charges, [1.0])
        self.assertEqual(feedback[0]["cost"]["currency"], "USD")
        self.assertEqual(feedback[0]["cost"]["components"], {"cpu": 1})
        self.assertEqual(rows[0]["cumulative_cost_cny"], "6.5")
        self.assertEqual(controls[0]["allowed_pools"], {"aws_pool"})
        self.assertEqual(controls[0]["fallback_pool"], "aws_pool")


if __name__ == "__main__":
    unittest.main()
