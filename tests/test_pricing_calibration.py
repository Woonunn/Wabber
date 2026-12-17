"""Public-rate metering, explicit native usage and native tariff calibration."""

import copy
import json
import math
import unittest
from pathlib import Path

from atsuite.analysis.api import price_metrics
from atsuite.analysis.model import ProviderMetric, RunContext, StateObservation
from atsuite.provider_model.analytical import predict_cost, price_usage
from atsuite.provider_model.observation import execution_context
from experiments.e3.calibrate_pricing import reference_cost, snapshot
from tests.test_provider_model import pool, profile

CARDS = json.loads((Path(__file__).resolve().parents[1] / "experiments/exp1/configs/stage6-tariffs.json").read_text())


class PricingCalibrationTests(unittest.TestCase):
    def price(self, provider, fields=None, state=None):
        context = RunContext("test", provider, "", "", "", "", "")
        metrics = [ProviderMetric("test", provider, "native_request", fields=fields)] if fields else []
        return price_metrics(context, metrics, state or [])

    def test_lambda_rounds_init_once_and_counts_requests(self):
        raw = self.price("aws_lambda", {"duration_ms": .3, "init_duration_ms": .8, "memory": 1024,
                                         "request_count": 3})
        billed = self.price("aws_lambda", {"billed_duration_ms": 2, "init_duration_ms": 999,
                                            "memory": 1024, "request_count": 3})
        self.assertEqual([r.amount for r in raw], [r.amount for r in billed])
        self.assertAlmostEqual(raw[0].amount, 6e-7)
        self.assertAlmostEqual(raw[1].amount, .002 * .0000166667)

    def test_s3_total_operations_are_not_multiplied_and_missing_mix_is_explicit(self):
        state = StateObservation("test", "aws_lambda", "snapshot", operation_count=10)
        cost = self.price("aws_lambda", state=[state])
        self.assertAlmostEqual(sum(r.amount for r in cost), 5 * 5e-6 + 5 * 4e-7)
        state.metadata = {"read_operations": 8}
        self.assertAlmostEqual(sum(r.amount for r in self.price("aws_lambda", state=[state])), 2 * 5e-6 + 8 * 4e-7)
        state.metadata = {"read_operations": 3, "write_operations": 2}
        self.assertAlmostEqual(sum(r.amount for r in self.price("aws_lambda", state=[state])), 2 * 5e-6 + 3 * 4e-7)

    def test_monthly_fc_tier_is_not_inferred_from_one_large_request(self):
        costs = self.price("ali_fc", {"duration_ms": 3e11, "cpu": 1, "memory": 0})
        self.assertAlmostEqual(next(r.amount for r in costs if r.category == "cpu"), 3e8 * .00011)

    def test_native_units_include_protocol_calls_and_actual_agentcore_memory(self):
        p, sample = pool(), profile()
        p["provider"] = "aws_agentcore"
        p["resources"] = {"cpu": None, "memory_mb": None, "disk_mb": None}
        sample["execution_pool"] = execution_context(p)
        sample["billable_usage"] = {"cpu_s": 7, "memory_gb_s": 123, "disk_gb_s": 0,
            "invocations": 12, "read": 0, "write": 0, "storage_gb_s": 0, "transfer_gb": 0}
        result = predict_cost([sample], p, CARDS["aws_agentcore"], [], measured=True)
        self.assertTrue(result["complete"])
        self.assertTrue(result["calibrated"])
        self.assertAlmostEqual(result["total"]["mean"], 7 * .0895 / 3600 + 123 * .00945 / 3600)
        foreign = copy.deepcopy(p)
        foreign["environment"] = "different-environment"
        with self.assertRaises(ValueError):
            predict_cost([sample], foreign, CARDS["aws_agentcore"], [], measured=True)

    def test_unknown_units_stay_missing_and_invalid_units_are_rejected(self):
        card = CARDS["aws_lambda"]
        result = price_usage({"invocations": 1}, card)
        self.assertIn("memory_gb_s", result["missing"])
        for value in [-1, math.nan, math.inf, True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                price_usage({"memory_gb_s": value}, card)

    def test_compute_already_in_pool_floor_is_not_charged_again(self):
        card = copy.deepcopy(CARDS["ali_fc"])
        card["compute_in_pool_floor"] = True
        result = price_usage(dict(cpu_s=10, memory_gb_s=20, disk_gb_s=30, invocations=2,
                                  read=0, write=0, storage_gb_s=0, transfer_gb=0), card)
        self.assertAlmostEqual(result["total"], 2 * card["rates"]["invocation"])

    def test_snapshot_uses_largest_read_or_written_size(self):
        response = {"provider_metadata": {"state_sync": {"load_bytes": 100, "save_bytes": 50}}}
        row = {"provider": "aws_lambda", "uid": "u", "initialize": {}, "verification": {},
               "tool_responses": [{"response": response}], "started_epoch_s": 0, "completed_epoch_s": 11}
        self.assertAlmostEqual(snapshot(row).size_gb, 100 / 2**30)

    def test_independent_rate_equations_match_all_four_cards(self):
        usage = dict(cpu_s=3, memory_gb_s=7, disk_gb_s=2, invocations=9,
                     read=4, write=5, storage_gb_s=100, transfer_gb=0)
        for provider, card in CARDS.items():
            with self.subTest(provider=provider):
                self.assertAlmostEqual(price_usage(usage, card)["total"], reference_cost(usage, provider))

if __name__ == "__main__":
    unittest.main()
