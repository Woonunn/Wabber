"""Experimental exploration rules for a cost-only Wabber replay."""

import math
from collections import defaultdict
from statistics import median

from atsuite.routing.exploration import Exploration
from atsuite.routing.payback import first_probe_worthwhile
from atsuite.workload.descriptor import arrival_family

__all__ = ["RuleExperiment", "arrival_family"]


class RuleExperiment(Exploration):
    """Only the experimental runner installs this policy on a fresh OnlineRouter."""

    def __init__(self, config, rules):
        super().__init__(config)
        self.rules = set(rules)
        self.arrivals = defaultdict(list)
        self.receipts = defaultdict(list)
        self.actions = []
        self.revision = None

    def arrive(self, stamp, family, fallback, revision):
        if revision != self.revision:
            self.arrivals.clear()
            self.receipts.clear()
            self.revision = revision
        self.stamp, self.family, self.fallback = stamp, family, fallback
        cutoff = stamp - self.config["window_s"] * 1e9
        visits = self.arrivals[family] = [
            t for t in self.arrivals[family] if t >= cutoff
        ]
        self.previous_visits = len(visits)
        visits.append(stamp)
        self.charges = defaultdict(list)
        self.history = self.receipts[family] = [
            r for r in self.receipts[family] if r[0] >= cutoff
        ]
        for available, key, amount in self.history:
            if available < stamp:
                self.charges[key].append((available, amount))
        self.actions = []

    def observe(self, stamp, family, key, amount, revision):
        if revision == self.revision:
            self.receipts[family].append((stamp, key, amount))

    def opportunities(self, candidates, incumbent, *, cost_weight, latency_weight):
        assert latency_weight == 0 and cost_weight == 1
        offers = super().opportunities(
            candidates,
            incumbent,
            cost_weight=cost_weight,
            latency_weight=latency_weight,
        )
        by_key = {c["key"]: c for c in candidates}
        reference = incumbent or by_key.get(self.fallback)
        reference_key = reference["key"] if reference else None
        reference_cost = self.estimate(reference)
        by_offer = {o["key"]: o for o in offers}
        # An expensive observation warrants a later recheck even when the legacy
        # optimistic screen would never reconsider it. All admission limits still apply.
        if "retry" in self.rules and incumbent and reference_cost is not None:
            for c in candidates:
                key = c["key"]
                samples = self.charges[key]
                if (
                    key == reference_key
                    or not samples
                    or c["flags"]
                    or not c["execution_bounds"]
                ):
                    continue
                if (
                    c["objective_latency"] is not None
                    and c["objective_latency"] >= c["execution_bounds"]["timeout_s"]
                ):
                    continue
                values = [price for _, price in samples]
                center = median(values)
                if center <= reference_cost:
                    continue
                # One anomalous bill has limited influence. Repeat confirmation
                # increases the interval; the evidence window permits a fresh start.
                expensive = sum(price > reference_cost for price in values)
                ratio = center / max(reference_cost, 1e-12)
                interval = min(
                    1024, math.ceil(min(ratio, 8) * 2 ** min(expensive - 1, 7))
                )
                age = sum(
                    samples[-1][0] < t < self.stamp for t in self.arrivals[self.family]
                )
                if age < interval:
                    if key in by_offer:
                        self.actions.append(("retry_defer", key))
                    by_offer.pop(key, None)
                elif key not in by_offer:
                    by_offer[key] = {
                        "key": key,
                        "weight": 1 / math.sqrt(1 + len(samples)),
                        "reason": "scheduled_recheck",
                        "optimistic_objective": None,
                        "incumbent_objective": reference_cost,
                        "evidence": c["evidence"],
                    }
                    self.actions.append(("retry_reopen", key))
        result = []
        for key, offer in by_offer.items():
            candidate = by_key[key]
            if "pending" in self.rules and candidate["evidence"]["pending_feedback"]:
                self.actions.append(("pending", key))
                continue
            if (
                "payback" in self.rules
                and key != reference_key
                and not self.charges[key]
            ):
                estimate = self.estimate(candidate)
                if not first_probe_worthwhile(
                    self.previous_visits,
                    reference_cost,
                    estimate,
                    candidate["evidence"]["attempts"],
                ):
                    self.actions.append(("payback", key))
                    continue
            result.append(offer)
        if (
            incumbent is None
            and result
            and all(o["key"] == reference_key for o in result)
        ):
            return []
        return result

    def estimate(self, candidate):
        if not candidate:
            return None
        prices = self.charges[candidate["key"]]
        return median(x[1] for x in prices) if prices else candidate["objective_cost"]
