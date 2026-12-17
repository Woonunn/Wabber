"""First-probe payback for cost routing, using visible visits and attributable charges."""

import math
from collections import defaultdict
from statistics import median

from atsuite.provider_model.model import _compatible
from atsuite.provider_model.observation import BACKENDS


def first_probe_worthwhile(visits, reference_cost, candidate_cost, attempts):
    """Can estimated savings on future similar visits cover this probe's downside?"""
    if reference_cost is None or candidate_cost is None:
        # One extra incumbent charge at risk, half a charge of possible saving per visit.
        return visits >= 2
    margin = candidate_cost / math.sqrt(1 + attempts)
    upside = max(0, reference_cost - max(0, candidate_cost - margin))
    downside = max(0, candidate_cost + margin - reference_cost)
    return visits * upside >= downside


def attach_payback_evidence(router, candidates, family, fallback, now, revision):
    """Use one visible revision per request, plus arrivals still awaiting feedback."""
    config = router.exploration.config
    epoch = config["epoch_ns"] if revision == router.exploration_revision else now
    cutoff = max(epoch, now - config["window_s"] * 1e9)
    provider, pools, fx = router.provider, router.pools, router.fx
    visits = {
        rid
        for rid, decision in router.active.items()
        if decision["model_revision"] == revision
        and decision.get("arrival_family") == family
        and cutoff <= decision["decision_ns"] <= now
    }
    amounts = defaultdict(list)
    eligible = [c for c in candidates if not c["flags"]]
    with provider.lock:
        for history in provider.samples.values():
            row = next((r for r in reversed(history) if r["available_ns"] < now), None)
            if not row or row["kind"] != "request" or row["_arrival_family"] != family:
                continue
            if row.get("routing_revision", revision) != revision:
                continue
            arrival = row.get("arrival_ns")
            if arrival is None or arrival < epoch or arrival > now:
                continue
            if arrival >= cutoff:
                visits.add(row["id"])
            cost = row.get("cost") or {}
            if (
                row["available_ns"] < cutoff
                or row.get("capacity_transition")
                or not cost.get("complete")
                or cost.get("scope")
                not in {"request_execution", "matched_native_usage"}
            ):
                continue
            for c in eligible:
                pool = pools[c["key"]]
                if (
                    _compatible(row["pool"], pool)
                    and cost["currency"] == BACKENDS[pool["provider"]][2]
                ):
                    rate = fx["rates"].get(cost["currency"]) if fx else 1
                    if rate is not None:
                        amounts[c["key"]].append(
                            sum(cost["components"].values()) * rate
                        )
    for c in eligible:
        prices = amounts[c["key"]]
        c["evidence"]["first_probe"] = {
            "family": family,
            "previous_visits": len(visits),
            "fallback": c["key"] == fallback,
            "observed_cost": median(prices) if prices else None,
            "currency": fx["currency"]
            if fx
            else BACKENDS[pools[c["key"]]["provider"]][2],
        }


def filter_first_probes(offers, candidates, incumbent):
    """Only filter new alternatives when a feasible reference can carry the request."""
    if not offers:
        return offers
    by_key = {c["key"]: c for c in candidates}
    reference = incumbent or next(
        (c for c in candidates if c["evidence"].get("first_probe", {}).get("fallback")),
        None,
    )
    if not reference or "first_probe" not in reference["evidence"]:
        return offers
    info = reference["evidence"]["first_probe"]
    base = info["observed_cost"]
    if base is None:
        base = reference["objective_cost"]
    kept = []
    for offer in offers:
        c = by_key[offer["key"]]
        evidence = c["evidence"]["first_probe"]
        if c["key"] != reference["key"] and evidence["observed_cost"] is None:
            estimated = (
                c["objective_cost"]
                if evidence["currency"] == info["currency"]
                else None
            )
            if not first_probe_worthwhile(
                info["previous_visits"], base, estimated, c["evidence"]["attempts"]
            ):
                evidence["deferred"] = True
                continue
        kept.append(offer)
    if incumbent is None and all(o["key"] == reference["key"] for o in kept):
        return []
    return kept
