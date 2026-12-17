"""Exercise first-probe payback through online admission and delayed receipts."""

from atsuite.provider_model import ProviderModel
from atsuite.routing import OnlineRouter
from atsuite.routing.payback import first_probe_worthwhile
from atsuite.workload import WorkloadModel
from tests.stage6_fixtures import bounds
from tests.test_provider_model import cost, pool
from tests.test_workload import trace
from tests.workload_fixtures import describe


def router():
    pools = {key: {**pool(), "environment": key} for key in ("first", "second")}
    return OnlineRouter(
        WorkloadModel(),
        ProviderModel(),
        pools,
        dict.fromkeys(pools, 20),
        default_pool="first",
        latency_weight=0,
        enable_context_routing=True,
        execution_bounds={key: bounds() for key in pools},
        fx={
            "currency": "CNY",
            "rates": {"CNY": 1, "USD": 7},
            "source": "test",
            "date": "2026-11-26",
        },
        exploration={"epsilon": 1, "seed": 9},
    )


def evidence(decision, key="first"):
    return next(
        c["evidence"]["first_probe"] for c in decision["candidates"] if c["key"] == key
    )


def test_cold_family_uses_fallback_then_allows_discovery():
    r = router()
    context = describe(prompt="Count files")
    first = r.decide("one", descriptor=context, as_of_ns=10)
    assert first["selected"] == "first" and not first["exploration"]["explored"]
    assert evidence(first)["previous_visits"] == 0
    assert r.decide("one", descriptor=context, as_of_ns=11) == first
    preview = r.decide("preview", descriptor=context, as_of_ns=12, shadow=True)
    assert evidence(preview)["previous_visits"] == 1
    second = r.decide("two", descriptor=context, as_of_ns=13)
    assert second["selected"] == "first" and evidence(second)["previous_visits"] == 1
    third = r.decide("three", descriptor=context, as_of_ns=14)
    assert evidence(third)["previous_visits"] == 2
    assert third["exploration"]["probabilities"]["second"] > 0
    other = r.decide(
        "large",
        descriptor=describe(files=[{"name": "large", "bytes": 99999}]),
        as_of_ns=15,
    )
    assert evidence(other)["previous_visits"] == 0


def test_receipt_revision_is_used_once_only_when_visible_and_in_common_currency():
    r = router()
    ctx = describe()
    r.decide("a", descriptor=ctx, as_of_ns=10)
    row = r.complete("a", trace("a", arrival=10, end=20), available_ns=20)
    revised = {
        **row,
        "cost": {**cost(2, complete=True), "scope": "matched_native_usage"},
        "available_ns": 30,
    }
    r.provider.update(revised)
    r.provider.update(
        {
            **revised,
            "available_ns": 40,
            "cost": {**revised["cost"], "components": {"compute": 3}},
        }
    )
    assert (
        evidence(r.decide("early", descriptor=ctx, as_of_ns=30, shadow=True))[
            "observed_cost"
        ]
        is None
    )
    at31 = evidence(r.decide("visible", descriptor=ctx, as_of_ns=31, shadow=True))
    assert (at31["previous_visits"], at31["observed_cost"], at31["currency"]) == (
        1,
        14,
        "CNY",
    )
    assert (
        evidence(r.decide("updated", descriptor=ctx, as_of_ns=41, shadow=True))[
            "observed_cost"
        ]
        == 21
    )
    r.exploration.config["window_s"] = 1
    assert (
        evidence(r.decide("expired", descriptor=ctx, as_of_ns=2_000_000_000))[
            "previous_visits"
        ]
        == 0
    )


def test_unavailable_default_does_not_block_the_only_feasible_arm():
    r = router()
    r.observe_occupancy("first", 20)
    assert r.decide("a", descriptor=describe(), as_of_ns=10)["selected"] == "second"


def test_payback_uses_estimated_savings_and_probe_downside():
    # Estimate 4, one quarter uncertainty: possible cost 3..5, incumbent 3.5.
    assert not first_probe_worthwhile(2, 3.5, 4, 15)
    assert first_probe_worthwhile(3, 3.5, 4, 15)


def test_completed_old_revision_does_not_open_discovery_after_reconfiguration():
    r = router()
    ctx = describe()
    r.decide("old", descriptor=ctx, as_of_ns=10)
    r.set_capacity("first", {**r.pools["first"], "resources": {"memory_mb": 1024}}, 20)
    assert (
        evidence(r.decide("new", descriptor=ctx, as_of_ns=11))["previous_visits"] == 0
    )
    r.complete("old", trace("old", arrival=10, end=20), available_ns=20, actual_cost=7)
    result = evidence(r.decide("next", descriptor=ctx, as_of_ns=21))
    assert result["previous_visits"] == 1 and result["observed_cost"] is None
