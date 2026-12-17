"""Targeted tests of discovery, delayed feedback and rechecking."""

from experiments.e3.exploration_rules import RuleExperiment


def candidate(key, amount=None, attempts=0, pending=0):
    return {
        "key": key,
        "objective_cost": amount,
        "objective_latency": 1,
        "currency": "CNY",
        "flags": [],
        "execution_bounds": {"timeout_s": 60},
        "cost": {},
        "evidence": {
            "attempts": attempts,
            "successes": attempts,
            "pending_feedback": pending,
        },
    }


def offers(policy, options, incumbent):
    return {
        o["key"]: o
        for o in policy.opportunities(
            options, incumbent, cost_weight=1, latency_weight=0
        )
    }


def test_first_probe_uses_only_past_similar_arrivals():
    p = RuleExperiment({}, ["payback"])
    a, b = candidate("a", 1), candidate("b")
    for index in range(3):
        p.arrive(index + 1, "family", "a", "revision")
        assert ("b" in offers(p, [a, b], a)) == (index >= 2)
    p.arrive(4, "different", "a", "revision")
    assert not offers(p, [a, b], a)


def test_pending_probe_leaves_other_platform_eligible_and_preserves_fallback():
    p = RuleExperiment({}, ["pending"])
    p.arrive(10, "family", "a", "revision")
    a, b, c = candidate("a", 1, 3), candidate("b", 1, 3, 1), candidate("c", 1, 3)
    assert set(offers(p, [a, b, c], a)) == {"c"}
    for opt in (a, b, c):
        opt.update(objective_cost=None)
        opt["evidence"].update(attempts=0, pending_feedback=1)
    assert not offers(p, [a, b, c], None)
    selected, draw = p.choose(
        "busy", None, [a, b, c], a, None, cost_weight=1, latency_weight=0
    )
    assert selected is a and not draw["explored"]


def test_expensive_sample_is_rechecked_and_a_tariff_change_starts_fresh():
    p = RuleExperiment({}, ["payback", "retry"])
    a, b = candidate("a", 1), candidate("b", 4, 1)
    p.arrive(1, "family", "a", "v1")
    p.observe(2, "family", "b", 4, "v1")
    p.arrive(2, "family", "a", "v1")
    assert not p.charges["b"]
    for t in range(3, 8):
        p.arrive(t, "family", "a", "v1")
        o = offers(p, [a, b], a)
        if t < 7:
            assert "b" not in o
        else:
            assert o["b"]["reason"] == "scheduled_recheck"
    p.arrive(8, "family", "a", "v2")
    p.observe(9, "family", "b", 4, "v1")
    p.arrive(10, "family", "a", "v2")
    assert not p.charges["b"] and p.previous_visits == 1


def test_payback_means_savings_remain_positive_until_end():
    from decimal import Decimal

    from experiments.e3.report_exploration_rules_v5 import recovery

    result = recovery([Decimal(x) for x in (-3, 4, -2, 2, 2)])
    assert result == {
        "status": "recovered",
        "request": 4,
        "following_n": 1,
        "following_savings_per_1000_cny": "2000",
    }
    assert recovery([1, -1])["request"] is None
    assert recovery([0, 0])["status"] == "tied"
    assert recovery([0, 1])["status"] == "ahead_without_prior_deficit"


def test_confirmed_premium_extends_the_retry_interval():
    p = RuleExperiment({}, ["retry"])
    a, b = candidate("a", 1), candidate("b", 4, 2)
    p.arrive(1, "family", "a", "fixed")
    p.observe(2, "family", "b", 4, "fixed")
    p.observe(4, "family", "b", 4, "fixed")
    for t in range(5, 14):
        p.arrive(t, "family", "a", "fixed")
        assert ("b" in offers(p, [a, b], a)) == (t == 13)
