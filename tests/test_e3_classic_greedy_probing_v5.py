"""Causality, information boundaries and cost conservation for classic bandits."""

from decimal import Decimal as D
from math import sqrt

import pytest

from experiments.e3.classic_greedy_probing_v5 import (
    ARMS,
    POLICIES,
    Arrival,
    Bill,
    Bucket,
    Choice,
    Policy,
    replay,
    score,
    summarize,
    windows,
)


def arrival(i, ns, group="g"):
    return Arrival(str(i), f"task-{i}", str(D(ns) / 1_000_000), 1, group, group)


def test_visibility_is_strict_even_at_equal_timestamps():
    # First is complete at +10 ns, available at +11 ns, visible only after +11.
    arrivals = [arrival(i, t) for i, t in enumerate((0, 0, 10, 11, 12, 12))]

    def outcome(task, arm):
        return Bill(D(1), 3e-9, 7e-9 if task == "task-0" else 1)

    choices = replay(arrivals, outcome, Policy("pure", ordered=True), 9)
    assert choices[0][1].available(arrivals[0].decision_ns) == 1_000_000_011
    assert [c.observed for c, _ in choices] == [0, 0, 0, 0, 1, 1]
    assert [c.arm for c, _ in choices] == [*ARMS, ARMS[1], ARMS[1]]
    assert Bill(D(0), 0, 0).available(10) == 12


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: p.name)
def test_only_chosen_arm_read_and_no_future_leakage(policy):
    arrivals = [arrival(i, i * 10) for i in range(60)]

    # Make four dispatches, then delay all later feedback beyond the horizon.
    def bill(task, arm):
        i = int(task.split("-")[1])
        return Bill(D(4 - ARMS.index(arm)), 0, 0 if i < 4 else 1)

    initial = replay(arrivals, bill, policy, 9)
    allowed = iter((a.task, c.arm) for a, (c, _) in zip(arrivals, initial, strict=True))

    def guarded(task, arm):
        assert (task, arm) == next(allowed)
        b = bill(task, arm)
        return Bill(b.cost * 999 if b.exec_s else b.cost, b.route_s, b.exec_s)

    second = replay(arrivals, guarded, policy, 9)
    assert next(allowed, None) is None
    assert [c for c, _ in initial] == [c for c, _ in second]
    assert {c.arm for c, _ in initial[:4]} == set(ARMS)
    assert all(c.observed == 4 and c.incumbent == ARMS[-1] for c, _ in initial[4:])
    assert all(
        (c.reason == "epsilon") == (c.arm != c.incumbent) for c, _ in initial[4:]
    )


def test_causal_means_decay_and_uniform_alternatives():
    b = Bucket()
    for p, price in zip(ARMS, (1, 2, 3, 4)):
        b.pending[p] += 1
        b.observe(p, D(price))
    b.pending[ARMS[0]] += 1
    b.observe(ARMS[0], D(5))
    p = Policy("decay", 0.35, decay=True)
    eps = 0.35 / sqrt(1 + 5 / 3)
    assert b.choose(p, "g", eps) == Choice(ARMS[1], "exploit", "g", 5, eps, ARMS[1])
    assert [b.choose(p, "g", eps * q).arm for q in (0.1, 0.5, 0.9)] == [
        ARMS[0],
        ARMS[2],
        ARMS[3],
    ]


@pytest.mark.parametrize("group", ["family", "domain"])
def test_context_starts_cold_and_does_not_share_feedback(group):
    arrivals = [arrival(i, i * 10, g) for i, g in enumerate("aaaaba")]
    out = replay(
        arrivals, lambda t, p: Bill(D(2), 0, 0), Policy("local", bucket=group), 0
    )
    assert [c.observed for c, _ in out] == [0, 1, 2, 3, 0, 4]
    assert out[-1][0].arm == ARMS[0]


def test_accounting_for_both_probe_kinds_exploitation_and_windows():
    arrivals = [arrival(i, i * 10) for i in range(32)]
    oracle = [(Choice(ARMS[0], "reference"), Bill(D(".01"), 0, 0))] * 32
    choices = [
        (Choice(ARMS[1], kind), Bill(D(cost), 0, 0))
        for kind, cost in [
            ("cold", ".04"),
            ("epsilon", ".08"),
            ("exploit", ".03"),
            ("exploit", ".01"),
        ]
        * 8
    ]
    rows = score("example", arrivals, choices, oracle)
    s = summarize(rows)
    assert s["probe_excess_cost_cny"] == D(".80")
    assert s["exploit_excess_cost_cny"] == D(".16")
    assert (
        s["probe_excess_cost_cny"] + s["exploit_excess_cost_cny"]
        == s["total_cny"] - s["oracle_cny"]
    )
    for count in (8, 15):
        parts = list(windows(rows, count))
        assert [
            j for w in parts for j in range(w["start_idx"], w["end_idx"] + 1)
        ] == list(range(1, 33))
        assert (
            sum(w["probe_excess_cny"] for w in parts)
            == parts[-1]["cumulative_probe_excess_cny"]
            == D(".80")
        )
        assert sum(w["total_cost_cny"] for w in parts) == s["total_cny"]
