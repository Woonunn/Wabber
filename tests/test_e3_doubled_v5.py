"""Repeated task descriptors stay the same, but feedback gets distinct request IDs."""

from collections import Counter

from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.replay_doubled_v5 import doubled
from experiments.e3.replay_routing import ms_ns


def test_both_copies_are_globally_shuffled_and_share_only_source_measurements():
    tasks = [f"task-{n:03d}" for n in range(742)]
    slots = [{"relative_arrival_ms": str(2 * i)} for i in range(742)]
    contexts = {t: {"prompt": t} for t in tasks}
    eligible = dict.fromkeys(tasks, v5.four.PROVIDERS)
    fallback = dict.fromkeys(tasks, "ali_fc")
    receipts = {
        (t, p): {"workload": "test", "task": t}
        for t in tasks
        for p in v5.four.PROVIDERS
    }
    data = (
        {"requests": slots, "duration_ms": 1484.12345678},
        contexts,
        receipts,
        {},
        eligible,
        fallback,
        {},
    )
    plan, ctx, bank, _, allowed, defaults, _ = doubled(data)
    stream = plan["requests"]
    assert len(ctx) == len(allowed) == len(defaults) == len(stream) == 1484
    assert Counter(r["task"] for r in stream) == dict.fromkeys(tasks, 2)
    assert plan == doubled(data)[0]
    assert {r["occurrence"] for r in stream[:742]} == {1, 2}
    stamps = [ms_ns(r["relative_arrival_ms"]) for r in stream]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)
    pairs = Counter()
    for r in stream:
        rid, task = r["arrival_id"], r["task"]
        pairs[task] += 1
        assert r["occurrence"] == pairs[task]
        assert rid != task and ctx[rid] == contexts[task]
        assert all(bank[rid, p] is receipts[task, p] for p in allowed[rid])
