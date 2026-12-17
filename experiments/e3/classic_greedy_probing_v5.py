"""Replay selected-bill greedy policies on the two archived v5 arrival plans."""

import csv
import hashlib
import heapq
import itertools
import json
import math
import random
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SINGLE = RESULTS / "e3-combined-742-cold-start-v5"
DOUBLE = RESULTS / "e3-doubled-1484-v5"
RULES = RESULTS / "e3-three-exploration-rules-v5"
OUT = RESULTS / "e3-classic-greedy-probing-v5"
ARMS = ("ali_fc", "ali_agentrun", "aws_lambda", "aws_agentcore")
SEED = 9
SEEDS = range(20)


@dataclass(frozen=True)
class Policy:
    name: str
    epsilon: float = 0
    bucket: str = "global"
    decay: bool = False
    ordered: bool = False


POLICIES = [
    Policy("pure_greedy", ordered=True),
    Policy("pure_greedy_random"),
    *[Policy(f"epsilon_greedy_{e:03}", e / 100) for e in (10, 20, 35)],
    Policy("decay_epsilon_greedy_035", 0.35, decay=True),
    *[
        Policy(
            f"contextual_bandit_greedy_{kind}_{e:03}_{group}",
            e / 100,
            group,
            kind == "decay",
        )
        for group in ("domain", "family")
        for kind, e in (("fixed", 20), ("fixed", 35), ("decay", 35))
    ],
]


@dataclass(frozen=True)
class Arrival:
    rid: str
    task: str
    ms: str
    occurrence: int
    domain: str
    family: str

    @property
    def decision_ns(self):
        return 1_000_000_000 + int(D(self.ms) * 1_000_000)


@dataclass(frozen=True)
class Bill:
    cost: D
    route_s: float
    exec_s: float

    def available(self, now):
        return now + max(1, round((self.route_s + self.exec_s) * 1e9)) + 1


@dataclass(frozen=True)
class Choice:
    arm: str
    reason: str
    bucket: str = ""
    observed: int | None = None
    epsilon: float | None = None
    incumbent: str = ""

    @property
    def probe(self):
        return self.reason in ("cold", "epsilon", "archived_probe")


class Bucket:
    """The policy sees counts of pending dispatches, never their prices or finish times."""

    def __init__(self):
        self.completed = Counter()
        self.pending = Counter()
        self.total = Counter()

    def observe(self, arm, cost):
        self.pending[arm] -= 1
        self.completed[arm] += 1
        self.total[arm] += cost

    def choose(self, policy, key, draw):
        n = self.completed.total()
        unseen = [p for p in ARMS if not self.completed[p]]
        if unseen:
            candidates = [p for p in unseen if not self.pending[p]] or unseen
            arm = candidates[0 if policy.ordered else int(draw * len(candidates))]
            return Choice(arm, "cold", key, n, 1.0)
        best = min(ARMS, key=lambda p: self.total[p] / self.completed[p])
        eps = policy.epsilon / math.sqrt(1 + n / 3) if policy.decay else policy.epsilon
        if draw < eps:
            others = [p for p in ARMS if p != best]
            arm = others[min(int(draw / eps * len(others)), len(others) - 1)]
            return Choice(arm, "epsilon", key, n, eps, best)
        return Choice(best, "exploit", key, n, eps, best)


def uniform(seed, rid):
    # Same seed bytes as Exploration.choose with archived epoch_ns=0.
    return random.Random(hashlib.sha256(f"{seed}:0:{rid}".encode()).digest()).random()


def replay(arrivals, selected_bill, policy, seed):
    """Environment queries the chosen outcome once per dispatch. No oracle here."""
    groups = defaultdict(Bucket)
    queue = []
    choices = []
    for i, a in enumerate(arrivals):
        now = a.decision_ns
        while queue and queue[0][0] < now:
            _, _, key, arm, cost = heapq.heappop(queue)
            groups[key].observe(arm, cost)
        key = "global" if policy.bucket == "global" else getattr(a, policy.bucket)
        state = groups[key]
        choice = state.choose(policy, key, uniform(seed, a.rid))
        state.pending[choice.arm] += 1
        bill = selected_bill(a.task, choice.arm)
        heapq.heappush(queue, (bill.available(now), i, key, choice.arm, bill.cost))
        choices.append((choice, bill))
    return choices


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load():
    from atsuite.workload.descriptor import arrival_family
    from experiments.e3 import replay_combined_v5 as v5
    from experiments.e3.replay_doubled_v5 import doubled

    matrix = SINGLE / "merged-measurements.csv"
    seal = v5.read_json(SINGLE / "input-seal.json")
    assert v5.digest(matrix) == seal[str(matrix.relative_to(ROOT))]
    assert ARMS == v5.four.PROVIDERS and SEED == v5.SEED
    data = v5.inputs()
    base, contexts, _, pools, eligible, fallback, _ = data
    families = {t: arrival_family(c) for t, c in contexts.items()}
    assert all(families.values()) and len(families) == 742
    source = {r["task"]: r for r in table(matrix)}
    single = table(SINGLE / "requests.csv")
    assert source.keys() == eligible.keys() == families.keys()
    bank = {}
    for r in single:
        t = r["task"]
        assert {pools[k]["provider"] for k in eligible[t]} == set(ARMS)
        assert fallback[t] in eligible[t] and pools[fallback[t]]["provider"] == "ali_fc"
        for arm in ARMS:
            row = source[t]
            bank[t, arm] = Bill(
                D(row[arm + "_cny"]),
                float(r["routing_latency_s"]),
                float(row[arm + "_latency_s"]),
            )
            assert bank[t, arm].cost == D(r[arm + "_cost_cny"])
    assert len(bank) == 742 * 4
    streams = {}
    for folder, expected in ((SINGLE, base), (DOUBLE, doubled(data, SEED)[0])):
        plan = v5.read_json(folder / "arrival-plan.json")
        assert plan == expected
        arrivals = []
        for r in plan["requests"]:
            t = r["task"]
            assert source[t]["workload"] == r["workload"]
            domain = source[t]["cohort"] + "/" + r["workload"]
            arrivals.append(
                Arrival(
                    r["arrival_id"],
                    t,
                    r["relative_arrival_ms"],
                    r.get("occurrence", 1),
                    domain,
                    families[t],
                )
            )
        assert len({a.rid for a in arrivals}) == len(arrivals)
        assert all(
            a.decision_ns <= b.decision_ns for a, b in itertools.pairwise(arrivals)
        )
        streams[len(arrivals)] = arrivals
    assert set(streams) == {742, 1484}
    return streams, bank


def references(arrivals, bank):
    """Validate the archived selected outcomes, clocks, histories and probe flags."""
    paired = len(arrivals) == 1484
    root = DOUBLE if paired else RULES
    archive = root / "payback"
    rows = table(DOUBLE / "paired-requests.csv" if paired else SINGLE / "requests.csv")
    with (archive / "completions.jsonl").open() as f:
        done = {r["arrival_id"]: r for r in map(json.loads, f)}
    assert len(done) == len(arrivals)
    choices = {name: [] for name in ("oracle", "wabber_payback", *ARMS, "random")}
    with (archive / "decisions.jsonl").open() as f:
        for a, row, w, d in zip(
            arrivals,
            rows,
            table(archive / "requests.csv"),
            map(json.loads, f),
            strict=True,
        ):
            assert a.rid == row["arrival_id"] == w["arrival_id"] == d["request_id"]
            assert a.task == row["task"] == w["task"] and a.family == w["family"]
            assert a.decision_ns == d["decision_ns"]
            assert all(
                done[k]["available_ns"] < a.decision_ns for k in d["history_ids"]
            )
            for c in d["candidates"]:
                assert all(
                    done[k]["available_ns"] < a.decision_ns
                    and done[k]["provider"] == c["key"]
                    for k in c["cost_training_ids"]
                )
            p = w["selected_platform"]
            bill = bank[a.task, p]
            completion = done[a.rid]
            assert completion["provider"] == d["selected"] == w["selected_provider"]
            assert d["selected"].startswith(p + "__") and completion["success"]
            assert bill.cost == D(w["cost_cny"]) == D(completion["cost_cny"])
            assert (
                D(w["routing_model_cost_cny"]) == 0
                and w["routing_cost_complete"] == "True"
            )
            assert bill.route_s == float(w["routing_latency_s"])
            assert bill.exec_s == float(w["selected_measured_latency_s"])
            assert bill.available(a.decision_ns) == completion["available_ns"]
            explored = w["explored"] == "True"
            assert explored == d["exploration"]["explored"]
            if paired:
                assert (
                    a.occurrence == int(row["occurrence"])
                    and a.ms == row["relative_arrival_ms"]
                )
                assert (
                    row["payback_platform"] == p
                    and row["payback_explored"] == w["explored"]
                )
                assert bill.cost == D(row["payback_cny"])
            oracle = min(ARMS, key=lambda arm: bank[a.task, arm].cost)
            rand = row["random_platform" if paired else "random_provider"]
            assert bank[a.task, rand].cost == D(
                row["random_cny" if paired else "random_cost_cny"]
            )
            assert bank[a.task, oracle].cost == D(
                row["oracle_cny" if paired else "oracle_cost_cny"]
            )
            for name, series in choices.items():
                arm = {"oracle": oracle, "random": rand, "wabber_payback": p}.get(
                    name, name
                )
                reason = (
                    "archived_probe"
                    if name == "wabber_payback" and explored
                    else "reference"
                )
                series.append((Choice(arm, reason), bank[a.task, arm]))
    return choices


def score(name, arrivals, choices, oracle):
    rows = []
    cumulative = probe_loss = D(0)
    for i, (a, (choice, bill), (best, minimum)) in enumerate(
        zip(arrivals, choices, oracle, strict=True), 1
    ):
        gap = bill.cost - minimum.cost
        assert gap >= 0
        cumulative += bill.cost
        probe_loss += gap if choice.probe else 0
        rows.append(
            {
                "strategy": name,
                "index": i,
                "arrival_id": a.rid,
                "task": a.task,
                "occurrence": a.occurrence,
                "relative_arrival_ms": a.ms,
                "decision_ns": a.decision_ns,
                "available_ns": bill.available(a.decision_ns),
                "domain": a.domain,
                "bucket": choice.bucket,
                "observed": choice.observed,
                "epsilon": choice.epsilon,
                "incumbent": choice.incumbent,
                "platform": choice.arm,
                "reason": choice.reason,
                "probe": int(choice.probe),
                "actual_cny": bill.cost,
                "oracle_platform": best.arm,
                "oracle_cny": minimum.cost,
                "excess_cny": gap,
                "probe_spend_cny": bill.cost if choice.probe else D(0),
                "probe_excess_cny": gap if choice.probe else D(0),
                "cumulative_cost_cny": cumulative,
                "cumulative_probe_excess_cny": probe_loss,
            }
        )
    return rows


def summarize(rows):
    n = len(rows)
    cost = sum(r["actual_cny"] for r in rows)
    oracle = sum(r["oracle_cny"] for r in rows)
    probes = [r for r in rows if r["probe"]]
    cold = [r for r in probes if r["reason"] == "cold"]
    loss = sum((r["probe_excess_cny"] for r in probes), D(0))
    exploit = sum((r["excess_cny"] for r in rows if not r["probe"]), D(0))
    assert loss + exploit == cost - oracle
    return {
        "strategy": rows[0]["strategy"],
        "requests": n,
        "first_742_cny": sum(r["actual_cny"] for r in rows if r["occurrence"] == 1),
        "second_742_cny": sum(r["actual_cny"] for r in rows if r["occurrence"] == 2)
        if n == 1484
        else None,
        "first_half_742_cny": sum(r["actual_cny"] for r in rows[:742]),
        "second_half_742_cny": sum(r["actual_cny"] for r in rows[742:])
        if n == 1484
        else None,
        "total_1484_cny": cost if n == 1484 else None,
        "total_cny": cost,
        "oracle_cny": oracle,
        "overhead_vs_oracle_pct": 100 * (cost - oracle) / oracle,
        "probe_count_total": len(probes),
        "probe_count_first_half": sum(r["probe"] for r in rows[: n // 2]),
        "probe_count_second_half": sum(r["probe"] for r in rows[n // 2 :]),
        "probe_excess_cost_cny": loss,
        "probe_total_spend_cny": sum(r["actual_cny"] for r in probes),
        "exploit_excess_cost_cny": exploit,
        "oracle_hit_rate_pct": D(100) * sum(r["excess_cny"] == 0 for r in rows) / n,
        "cold_count": len(cold),
        "cold_second_half": sum(r["index"] > n // 2 for r in cold),
        "cold_excess_cny": sum(r["excess_cny"] for r in cold),
    }


def windows(rows, count):
    for i in range(count):
        start, stop = i * len(rows) // count, (i + 1) * len(rows) // count
        part = rows[start:stop]
        actual = sum(r["actual_cny"] for r in part)
        minimum = sum(r["oracle_cny"] for r in part)
        yield {
            "strategy": part[0]["strategy"],
            "windows": count,
            "window_id": i + 1,
            "start_idx": start + 1,
            "end_idx": stop,
            "total_cost_cny": actual,
            "oracle_cost_cny": minimum,
            "excess_cost_cny": actual - minimum,
            "excess_pct": 100 * (actual - minimum) / minimum,
            "probe_count": sum(r["probe"] for r in part),
            "cold_count": sum(r["reason"] == "cold" for r in part),
            "probe_spend_cny": sum(r["probe_spend_cny"] for r in part),
            "probe_excess_cny": sum(r["probe_excess_cny"] for r in part),
            "cumulative_cost_cny": part[-1]["cumulative_cost_cny"],
            "cumulative_probe_excess_cny": part[-1]["cumulative_probe_excess_cny"],
        }


def seed_metrics(rows):
    result = summarize(rows)
    for count in (8, 15):
        parts = list(windows(rows, count))
        for metric in ("probe_excess_cny", "probe_spend_cny"):
            result[f"{metric}_rises_{count}"] = sum(
                a[metric] < b[metric] for a, b in itertools.pairwise(parts)
            )
    return result


def aggregate(runs):
    result = {
        "strategy": runs[0]["strategy"],
        "requests": runs[0]["requests"],
        "seeds": len(runs),
    }
    for metric in (
        "total_cny",
        "overhead_vs_oracle_pct",
        "probe_count_total",
        "probe_excess_cost_cny",
        "probe_total_spend_cny",
        "exploit_excess_cost_cny",
        "oracle_hit_rate_pct",
    ):
        values = [D(r[metric]) for r in runs]
        for label, fn in (
            ("mean", statistics.mean),
            ("std", statistics.stdev),
            ("min", min),
            ("max", max),
        ):
            result[f"{metric}_{label}"] = fn(values)
    for count in (8, 15):
        for metric in ("probe_excess_cny", "probe_spend_cny"):
            result[f"{metric}_nonmonotone_seeds_{count}"] = sum(
                r[f"{metric}_rises_{count}"] > 0 for r in runs
            )
    result["seed9_total_cny"] = runs[SEED]["total_cny"]
    result["seed9_cost_rank_ascending"] = 1 + sum(
        r["total_cny"] < runs[SEED]["total_cny"] for r in runs
    )
    return result


def evaluate(arrivals, bank):
    n = len(arrivals)
    summary, multiseed, all_runs = [], [], []
    print(f"Auditing {n} archived arrivals", flush=True)
    refs = references(arrivals, bank)
    details, trajectory = [], []
    expected = {
        r["strategy"]: D(r["total_cny"])
        for r in table((DOUBLE if n == 1484 else SINGLE) / "comparison.csv")
    }
    expected["wabber_payback"] = next(
        D(r["total_cny"])
        for r in table((DOUBLE if n == 1484 else RULES) / "comparison.csv")
        if r["strategy"] == "payback"
    )

    def record(rows):
        details.extend(rows)
        summary.append(summarize(rows))
        for count in (8, 15):
            trajectory.extend(windows(rows, count))

    for name, choices in refs.items():
        record(score(name, arrivals, choices, refs["oracle"]))
        assert summary[-1]["total_cny"] == expected[name]
    for policy in POLICIES:
        runs = []
        for seed in SEEDS:
            choices = replay(arrivals, lambda t, p: bank[t, p], policy, seed)
            rows = score(policy.name, arrivals, choices, refs["oracle"])
            runs.append(dict(seed=seed, **seed_metrics(rows)))
            if seed == SEED:
                record(rows)
        multiseed.append(aggregate(runs))
        all_runs.extend(runs)
    write(f"summary_{n}.csv", summary)
    write(f"window_trajectory_{n}.csv", trajectory)
    write(f"per_request_{n}.csv", details)
    return summary, multiseed, all_runs


def main():
    if not __debug__:
        raise RuntimeError("Audit requires Python assertions")
    OUT.mkdir(exist_ok=True)
    previous_tempdir = tempfile.tempdir
    try:
        tempfile.tempdir = str(OUT)
        streams, bank = load()
    finally:
        tempfile.tempdir = previous_tempdir
    summaries, multiseed, all_runs = {}, [], []
    for n, arrivals in streams.items():
        summaries[n], stats, runs = evaluate(arrivals, bank)
        multiseed.extend(stats)
        all_runs.extend(runs)
    write("multiseed_summary.csv", multiseed)
    write("multiseed_runs.csv", all_runs)
    files = [
        SINGLE / "merged-measurements.csv",
        SINGLE / "requests.csv",
        DOUBLE / "paired-requests.csv",
        *(folder / "arrival-plan.json" for folder in (SINGLE, DOUBLE)),
        *(folder / "comparison.csv" for folder in (SINGLE, DOUBLE, RULES)),
        *(
            folder / "payback" / name
            for folder in (DOUBLE, RULES)
            for name in ("requests.csv", "completions.jsonl", "decisions.jsonl")
        ),
    ]
    result = {
        "seed": SEED,
        "seeds": list(SEEDS),
        "arms": ARMS,
        "all_four_eligible": True,
        "fallback": "ali_fc",
        "domain_count": len({a.domain for a in streams[742]}),
        "family_count": len({a.family for a in streams[742]}),
        "policies": [asdict(p) for p in POLICIES],
        "summary": summaries,
        "multiseed": multiseed,
        "sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
