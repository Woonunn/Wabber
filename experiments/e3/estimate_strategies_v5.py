"""Offline paired pricing ablations on the sealed v5 streams. No remote model calls."""

import argparse
import csv
import heapq
import json
import math
import multiprocessing as mp
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

from atsuite.provider_model.analytical import calibration, price_profile
from atsuite.provider_model.observation import execution_context
from atsuite.routing.exploration import Exploration
from atsuite.workload.descriptor import (
    arrival_family,
    compatibility_key,
    resource_distance,
)
from atsuite.workload.profile import extract_profile
from experiments.e3 import replay_combined_v5 as v5
from experiments.e3.replay_doubled_v5 import doubled
from experiments.e3.test_exploration_rules_v5 import OUTPUT as SINGLE

DOUBLE = v5.ROOT / "results/e3-doubled-1484-v5"
OUT = v5.ROOT / "results/e3-price-strategies-v5"
WINDOW = 3600 * 10**9


def prepare():
    """Precompute unit prices per *possible* profile; only selected rows are revealed."""
    data = v5.inputs()
    base, contexts, outcomes, pools, eligible, defaults, fx = data
    assert base == v5.read_json(v5.OUT / "arrival-plan.json")
    assert doubled(data)[0] == v5.read_json(DOUBLE / "arrival-plan.json")
    matrix = v5.OUT / "merged-measurements.csv"
    assert (
        v5.digest(matrix)
        == v5.read_json(v5.OUT / "input-seal.json")[str(matrix.relative_to(v5.ROOT))]
    )
    delays = {
        r["task"]: float(r["routing_latency_s"])
        for r in v5.table(v5.OUT / "requests.csv")
    }
    tasks = {}
    # No shared reference profiles in this experiment. No time multiplier is fitted.
    fits = {k: calibration(p["billing"], []) for k, p in pools.items()}
    for t, d in contexts.items():
        keys = [k for k in pools if k in eligible[t]]
        assert len(keys) == 4 and defaults[t].startswith("ali_fc__")
        ctx = {
            k: d[k]
            for k in ("input_bytes", "file_count", "unknown_file_sizes", "hints")
        }
        row = {
            "family": arrival_family(d),
            "group": compatibility_key(d),
            "model": d["model"]["name"],
            "scale": ctx,
            "prompt": d["prompt"],
            "keys": keys,
            "default": defaults[t],
            "arms": {},
        }
        for key in keys:
            out = outcomes[t, key]
            trace = v5.trace_feedback(out)
            trace.update(
                request_id=t, arrival_ns=0, completed_ns=round(out["latency_s"] * 1e9)
            )
            profile = extract_profile(trace)
            assert profile["status"] == "success" and not profile.get("reference_id")
            profile["execution_pool"] = execution_context(pools[key])
            prices = {}
            for target, p in pools.items():
                bill = price_profile(profile, p, p["billing"], fits[target])
                prices[target] = (
                    None
                    if bill["missing"]
                    else bill["total"] * fx["rates"][p["billing"]["currency"]]
                )
            row["arms"][key] = {
                "cost": float(out["cost"]),
                "delay": max(1, round(1e9 * (delays[t] + out["latency_s"]))),
                "prices": prices,
            }
        tasks[t] = row
    return tasks


def weighted(values):
    weights = [1 / i**2 for i in range(1, len(values) + 1)]
    return sum(x * w for x, w in zip(values, weights)) / sum(weights)


def estimate(rule, history, formula, score, n, correction):
    """Return both amount and history fraction. No missing price is ever zero-filled."""
    if rule == "no_formula":
        return history, 1.0
    if history is None:
        return formula, 0.0
    if formula is None:
        return history, 1.0
    if rule == "residual":
        if correction is not None:
            return max(0.0, formula + correction), None
        return formula, 0.0
    if rule == "history":
        weight = 1.0
    elif rule == "formula":
        weight = 0.0
    elif rule.startswith("gate"):
        weight = float(score is None or score >= float(rule[4:]))
    elif rule == "blend":
        weight = 1.0 if score is None else score * min(1, n / 3)
    elif rule == "low_half":
        weight = 0.5 if score is not None and score < 0.1 else 1.0
    elif rule == "half":
        weight = 0.5
    else:
        raise ValueError(rule)
    return weight * history + (1 - weight) * formula, weight


RULES = (
    "history",
    "formula",
    "gate0.1",
    "gate0.3",
    "gate0.5",
    "blend",
    "half",
    "residual",
    "no_formula",
    "low_half",
)


def load_plan(size):
    from experiments.exp1.runner.arrival_scheduler import ms_ns

    root = SINGLE if size == 742 else DOUBLE
    requests = v5.read_json((v5.OUT if size == 742 else DOUBLE) / "arrival-plan.json")[
        "requests"
    ]
    steps = []
    with (root / "payback/decisions.jsonl").open() as stream:
        for r, a in zip(requests, map(json.loads, stream), strict=True):
            assert a["request_id"] == r["arrival_id"]
            assert a["decision_ns"] == 10**9 + ms_ns(r["relative_arrival_ms"])
            retrieval = a["retrieval"]
            assert not retrieval["error"]
            score = {j["id"]: j["utility"] for j in retrieval["candidates"]}
            # A solitary candidate skips native reranking; zero is a placeholder.
            ranks = [
                (k, score[k] if len(score) > 1 else None)
                for k in retrieval.get("context_neighbors", [])
            ]
            arms = [c for c in a["candidates"] if not c["flags"]]
            assert len(arms) == 4 and all(
                (a["objective_latency"] or 0) < 900 for a in arms
            )
            assert all(
                not c["cost_confidence"]["reliable"]
                for c in arms
                if c["cost_basis"] == "analytical"
            )
            steps.append(
                {
                    "t": r["task"],
                    "rid": r["arrival_id"],
                    "now": a["decision_ns"],
                    "repeat": r.get("occurrence", 1),
                    "ranks": ranks,
                    "arms": arms,
                    "selected": a["selected"],
                    "probe": a["exploration"]["explored"],
                    "profiles": a["history_ids"],
                }
            )
    assert len(steps) == size
    return steps


def prices(task, ranked, seen, tasks, nearby):
    """Match ProviderModel context filtering, count rule and mean tariff over joint profiles."""
    profiles = []
    samples = defaultdict(list)
    for rid, score in ranked:
        if rid not in seen:
            continue
        past = seen[rid]
        t = past["t"]
        assert task["group"] == tasks[t]["group"]
        close = t in nearby
        if close:
            profiles.append(past)
        if task["model"] == tasks[t]["model"]:
            samples[past["key"]].append((past, score, close))
    estimates = {}
    for key in task["keys"]:
        src = samples[key]
        chosen = [p for p in src if p[2]] or src
        chosen = chosen[: min(20, max(3, math.ceil(math.sqrt(len(chosen)))))]
        amounts = [p["cost"] for p, _, _ in chosen]
        errors = [p["error"] for p, _, _ in chosen if p["error"] is not None]
        predicted = [p["prices"][key] for p in profiles]
        formula = (
            sum(predicted) / len(predicted)
            if predicted and None not in predicted
            else None
        )
        estimates[key] = (
            weighted(amounts) if amounts else None,
            formula,
            chosen[0][1] if chosen else None,
            len(chosen),
            weighted(errors) if len(errors) >= 3 else None,
        )
    return estimates


def check_row(step, current, seen, nearby):
    for c in step["arms"]:
        h, f, _, n, _ = current[c["key"]]
        estimate0 = h if n else f
        old = c["objective_cost"]
        if not (
            old == estimate0
            or old is not None
            and estimate0 is not None
            and math.isclose(old, estimate0, rel_tol=1e-8, abs_tol=1e-12)
        ):
            raise AssertionError(
                (
                    step["rid"],
                    c["key"],
                    old,
                    estimate0,
                    h,
                    f,
                    c["cost_basis"],
                    step["profiles"],
                )
            )
        assert len(c["cost_training_ids"]) == n
    assert [rid for rid, _ in step["ranks"] if seen[rid]["t"] in nearby] == step[
        "profiles"
    ]


def reveal(t, key, task, now, formula):
    bill = task["arms"][key]
    return {
        "t": t,
        "key": key,
        "cost": bill["cost"],
        "prices": bill["prices"],
        "arrival": now,
        "completed": now + bill["delay"],
        "error": None if formula is None else bill["cost"] - formula,
    }


def neighbors(tasks):
    return {
        t: {
            u
            for u, b in tasks.items()
            if a["group"] == b["group"]
            and resource_distance(a["scale"], b["scale"]) <= 0.5
        }
        for t, a in tasks.items()
    }


def choose(
    policy,
    step,
    task,
    costs,
    current,
    history,
    active,
    visits,
    nearby,
    tasks,
    allow_all=False,
):
    """v5 cost-only specialization. Preserve eligibility, RNG and exploration across estimators."""
    now = step["now"]
    cutoff = now - WINDOW
    family = task["family"]
    offers = []
    for key, amount in costs.items():
        done = [
            p
            for p in history[key]
            if p["completed"] >= cutoff and tasks[p["t"]]["group"] == task["group"]
        ]
        charges = [r["cost"] for r in done if tasks[r["t"]]["family"] == family]
        n = sum(p["t"] in nearby for p in done)
        pending = sum(
            p["key"] == key
            and tasks[p["t"]]["group"] == task["group"]
            and (not done or p["t"] in nearby)
            for _, _, p in active
        )
        assert sum(p["key"] == key for _, _, p in active) < 64
        evidence = {
            "attempts": n,
            "successes": n,
            "pending_feedback": pending,
            "first_probe": {
                "previous_visits": visits,
                "fallback": key == task["default"],
                "observed_cost": median(charges) if charges else None,
                "currency": "CNY",
            },
        }
        offers.append(
            {
                "key": key,
                "objective_cost": amount,
                "currency": "CNY",
                "objective_latency": None,
                "cost": {
                    "basis": "predicted"
                    if current[key][0] is not None
                    else "analytical"
                },
                "evidence": evidence,
                "flags": [],
                "reserved_cost": 0,
                "execution_bounds": {"timeout_s": 900},
            }
        )
    # All analytical-only candidates in this archive lack shared timing calibration.
    # Keep their prices for exploration but not exploitation, just as in the original.
    priced = [o for o in offers if o["objective_cost"] is not None]
    ranked = [o for o in priced if allow_all or current[o["key"]][0] is not None]
    fallback = next(o for o in offers if o["key"] == task["default"])
    best = min(ranked, key=lambda o: (o["objective_cost"], o["key"]), default=fallback)
    args = {"cost_weight": 1, "latency_weight": 0}
    if not priced and policy.opportunities(offers, None, **args):
        best = None
    chosen, draw = policy.choose(step["rid"], None, offers, best, None, **args)
    return chosen["key"], draw["explored"]


def simulate(
    steps,
    tasks,
    near,
    rule,
    seed,
    *,
    fixed=False,
    verify=False,
    lexical=None,
    allow_all=False,
):
    policy = Exploration(
        {
            "strategy": "contextual",
            "epsilon": 0.35,
            "seed": seed,
            "min_samples": 3,
            "window_s": 3600,
            "epoch_ns": 0,
            "optimism": 1.0,
            "first_probe_payback": True,
        }
    )
    seen, active = {}, []
    history, groups, visits = defaultdict(list), defaultdict(list), defaultdict(list)
    rows = []
    for s in steps:
        rid, t, now = s["rid"], s["t"], s["now"]
        task = tasks[t]
        while active and active[0][0] < now:
            _, prev, p = heapq.heappop(active)
            seen[prev] = p
            history[p["key"]].append(p)
            groups[tasks[p["t"]]["group"]].append(prev)
        if lexical is None:
            ranks = s["ranks"]
        else:
            scores = lexical[t]
            ranks = sorted(
                ((k, scores[seen[k]["t"]]) for k in reversed(groups[task["group"]])),
                key=lambda pair: -pair[1],
            )[:20]
            if len(ranks) == 1:
                ranks = [(ranks[0][0], None)]
        current = prices(task, ranks, seen, tasks, near[t])
        if verify:
            assert task["keys"] == [a["key"] for a in s["arms"]]
            check_row(s, current, seen, near[t])
        freq = sum(start >= now - WINDOW for start in visits[task["family"]])
        costs = {k: estimate(rule, *v)[0] for k, v in current.items()}
        key, probe = choose(
            policy,
            s,
            task,
            costs,
            current,
            history,
            active,
            freq,
            near[t],
            tasks,
            allow_all,
        )
        if verify:
            assert (key, probe) == (s["selected"], s["probe"]), (
                rid,
                key,
                probe,
                s["selected"],
                s["probe"],
            )
        action = s["selected"] if fixed else key
        observation = reveal(t, action, task, now, current[action][1])
        heapq.heappush(active, (observation["completed"] + 1, rid, observation))
        visits[task["family"]].append(now)
        # Score all counterfactual labels after deciding. Only action was queued.
        actual = {k: v["cost"] for k, v in task["arms"].items()}
        oracle = min(actual.values())
        paired = [
            k for k, (h, f, *_) in current.items() if h is not None and f is not None
        ]
        low = [k for k in paired if current[k][2] is not None and current[k][2] < 0.1]
        priced = [k for k in costs if costs[k] is not None]
        scored = [score for j, score in ranks if score is not None and j in seen]
        rows.append(
            {
                "weak": int(bool(scored) and max(scored) < 0.1),
                "request": rid,
                "task": t,
                "occurrence": s["repeat"],
                "platform": key.split("__")[0],
                "cost": actual[key],
                "oracle": oracle,
                "probe": int(probe),
                "hit": int(actual[key] == oracle),
                "excess": actual[key] - oracle,
                "priced": len(priced),
                "pairs": len(paired),
                "low": len(low),
                "abs_err": sum(abs(costs[k] - actual[k]) for k in priced),
                "denom": sum(actual[k] for k in priced),
                "pair_err": sum(abs(costs[k] - actual[k]) for k in paired),
                "pair_den": sum(actual[k] for k in paired),
                "low_err": sum(abs(costs[k] - actual[k]) for k in low),
                "low_den": sum(actual[k] for k in low),
                "pair_abs_bias": sum(costs[k] - actual[k] for k in paired),
                "hist_only": sum(
                    h is not None and f is None for h, f, *_ in current.values()
                ),
                "form_only": sum(
                    f is not None and h is None for h, f, *_ in current.values()
                ),
                "residual_n": sum(current[k][-1] is not None for k in paired),
            }
        )
    return rows


def lexical_scores(tasks):
    """Independent sensitivity check. Only the two input texts enter a pair's score."""
    vectors = {}
    for t, row in tasks.items():
        v = Counter(re.findall(r"\w+", row["prompt"].lower()))
        length = math.sqrt(sum(x * x for x in v.values())) or 1
        vectors[t] = {k: n / length for k, n in v.items()}
    return {
        t: {
            u: min(1.0, sum(n * v.get(k, 0.0) for k, n in w.items()))
            for u, v in vectors.items()
            if tasks[t]["group"] == tasks[u]["group"]
        }
        for t, w in vectors.items()
    }


def shuffled(plan, seed):
    order = sorted(s["t"] for s in plan)
    random.Random(seed).shuffle(order)
    visits = Counter()
    steps = []
    for i, (s, t) in enumerate(zip(plan, order)):
        visits[t] += 1
        steps.append(
            {
                "t": t,
                "now": s["now"],
                "rid": f"arrival-{i + 1:04d}",
                "repeat": visits[t],
            }
        )
    return steps


def summarize(rows):
    def total(k):
        return sum(r[k] for r in rows)

    return {
        "total_cny": total("cost"),
        "oracle_cny": total("oracle"),
        "first_cny": sum(r["cost"] for r in rows if r["occurrence"] == 1),
        "hit_pct": 100 * total("hit") / len(rows),
        "probes": total("probe"),
        "probe_excess": sum(r["excess"] for r in rows if r["probe"]),
        "priced": total("priced"),
        "wape_pct": 100 * total("abs_err") / total("denom"),
        "paired": total("pairs"),
        "paired_wape_pct": 100 * total("pair_err") / total("pair_den"),
        "paired_mae": total("pair_err") / total("pairs"),
        "paired_bias": total("pair_abs_bias") / total("pairs"),
        "low": total("low"),
        "low_wape_pct": 100 * total("low_err") / total("low_den")
        if total("low_den")
        else None,
        "weak_requests": total("weak"),
        "weak_cost": sum(r["cost"] for r in rows if r["weak"]),
        "hist_only": total("hist_only"),
        "form_only": total("form_only"),
        "residual_n": total("residual_n"),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def batch(job):
    mode, size, seed = job
    plan = plans[size]
    local = mode == "local"
    if local:
        plan = shuffled(plan, seed)
    result = []
    for rule in RULES:
        rows = simulate(
            plan,
            bank,
            close,
            rule,
            seed,
            fixed=mode == "paired",
            lexical=scores if local else None,
            verify=mode == "paired" and rule == "history",
            allow_all=mode == "open",
        )
        result.append(
            dict(mode=mode, size=size, seed=seed, rule=rule, **summarize(rows))
        )
        if seed == 9 and mode in ("paired", "replay"):
            write_csv(folder / f"{mode}_{size}_{rule}.csv", rows)
    print(
        mode, size, seed, " ".join(f"{r['total_cny']:.4f}" for r in result), flush=True
    )
    return result


def audit_estimates(steps, tasks, near):
    """Expose paired estimates only for the actual archived pre-decision states."""
    seen = {}
    for s in steps:
        t = s["t"]
        task = tasks[t]
        assert all(seen[rid]["completed"] + 1 < s["now"] for rid, _ in s["ranks"])
        current = prices(task, s["ranks"], seen, tasks, near[t])
        check_row(s, current, seen, near[t])
        chosen = s["selected"]
        seen[s["rid"]] = reveal(t, chosen, task, s["now"], current[chosen][1])
        for key, (h, f, score, n, correction) in current.items():
            yield {
                "request": s["rid"],
                "task": t,
                "platform": key.split("__")[0],
                "actual": task["arms"][key]["cost"],
                "history": h,
                "formula": f,
                "top_score": score,
                "history_n": n,
                "residual_correction": correction,
                "selected": int(chosen == key),
            }


def summary(runs):
    """Compare costs to the original rule with matched exploration draws."""
    lookup = {
        (r["mode"], int(r["size"]), int(r["seed"]), r["rule"]): float(r["total_cny"])
        for r in runs
    }
    assert len(lookup) == len(runs)
    for n in (742, 1484):
        for rule in RULES:
            rows = [r for r in runs if int(r["size"]) == n and r["rule"] == rule]
            paired = next(r for r in rows if r["mode"] == "paired")
            result = {
                "size": n,
                "rule": rule,
                "paired_wape_pct": paired["paired_wape_pct"],
                "low_wape_pct": paired["low_wape_pct"],
                "archive_replay_cny": lookup["replay", n, 9, rule],
            }
            for mode in ("replay", "local"):
                part = [r for r in rows if r["mode"] == mode]
                if not part:
                    continue
                vals = [float(r["total_cny"]) for r in part]
                changes = [
                    v - lookup[mode, n, int(r["seed"]), "history"]
                    for r, v in zip(part, vals, strict=True)
                ]
                result.update(
                    {
                        mode + "_" + k: v
                        for k, v in {
                            "runs": len(vals),
                            "mean_cny": mean(vals),
                            "sd": stdev(vals) if len(vals) > 1 else None,
                            "mean_delta_cny": mean(changes),
                            "lower": sum(x < -1e-9 for x in changes),
                            "higher": sum(x > 1e-9 for x in changes),
                            "mean_probes": mean(float(r["probes"]) for r in part),
                            "mean_hit_pct": mean(float(r["hit_pct"]) for r in part),
                        }.items()
                    }
                )
            yield result


def experiment(tasks, output, workers, repeats):
    global plans, bank, close, scores, folder
    folder = output
    folder.mkdir(exist_ok=False, parents=True)
    plans = {n: load_plan(n) for n in (742, 1484)}
    bank = tasks
    close = neighbors(bank)
    scores = lexical_scores(bank)
    assert all(not t["scale"]["unknown_file_sizes"] for t in bank.values())
    assert all(
        len({v["model"] for v in bank.values() if v["group"] == t["group"]}) == 1
        for t in bank.values()
    )
    jobs = [(mode, size, 9) for mode in ("paired", "replay", "open") for size in plans]
    jobs.extend(("replay", n, s) for s in range(repeats) if s != 9 for n in plans)
    jobs.extend(("local", n, s) for s in range(repeats) for n in plans)
    # Fork shares the read-only evidence and precomputed price tables.
    with mp.get_context("fork").Pool(workers) as pool:
        runs = [row for group in pool.imap(batch, jobs) for row in group]
    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "summary.csv", list(summary(runs)))
    for n, steps in plans.items():
        write_csv(
            folder / f"estimates_{n}.csv", list(audit_estimates(steps, bank, close))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    experiment(prepare(), args.output, args.workers, args.repeats)
