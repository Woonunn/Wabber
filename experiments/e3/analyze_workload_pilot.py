"""Describe local overlap in the pilot's log coordinates, retaining Scientific's two bands."""

import csv
import itertools
import json
import math
import shutil
from pathlib import Path

import numpy as np

from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.workload_pilot import OUTPUT, ROOT, read_json, report
from atsuite.tracing.storage import read_text


def positive_points(rows: list[dict]) -> np.ndarray:
    """Return measured log10(D,S) points; zero and partial observations stay outside distances."""
    return np.asarray([
        [math.log10(float(r["D_llm_s"])), math.log10(float(r["S_total_MiB"]))]
        for r in rows if r.get("D_complete", True)
        and float(r["D_llm_s"]) > 0 and float(r["S_total_MiB"]) > 0
    ], dtype=float).reshape(-1, 2)


def agent_timing(events: list[dict]) -> dict:
    """Include terminal model errors once, without double-counting successful decision retries."""
    groups, current = [], []
    for event in events:
        if event["kind"] == "llm_start":
            if current:
                groups.append(current)
            current = [event]
        elif event["kind"] in {"llm", "llm_error"} and current:
            current.append(event)
    if current:
        groups.append(current)
    successful, terminal, complete = 0., 0., True
    for group in groups:
        successes = [e for e in group if e["kind"] == "llm"]
        if successes:
            if len(successes) != 1:
                raise ValueError("Each model decision must have at most one successful response")
            successful += successes[0]["duration_s"]
        elif group[-1]["kind"] == "llm_error" and group[-1].get("retry_delay_s") is None:
            elapsed = (group[-1]["monotonic_ns"] - group[0]["monotonic_ns"]) / 1e9
            if elapsed < 0:
                raise ValueError("Model error timestamp precedes request start")
            terminal += elapsed
        else:
            complete = False
    return {"D_llm_s": successful + terminal, "D_successful_decisions_s": successful,
            "D_terminal_errors_s": terminal, "D_complete": complete,
            "D_source": "successful decision elapsed time plus measured terminal-error start/end intervals"}


def measured_row(path: Path) -> dict:
    """Distinguish a failed answer from missing model timing."""
    row = read_json(path)
    events = [json.loads(line) for line in read_text(path.parent / "trace/events.jsonl").splitlines()]
    errors = [e for e in events if e["kind"] == "llm_error"]
    length_errors = sum(any(c.get("finish_reason") == "length" for c in (e.get("response") or {}).get("choices", []))
                        for e in errors)
    return {**row, "agent_output_complete": row["status"] in {"complete", "failed"},
            "model_error_events": len(errors), "output_limit_errors": length_errors, **agent_timing(events)}


def pair_separation(left: list[dict], right: list[dict], factor: float = 2) -> dict:
    """Count empirical neighbors within a stated multiplicative tolerance on both axes."""
    if factor <= 1:
        raise ValueError("Overlap tolerance must exceed one")
    a, b = positive_points(left), positive_points(right)
    result = {"factor_each_axis": factor, "left_points": len(a), "right_points": len(b)}
    if not len(a) or not len(b):
        return {**result, "measurable": False}
    difference = np.abs(a[:, None, :] - b[None, :, :])
    nearby = (difference <= math.log10(factor)).all(axis=2)
    return {**result, "measurable": True,
            "left_points_with_neighbor": int(nearby.any(axis=1).sum()),
            "right_points_with_neighbor": int(nearby.any(axis=0).sum()),
            "left_fraction_with_neighbor": float(nearby.any(axis=1).mean()),
            "right_fraction_with_neighbor": float(nearby.any(axis=0).mean()),
            "minimum_log10_euclidean_distance": float(np.linalg.norm(difference, axis=2).min())}


def distribution(rows: list[dict]) -> dict:
    """Describe full ranges and central 80% spans without dropping business failures."""
    points = positive_points(rows)
    summary = {"selected": len(rows), "measured_positive_complete": len(points),
               "zero_S": sum(float(r["S_total_MiB"]) == 0 for r in rows),
               "incomplete": sum(not r.get("D_complete", True) for r in rows),
               "business_successes": sum(r.get("business_success", False) for r in rows),
               "agent_output_complete": sum(r.get("agent_output_complete", True) for r in rows),
               "requests_with_model_errors": sum(r.get("model_error_events", 0) > 0 for r in rows),
               "requests_with_output_limit_errors": sum(r.get("output_limit_errors", 0) > 0 for r in rows)}
    if len(points):
        for i, axis in enumerate(("D_llm_s", "S_total_MiB")):
            q = np.quantile(points[:, i], [0, .1, .5, .9, 1])
            summary[axis] = dict(zip(("min", "p10", "geometric_median", "p90", "max"), map(float, 10**q)))
            summary[axis].update(log10_full_width=float(q[4] - q[0]),
                                 log10_central80_width=float(q[3] - q[1]))
    return summary


def include_preexecution_recovery(rows: list[dict]) -> list[dict]:
    """Include all observed agent time from both attempts; never replace a business failure."""
    selected = []
    for original in rows:
        path = OUTPUT / "user-api-recovery/capture" / original["task"] / "result.json"
        if not path.exists():
            selected.append({**original, "recovery_attempts": 0})
            continue
        if original["tool_calls"] != 0 or (original.get("error") or {}).get("type") not in {"JSONDecodeError", "KeyError"}:
            raise ValueError("Recovery is limited to the predeclared simulator failures before backend execution")
        recovered = measured_row(path)
        if recovered["plan_sha256"] != original["plan_sha256"]:
            raise ValueError("Recovery changed the experiment inputs or model configuration")
        combined = {**recovered, "recovery_attempts": 1, "first_attempt_error": original["error"]}
        for field in ("D_llm_s", "D_user_s", "S_read_bytes", "S_write_bytes", "S_total_bytes", "S_total_MiB",
                      "tool_calls", "tool_errors", "llm_calls", "user_llm_calls"):
            combined[field] = original[field] + recovered[field]
        combined["D_complete"] = original.get("D_complete", True) and recovered["D_complete"]
        for field in ("D_successful_decisions_s", "D_terminal_errors_s", "model_error_events", "output_limit_errors"):
            combined[field] = original.get(field, 0) + recovered.get(field, 0)
        combined["usage"] = {k: original["usage"][k] + recovered["usage"][k] for k in original["usage"]}
        selected.append(combined)
    return selected


def comparison_figure(groups: dict[str, list[dict]], destination: Path) -> None:
    """Plot all positive measured points and disclose failed outcomes and recovery attempts."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"ScientificComputation": "#8db8f2", "Retail": "#159b73", "PaperSearch": "#d78920"}
    for name, rows in groups.items():
        points = [r for r in rows if r.get("D_complete", True) and float(r["S_total_MiB"]) > 0
                  and float(r["D_llm_s"]) > 0]
        ax.scatter([float(r["D_llm_s"]) for r in points], [float(r["S_total_MiB"]) for r in points],
                   s=42, c=colors[name], alpha=.8, edgecolors="#444444", linewidths=.4,
                   label=f"{name} ({len(points)})")
        failures = [r for r in points if not r.get("business_success", True)]
        ax.scatter([float(r["D_llm_s"]) for r in failures], [float(r["S_total_MiB"]) for r in failures],
                   s=55, c="#333333", marker="x", linewidths=1)
        recovered = [r for r in points if r.get("recovery_attempts")]
        ax.scatter([float(r["D_llm_s"]) for r in recovered], [float(r["S_total_MiB"]) for r in recovered],
                   s=100, facecolors="none", edgecolors=colors[name], linewidths=1.2)
    ax.set(xscale="log", yscale="log", xlabel="D: total agent LLM time across recorded attempts (s)",
           ylabel="S: logical state reads + writes (MiB)")
    ax.grid(which="major", linestyle=":", alpha=.4)
    ax.legend(loc="upper right")
    ax.set_title("Eight tasks per candidate; all 71 Scientific requests retained")
    fig.text(.5, .005, "Cross: incomplete answer or failed evidence/DB check. Ring: pre-tool user-API recovery.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .025, 1, 1))
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(destination / f"state_vs_llm.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate the figure and quantitative comparison after all predeclared attempts exist."""
    plan = read_json(OUTPUT / "plan.json")
    paths = [OUTPUT / "capture" / t["id"] / "result.json" for t in plan["tasks"]]
    if not all(p.is_file() for p in paths):
        raise ValueError("Do not publish a final comparison before every selected attempt has a result")
    report()
    for suffix in ("png", "pdf", "svg"):
        shutil.copyfile(OUTPUT / f"state_vs_llm.{suffix}", OUTPUT / f"state_vs_llm_first_attempt.{suffix}")
    first_attempts = [measured_row(p) for p in paths]
    rows = include_preexecution_recovery(first_attempts)
    baseline_path = ROOT / "figure/e3/state-vs-llm/requests.csv"
    with baseline_path.open() as stream:
        baseline = [{**r, "business_success": r["original_business_success"] == "True"}
                    for r in csv.DictReader(stream) if r["workload"] == "ScientificComputation"]
    groups = {"ScientificComputation": baseline,
              **{w: [r for r in rows if r["workload"] == w] for w in ("Retail", "PaperSearch")}}
    scientific_bands = {
        "Scientific_S_lt_1MiB": [r for r in baseline if float(r["S_total_MiB"]) < 1],
        "Scientific_S_ge_1MiB": [r for r in baseline if float(r["S_total_MiB"]) >= 1],
    }
    result = {
        "groups": {name: distribution(values) for name, values in groups.items()},
        "first_attempt_groups": {name: distribution([r for r in first_attempts if r["workload"] == name])
                                 for name in ("Retail", "PaperSearch")},
        "recovered_ids": [r["task"] for r in rows if r.get("recovery_attempts")],
        "recovery_accounting": "All recorded agent D and S from both attempts are summed; initial failures retained. "
        "Recovery selection frozen as user API failures before backend execution, not business outcomes.",
        "D_error_accounting": "The capture's successful-decision durations already include their retries. "
        "If all retries fail, add the measured interval from llm_start to final llm_error; do not count it twice. "
        "A failed answer can still have complete timing. Pending calls are excluded from distance metrics.",
        "scientific_bands": {name: distribution(values) for name, values in scientific_bands.items()},
        "pairs": {a + "__" + b: pair_separation(groups[a], groups[b])
                  for a, b in itertools.combinations(groups, 2)},
        "overlap_sensitivity": {str(factor): {
            a + "__" + b: pair_separation(groups[a], groups[b], factor)
            for a, b in itertools.combinations(groups, 2)} for factor in (1.5, 2, 3)},
        "success_only_pairs": {a + "__" + b: pair_separation(
            [r for r in groups[a] if r["business_success"]], [r for r in groups[b] if r["business_success"]])
            for a, b in itertools.combinations(groups, 2)},
        "candidate_no_model_error_pairs": {a + "__" + b: pair_separation(
            [r for r in groups[a] if not r.get("model_error_events", 0)],
            [r for r in groups[b] if not r.get("model_error_events", 0)])
            for a, b in itertools.combinations(groups, 2)},
        "scientific_band_pairs": {a + "__" + b: pair_separation(scientific_bands[a], groups[b])
                                  for a in scientific_bands for b in ("Retail", "PaperSearch")},
        "definition": "Empirical overlap: a counterpart exists within factor 2 on D and S simultaneously; "
        "descriptive threshold, not a significance test. All complete business failures retained in primary results.",
        "limits": ["Eight requests per candidate and one attempt per task cannot establish population separation.",
                   "The 71 Scientific points are historic; model alias equality does not establish backend snapshot equality.",
                   "Retail final DB validation does not certify all dialogue policy requirements.",
                   "Paper validation checks evidence provenance, not the correctness of scientific conclusions.",
                   "S is logical snapshot demand, not physical network traffic or hardware memory bandwidth."]}
    write(OUTPUT / "separation.json", result)
    write(OUTPUT / "comparison-requests.json", rows)
    shutil.copyfile(OUTPUT / "requests.csv", OUTPUT / "requests_first_attempt.csv")
    shutil.copyfile(OUTPUT / "summary.json", OUTPUT / "summary_first_attempt.json")
    write(OUTPUT / "summary.json", {"groups": result["groups"], "pairs": result["pairs"],
          "first_attempt_groups": result["first_attempt_groups"], "recovered_ids": result["recovered_ids"],
          "recovery_accounting": result["recovery_accounting"], "limits": result["limits"]})
    with (OUTPUT / "requests.csv").open("w") as stream:
        fields = ["task", "workload", "D_llm_s", "S_total_MiB", "S_read_bytes", "S_write_bytes",
                  "D_user_s", "D_complete", "business_success", "recovery_attempts", "tool_calls", "llm_calls",
                  "model_error_events", "output_limit_errors", "D_terminal_errors_s", "measurement_origin"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name, points in groups.items():
            for row in points:
                writer.writerow({**row, "measurement_origin": "historic_scientific" if name == "ScientificComputation"
                                 else "pilot_including_disclosed_user_api_recovery"})
    comparison_figure(groups, OUTPUT)
    figure = ROOT / "figure/e3/retail-paper-pilot"
    figure.mkdir(exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        shutil.copyfile(OUTPUT / f"state_vs_llm.{suffix}", figure / f"state_vs_llm.{suffix}")
    for name in ("requests.csv", "summary.json", "separation.json", "comparison-requests.json"):
        shutil.copyfile(OUTPUT / name, figure / name)
    write(figure / "provenance.json", {"plan_sha256": digest(OUTPUT / "plan.json"),
          "analysis_sha256": digest(Path(__file__)), "baseline_csv_sha256": digest(baseline_path),
          "baseline_source": str(baseline_path), "candidate_first_attempt_source": str(OUTPUT / "capture"),
          "recovery_source": str(OUTPUT / "user-api-recovery"),
          "state_measurement_source": "Complete per-call SDK observations in raw events.jsonl, not coalesced collector spans; see audit.json.",
          "exact_capture_source_archive": str(OUTPUT / "capture-source-archive.json"), "limits": result["limits"]})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
