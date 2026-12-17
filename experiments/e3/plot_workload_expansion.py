"""Plot measured, graded points only; preserve historical harness provenance."""

import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from contextlib import closing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from experiments.e3.capture_expansion import FIRST_RUN, RUN, budget
from experiments.e3.expand_workloads import DATA, FAMILIES, ROOT, write
from experiments.e3.manifest import digest

BASE_CSV = (
    ROOT
    / "figure/e3/trace-state-vs-llm/codex/qwen35-27b-vs-deepseek-v41-flash-new-retail/plotted-traces.csv"
)
ARCHIVE = ROOT / "traces/scattered/filesystem/analysis-input-sd/tasks.csv"
FIG = ROOT / "figure/e3" / DATA.name
LABELS = {
    "Filesystem": "Original filesystem",
    "Retail": "Original retail",
    "ScientificComputation": "Original science",
    "contract-comments": "Contract excerpts",
    "media-size": "Media sorting",
    "paper-count": "Paper inventory",
    "medium-svd": "512 × 512 matrix",
    "sql-lookup": "AgentBench SQL",
    "grid-navigation": "BabyAI navigation",
}
COLORS = {
    "Filesystem": "#6f91bd",
    "Retail": "#b77687",
    "ScientificComputation": "#9375ac",
    "contract-comments": "#935400",
    "media-size": "#c74725",
    "paper-count": "#097b65",
    "medium-svd": "#6143a2",
    "sql-lookup": "#006992",
    "grid-navigation": "#ae297d",
}


def main():
    selection = json.loads((RUN / "selection.json").read_text())
    assert selection["plan_sha256"] == digest(DATA / "plan.json")
    points = []
    verdicts = []
    with BASE_CSV.open() as f:
        for r in csv.DictReader(f):
            if r["model"] == "deepseek-v4.1-flash":
                points.append(
                    (
                        "base",
                        r["task"],
                        r["workload"],
                        float(r["D_llm_s"]),
                        float(r["S_total_MiB"]),
                    )
                )
    assert len(points) == 203
    with ARCHIVE.open() as f:
        for r in csv.DictReader(f):
            if (
                r["source_task_id"] in FAMILIES.values()
                and r["derived"].lower() == "false"
            ):
                points.append(
                    (
                        "anchor",
                        r["task"],
                        r["source_task_id"],
                        float(r["D_llm_s"]),
                        float(r["S_total_MiB"]),
                    )
                )
    earlier = selection.get("previous_cases", [])
    if earlier:
        assert (
            earlier == json.loads((FIRST_RUN / "selection.json").read_text())["cases"]
        )
    cases = earlier + selection["cases"]
    assert len(cases) == len(set(cases))
    for case in cases:
        folder = (FIRST_RUN if case in earlier else RUN) / case
        r = json.loads((folder / "result.json").read_text())
        apis = [json.loads(f.read_text()) for f in sorted(folder.glob("api-*.json"))]
        assert all(a["model"] == "deepseek-flash" for a in apis)
        assert apis or not r["pass"]
        assert (
            len(apis) == r["llm_calls"]
            and abs(sum(a["D_s"] for a in apis) - r["D_s"]) < 1e-6
        )
        tools = json.loads((folder / "tools.json").read_text())
        assert all(t["logical_state"]["complete"] for t in tools)
        s = (
            sum(a["bytes"] for t in tools for a in t["logical_state"]["accesses"])
            / 2**20
        )
        assert s == r["S_MiB"]
        review = folder / "review.json"
        passed = r["pass"] and r["timing_complete"]
        if review.exists():
            v = json.loads(review.read_text())
            assert v["original_sha256"] == digest(folder / "result.json")
            passed = v["pass"]
        verdicts.append(
            {
                "id": case,
                "family": r["family"],
                "passed": passed,
                "offline_regrade": review.exists(),
                "original_pass": r["pass"],
                "original_error": r["error"],
                "last_finish_reason": apis[-1]["finish_reason"] if apis else None,
                "llm_calls": len(apis),
                "D_s": r["D_s"],
                "S_MiB": s,
            }
        )
        if passed:
            points.append(("pilot", case, r["family"], r["D_s"], s))
        elif earlier and r["D_s"] > 0 and s > 0:
            points.append(("failed", case, r["family"], r["D_s"], s))
    assert all(d > 0 and s > 0 for _, _, _, d, s in points)
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.6, 7.1), layout="constrained")
    for family, label in LABELS.items():
        rows = [r for r in points if r[2] == family and r[0] != "failed"]
        if not rows:
            continue
        historical = rows[0][0] == "base"
        ax.scatter(
            [r[3] for r in rows],
            [r[4] for r in rows],
            label=f"{label} ({len(rows)})",
            c=COLORS[family],
            marker="^" if historical else "o",
            s=25 if historical else (48 if earlier else 76),
            edgecolors="white",
            linewidths=0.6 if historical else 0.9,
            alpha=0.47 if historical else 0.96,
            zorder=2 if historical else 4,
        )
    anchors = [r for r in points if r[0] == "anchor"]
    failures = [r for r in points if r[0] == "failed"]
    if failures:
        ax.scatter(
            [r[3] for r in failures],
            [r[4] for r in failures],
            c=[COLORS[r[2]] for r in failures],
            marker="x",
            s=37,
            alpha=0.72,
            linewidths=1.1,
            label=f"Failed attempts ({len(failures)})",
            zorder=3,
        )
    ax.scatter(
        [r[3] for r in anchors],
        [r[4] for r in anchors],
        marker="D",
        facecolors="none",
        edgecolors="#272727",
        s=77,
        linewidths=1.5,
        label=f"Original MCPMark anchors ({len(anchors)})",
        zorder=5,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="D · cumulative model API time (seconds)",
        ylabel="S · cumulative SDK logical state reads + writes (MiB)",
    )
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", linestyle=":", alpha=0.45)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=10)
    fig.suptitle("Workload expansion · DeepSeek V4.1 Flash", fontsize=19)
    ax.set_title(
        "Triangles: archived Codex     Diamonds: archived Codex / original MCPMark     Circles: new direct tool agent",
        fontsize=10,
        loc="left",
        pad=12,
    )
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"state-vs-llm.{ext}", dpi=180)
    plt.close(fig)
    with (FIG / "points.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["cohort", "task", "family", "D_s", "S_MiB"])
        w.writerows(points)
    with closing(budget()) as db:
        placeholders = ",".join("?" for _ in cases)
        n, confirmed, spent = db.execute(
            f"SELECT count(*),count(usage),coalesce(sum(hold),0) FROM calls WHERE case_id IN ({placeholders})",
            cases,
        ).fetchone()
    assert confirmed == sum(r["llm_calls"] for r in verdicts)
    groups = defaultdict(list)
    for tag, _, family, d, s in points:
        if tag == "pilot":
            groups[family].append((d, s))
    boxes = {
        k: {
            "n": len(v),
            "D": [min(d for d, s in v), max(d for d, s in v)],
            "S": [min(s for d, s in v), max(s for d, s in v)],
            "median_D_s": statistics.median(d for d, s in v),
            "median_S_MiB": statistics.median(s for d, s in v),
        }
        for k, v in groups.items()
    }

    def intersect(a, b):
        return all(max(a[k][0], b[k][0]) <= min(a[k][1], b[k][1]) for k in ["D", "S"])

    overlaps = [
        [i, j]
        for i, j in itertools.combinations(boxes, 2)
        if intersect(boxes[i], boxes[j])
    ]
    # Equal weight per decade on both log axes, exclude the point itself.
    measured = [
        (label, math.log10(d), math.log10(s))
        for tag, _, label, d, s in points
        if tag == "pilot"
    ]
    local_purity = defaultdict(list)
    for i, (label, x, y) in enumerate(measured):
        others = sorted(
            ((x - u) ** 2 + (y - v) ** 2, j, group)
            for j, (group, u, v) in enumerate(measured)
            if i != j
        )
        local_purity[label].append(
            sum(group == label for _, _, group in others[:5]) / 5
        )
    write(
        RUN / "summary.json",
        {
            "attempts": len(verdicts),
            "passed": sum(r["passed"] for r in verdicts),
            "new_families": boxes,
            "overlapping_new_family_boxes": overlaps,
            "historical_base": 203,
            "historical_anchors": len(anchors),
            "api_calls": n,
            "billing_upper_bound_cny": spent / 1e6,
            "budget_cny": 30,
            "unconfirmed_calls": n - confirmed,
            "previous_attempts": len(earlier),
            "failed_points_on_plot": len(failures),
            "share_same_family_among_five_nearest": {
                k: statistics.mean(v) for k, v in local_purity.items()
            },
            "cases": verdicts,
            "figure_data_sha256": digest(FIG / "points.csv"),
        },
    )
    print({k: (v["n"], v["D"], v["S"]) for k, v in boxes.items()}, overlaps)


if __name__ == "__main__":
    main()
