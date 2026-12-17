"""Plot the archived 1,484 arrivals without invoking the router or cloud services."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator
import numpy as np

from experiments.e3.plot_routing_table import table_cells

DEFAULT_RUN = Path(__file__).resolve().parents[2] / "results/e3-doubled-1484-v5"
DISPLAY = {
    "random": "Uniform Random",
    "ali_fc": "Aliyun FC",
    "ali_agentrun": "Aliyun AgentRun",
    "aws_lambda": "AWS Lambda",
    "aws_agentcore": "AWS AgentCore",
    "current": "Previous Wabber",
    "oracle": "Theoretical Min. (Oracle)",
    "payback": "Wabber (Ours)",
    "pending": "Wait only",
    "retry": "Recheck only",
    "combined": "All three rules",
}
TABLE_DISPLAY = {
    "random": "Random",
    "ali_fc": "Fixed FC",
    "ali_agentrun": "Fixed AgentRun",
    "payback": "Wabber",
}
WABBER = "payback"
TABLE_BASELINES = ("random", "ali_fc", "ali_agentrun")

# Publication palette following scientific-figure-making conventions:
# Brand blue for proposed method, dark charcoal for theoretical bound,
# warm reds/grays/cool accents for platform baselines.
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "red_strong": "#B64342",
    "red_mid": "#D4726A",
    "teal": "#2F7D7A",
    "violet": "#8A4F88",
    "green_3": "#5DA86A",
    "amber": "#C97A40",
    "slate": "#5B789C",
    "neutral": "#767676",
    "charcoal": "#22272E",
}

STRATEGY_STYLE = {
    "aws_lambda": {"color": PALETTE["red_strong"], "ls": "-", "lw": 1.65, "zorder": 2},
    "aws_agentcore": {
        "color": PALETTE["red_mid"],
        "ls": "--",
        "lw": 1.65,
        "zorder": 2,
    },
    "random": {"color": PALETTE["neutral"], "ls": "-.", "lw": 1.65, "zorder": 2},
    "ali_agentrun": {
        "color": PALETTE["violet"],
        "ls": (0, (5, 2, 1.2, 2)),
        "lw": 1.75,
        "zorder": 3,
    },
    "ali_fc": {
        "color": PALETTE["teal"],
        "ls": (0, (6, 2.5)),
        "lw": 1.80,
        "zorder": 3,
    },
    WABBER: {"color": PALETTE["blue_main"], "ls": "-", "lw": 2.9, "zorder": 6},
    "oracle": {
        "color": PALETTE["charcoal"],
        "ls": (0, (3, 2)),
        "lw": 1.75,
        "zorder": 5,
    },
}

WORKLOAD_ORDER = (
    ("Filesystem", "Filesystem", PALETTE["teal"]),
    ("ScientificComputation", "Scientific Comp.", PALETTE["violet"]),
    ("AgentBenchDB", "AgentBench DB", PALETTE["slate"]),
    ("BabyAI", "BabyAI", PALETTE["green_3"]),
    ("Retail", "Retail", PALETTE["amber"]),
)


def apply_publication_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 10.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.color": "#272727",
            "ytick.color": "#272727",
            "axes.edgecolor": "#272727",
            "axes.labelcolor": "#1A1A1A",
            "text.color": "#1A1A1A",
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_results(folder):
    """Cross-check the source of each plotted point, routing hit and final total."""
    totals = {r["strategy"]: r for r in read_rows(folder / "comparison.csv")}
    increments = read_rows(folder / "paired-requests.csv")
    cumulative = read_rows(folder / "cumulative_cost.csv")
    assert len(increments) == len(cumulative) == 1484
    series = {key: [Decimal(0)] for key in DISPLAY}
    hits = dict.fromkeys(DISPLAY, 0)
    for index, (request, point) in enumerate(
        zip(increments, cumulative, strict=True), 1
    ):
        assert int(request["index"]) == int(point["index"]) == index
        assert request["arrival_id"] == point["arrival_id"]
        minimum = min(
            Decimal(request[k + "_cny"])
            for k in ("ali_fc", "ali_agentrun", "aws_lambda", "aws_agentcore")
        )
        assert minimum == Decimal(request["oracle_cny"])
        for key, values in series.items():
            fee = Decimal(request[key + "_cny"])
            assert fee >= 0 and values[-1] + fee == Decimal(point[key + "_cny"])
            values.append(values[-1] + fee)
            provider = request.get(key + "_platform", key)
            hits[key] += Decimal(request[provider + "_cny"]) == minimum
    for key, values in series.items():
        assert values[-1] == Decimal(totals[key]["total_cny"])
        assert hits[key] == int(totals[key]["oracle_hits"])
    return totals, series, increments


def save_figure(fig, folder, name, *, dpi=300, tight=False):
    kwargs = {"dpi": dpi, "facecolor": fig.get_facecolor()}
    if tight:
        kwargs.update({"bbox_inches": "tight", "pad_inches": 0.08})
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", **kwargs)
    plt.close(fig)


def draw_table(folder, totals, count):
    """Use the reference table's three baselines and relative percentage gains."""
    target = totals[WABBER]
    strategies, comparisons = [], []
    for key in (*TABLE_BASELINES, WABBER):
        row = totals[key]
        strategies.append(
            {
                "label": TABLE_DISPLAY[key],
                "total_cost_cny": row["total_cny"],
                "accuracy_pct": 100 * int(row["oracle_hits"]) / count,
            }
        )
        if key != WABBER:
            comparisons.append(
                {
                    "cost_reduction_pct": 100
                    * (1 - Decimal(target["total_cny"]) / Decimal(row["total_cny"])),
                    "accuracy_gain_pct": 100
                    * (
                        Decimal(target["oracle_hits"]) / Decimal(row["oracle_hits"]) - 1
                    ),
                }
            )
    headers, body = table_cells(
        {"strategies": strategies, "comparisons": comparisons}, accuracy_gain="pct"
    )
    fig = plt.figure(figsize=(13.5, 1.38), facecolor="#080808")
    axis = fig.add_axes([0.008, 0.03, 0.984, 0.94])
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    for y, weight in ((0.97, 1.4), (0.65, 0.65), (0.04, 1.4)):
        axis.axhline(y, color="white", linewidth=weight)
    positions = [0.007, 0.35, 0.49, 0.64, 0.79, 0.985]
    for i, (row, y) in enumerate(
        zip([headers, *body], [0.81, 0.495, 0.19], strict=True)
    ):
        for j, (value, x) in enumerate(zip(row, positions, strict=True)):
            axis.text(
                x,
                y,
                value,
                transform=axis.transAxes,
                ha="left" if j == 0 else "right",
                va="center",
                fontfamily="DejaVu Serif",
                fontsize=11,
                color="white",
                fontweight="bold" if i == 0 or j in (0, 4) else "normal",
            )
    save_figure(fig, folder, "routing-table-1484", dpi=220)


def _place_right_labels(
    ax, entries, x_end, *, min_gap, y_min, y_max, x_pad=18, text_pad=46
):
    """Place non-overlapping end-of-line labels with leader lines and line-style swatches."""
    ordered = sorted(entries, key=lambda item: item["y"])
    ys = [item["y"] for item in ordered]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    if ys[-1] > y_max:
        shift = ys[-1] - y_max
        ys = [y - shift for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            if ys[i + 1] - ys[i] < min_gap:
                ys[i] = ys[i + 1] - min_gap
    if ys[0] < y_min:
        shift = y_min - ys[0]
        ys = [y + shift for y in ys]
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < min_gap:
                ys[i] = ys[i - 1] + min_gap

    swatch_start = x_end + x_pad + 3
    swatch_end = x_end + text_pad - 7
    for item, y_text in zip(ordered, ys, strict=True):
        # Delicate connector from curve endpoint to label y-position
        ax.plot(
            [x_end + 4, x_end + x_pad],
            [item["y"], y_text],
            color=item["color"],
            lw=0.85 if item.get("bold") else 0.7,
            alpha=0.75 if item.get("bold") else 0.45,
            clip_on=False,
            zorder=4,
        )
        # Matching line-style swatch for print/grayscale clarity
        ax.plot(
            [swatch_start, swatch_end],
            [y_text, y_text],
            color=item["color"],
            linestyle=item.get("ls", "-"),
            lw=item.get("lw", 1.7),
            clip_on=False,
            zorder=5,
        )
        ax.text(
            x_end + text_pad,
            y_text,
            item["text"],
            color=item["color"],
            fontsize=item.get("fontsize", 8.9),
            fontweight="bold" if item.get("bold") else "normal",
            va="center",
            ha="left",
            clip_on=False,
        )


def draw_cumulative_cost(folder, series, increments):
    """Draw a publication-grade long-run cost figure:
    (a) Heterogeneous workload & per-request cost stream across 5 benchmarks,
    (b) Cumulative cost of Wabber vs. platform baselines & theoretical lower bound,
    (c) Convergence of Wabber's overhead toward the theoretical lower bound.
    """
    apply_publication_style()
    count = len(increments)
    x = np.arange(count + 1)
    xticks = [0, 300, 600, 900, 1200, count]

    curves = {k: np.array([float(v) for v in series[k]], dtype=float) for k in STRATEGY_STYLE}
    oracle_req = np.array([float(r["oracle_cny"]) for r in increments], dtype=float)
    unique_by_wl = {
        wl: len({r["task"] for r in increments if r["workload"] == wl})
        for wl, _, _ in WORKLOAD_ORDER
    }

    fig = plt.figure(figsize=(9.3, 7.85), facecolor="white")
    gs = gridspec.GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.12, 3.28, 1.85],
        hspace=0.28,
        left=0.095,
        right=0.735,
        top=0.875,
        bottom=0.072,
    )
    ax_mix = fig.add_subplot(gs[0])
    ax_cum = fig.add_subplot(gs[1], sharex=ax_mix)
    ax_gap = fig.add_subplot(gs[2], sharex=ax_mix)

    # ---- Overall title ----
    fig.text(
        0.095,
        0.962,
        "Long-Run Routing Cost Across Heterogeneous Workloads",
        fontsize=14.2,
        fontweight="bold",
        color="#111827",
        ha="left",
        va="top",
    )

    # =========================================================================
    # Panel (a): Workload diversity & >2,000x per-request cost spectrum
    # =========================================================================
    req_idx = np.arange(1, count + 1)
    workloads = np.array([r["workload"] for r in increments])
    # Plot Filesystem first so rarer higher/lower bands remain crisp on top
    for wl_key, wl_label, wl_color in WORKLOAD_ORDER:
        mask = workloads == wl_key
        ax_mix.scatter(
            req_idx[mask],
            oracle_req[mask],
            s=9.5,
            color=wl_color,
            alpha=0.72,
            linewidths=0,
            zorder=3 if wl_key != "Filesystem" else 2,
            rasterized=True,
        )

    ax_mix.set_yscale("log")
    ax_mix.set_ylim(1.2e-5, 1.3e-1)
    ax_mix.set_xlim(0, count)
    ax_mix.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=6))
    ax_mix.set_yticks([1e-5, 1e-3, 1e-1])
    ax_mix.yaxis.set_minor_locator(NullLocator())
    ax_mix.grid(axis="y", color="#CBD5E1", alpha=0.45, linewidth=0.65, zorder=0)
    ax_mix.set_ylabel("Task cost\n(CNY, log)", fontsize=9.5, labelpad=6)
    ax_mix.set_title(
        "(a) Interleaved workload & per-request cost diversity",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=17,
        color="#111827",
    )
    plt.setp(ax_mix.get_xticklabels(), visible=False)
    ax_mix.tick_params(axis="x", length=0)

    mix_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=5.2,
            markerfacecolor=wl_color,
            markeredgecolor="none",
            label=f"{wl_label} ({unique_by_wl[wl_key]})",
        )
        for wl_key, wl_label, wl_color in WORKLOAD_ORDER
    ]
    ax_mix.legend(
        handles=mix_handles,
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.01),
        ncol=5,
        fontsize=8.1,
        columnspacing=0.9,
        handletextpad=0.25,
        borderaxespad=0.0,
        frameon=False,
    )

    # =========================================================================
    # Panel (b): Cumulative routing cost — widening savings vs. all baselines
    # =========================================================================
    plot_order = (
        "aws_lambda",
        "aws_agentcore",
        "random",
        "ali_agentrun",
        "ali_fc",
        "oracle",
        WABBER,
    )
    for key in plot_order:
        st = STRATEGY_STYLE[key]
        ax_cum.plot(
            x,
            curves[key],
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            zorder=st["zorder"],
            label=DISPLAY[key],
        )

    # Shade widening savings wedge between best fixed baseline (Aliyun FC) and Wabber
    best_fixed = np.minimum(curves["ali_fc"], curves["ali_agentrun"])
    ax_cum.fill_between(
        x,
        curves[WABBER],
        best_fixed,
        where=best_fixed >= curves[WABBER],
        color=PALETTE["blue_secondary"],
        alpha=0.14,
        interpolate=True,
        zorder=1,
    )

    # Highlight widening gap checkpoints inside the wedge with minimal inline labels
    sav_600 = best_fixed[600] - curves[WABBER][600]
    sav_1200 = best_fixed[1200] - curves[WABBER][1200]

    for pt, sav_val, x_off, y_off in (
        (600, sav_600, 45, 1.35),
        (1200, sav_1200, 20, 1.65),
    ):
        ax_cum.vlines(
            pt,
            curves[WABBER][pt],
            best_fixed[pt],
            color=PALETTE["blue_main"],
            lw=1.4,
            zorder=7,
        )
        ax_cum.scatter(
            [pt, pt],
            [curves[WABBER][pt], best_fixed[pt]],
            s=15,
            color=PALETTE["blue_main"],
            zorder=8,
        )
        ax_cum.annotate(
            f"−¥{sav_val:.2f}",
            xy=(pt, best_fixed[pt]),
            xytext=(pt + x_off, best_fixed[pt] + y_off),
            fontsize=8.3,
            color=PALETTE["blue_main"],
            fontweight="bold",
            ha="center",
            va="bottom",
            arrowprops=dict(
                arrowstyle="->",
                color=PALETTE["blue_main"],
                lw=0.95,
                shrinkA=1,
                shrinkB=2,
            ),
            zorder=9,
        )

    ax_cum.set_ylim(0, 26.2)
    ax_cum.set_yticks([0, 5, 10, 15, 20, 25])
    ax_cum.grid(axis="y", color="#CBD5E1", alpha=0.45, linewidth=0.7, zorder=0)
    ax_cum.set_ylabel("Cumulative cost (CNY)", fontsize=10.5, labelpad=6)
    ax_cum.set_title(
        "(b) Cumulative execution cost: growing savings over platform baselines",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=7,
        color="#111827",
    )
    plt.setp(ax_cum.get_xticklabels(), visible=False)
    ax_cum.tick_params(axis="x", length=0)

    cum_labels = [
        {
            "y": curves["aws_lambda"][-1],
            "text": f"AWS Lambda   ¥{curves['aws_lambda'][-1]:.2f}",
            "color": STRATEGY_STYLE["aws_lambda"]["color"],
            "ls": STRATEGY_STYLE["aws_lambda"]["ls"],
            "lw": STRATEGY_STYLE["aws_lambda"]["lw"],
        },
        {
            "y": curves["aws_agentcore"][-1],
            "text": f"AWS AgentCore   ¥{curves['aws_agentcore'][-1]:.2f}",
            "color": STRATEGY_STYLE["aws_agentcore"]["color"],
            "ls": STRATEGY_STYLE["aws_agentcore"]["ls"],
            "lw": STRATEGY_STYLE["aws_agentcore"]["lw"],
        },
        {
            "y": curves["random"][-1],
            "text": f"Uniform Random   ¥{curves['random'][-1]:.2f}",
            "color": STRATEGY_STYLE["random"]["color"],
            "ls": STRATEGY_STYLE["random"]["ls"],
            "lw": STRATEGY_STYLE["random"]["lw"],
        },
        {
            "y": curves["ali_agentrun"][-1],
            "text": f"Aliyun AgentRun   ¥{curves['ali_agentrun'][-1]:.2f}",
            "color": STRATEGY_STYLE["ali_agentrun"]["color"],
            "ls": STRATEGY_STYLE["ali_agentrun"]["ls"],
            "lw": STRATEGY_STYLE["ali_agentrun"]["lw"],
        },
        {
            "y": curves["ali_fc"][-1],
            "text": f"Aliyun FC   ¥{curves['ali_fc'][-1]:.2f}",
            "color": STRATEGY_STYLE["ali_fc"]["color"],
            "ls": STRATEGY_STYLE["ali_fc"]["ls"],
            "lw": STRATEGY_STYLE["ali_fc"]["lw"],
        },
        {
            "y": curves[WABBER][-1],
            "text": f"Wabber (Ours)   ¥{curves[WABBER][-1]:.2f}",
            "color": STRATEGY_STYLE[WABBER]["color"],
            "ls": STRATEGY_STYLE[WABBER]["ls"],
            "lw": STRATEGY_STYLE[WABBER]["lw"],
            "bold": True,
            "fontsize": 9.2,
        },
        {
            "y": curves["oracle"][-1],
            "text": f"Theoretical Min. (Oracle)   ¥{curves['oracle'][-1]:.2f}",
            "color": STRATEGY_STYLE["oracle"]["color"],
            "ls": STRATEGY_STYLE["oracle"]["ls"],
            "lw": STRATEGY_STYLE["oracle"]["lw"],
        },
    ]
    _place_right_labels(
        ax_cum, cum_labels, count, min_gap=2.05, y_min=1.3, y_max=25.2
    )

    # =========================================================================
    # Panel (c): Convergence toward theoretical lower bound (Oracle = 0%)
    # =========================================================================
    start_n = 70
    x_ratio = np.arange(start_n, count + 1)
    oracle_slice = curves["oracle"][start_n:]
    overhead = {
        key: 100.0 * (curves[key][start_n:] / oracle_slice - 1.0)
        for key in ("ali_agentrun", "ali_fc", WABBER)
    }

    # Cold-start warm-up band (curves begin after n=70 transient)
    ax_gap.axvspan(0, start_n, color="#E5E7EB", alpha=0.52, zorder=0)
    ax_gap.text(
        start_n / 2.0,
        52,
        "Warm-up (n < 70)",
        fontsize=7.4,
        color="#6B7280",
        ha="center",
        va="center",
        rotation=90,
        style="italic",
    )

    # Theoretical lower bound reference line (0% overhead)
    ax_gap.axhline(
        0.0,
        color=STRATEGY_STYLE["oracle"]["color"],
        linestyle=STRATEGY_STYLE["oracle"]["ls"],
        linewidth=1.8,
        zorder=4,
    )

    # Fixed baselines remain flatly far from oracle
    for key in ("ali_agentrun", "ali_fc"):
        st = STRATEGY_STYLE[key]
        ax_gap.plot(
            x_ratio,
            overhead[key],
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            alpha=0.92,
            zorder=3,
        )

    # Wabber converges steadily toward 0%
    ax_gap.plot(
        x_ratio,
        overhead[WABBER],
        color=STRATEGY_STYLE[WABBER]["color"],
        linestyle="-",
        linewidth=2.8,
        zorder=6,
    )
    ax_gap.fill_between(
        x_ratio,
        0.0,
        overhead[WABBER],
        color=PALETTE["blue_main"],
        alpha=0.10,
        zorder=2,
    )

    # Milestone markers on Wabber's convergence curve
    milestones = [
        (100, (145, 96)),
        (400, (440, 46)),
        (742, (775, 36)),
        (count, None),
    ]
    for pt, text_pos in milestones:
        val = 100.0 * (curves[WABBER][pt] / curves["oracle"][pt] - 1.0)
        ax_gap.scatter(
            [pt],
            [val],
            s=28,
            facecolor="white",
            edgecolor=PALETTE["blue_main"],
            linewidth=1.8,
            zorder=7,
        )
        if text_pos is not None:
            ax_gap.annotate(
                f"+{val:.1f}%",
                xy=(pt, val),
                xytext=text_pos,
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["blue_main"],
                ha="left",
                va="center",
                arrowprops=dict(
                    arrowstyle="-", color=PALETTE["blue_main"], lw=0.85, alpha=0.75
                ),
                zorder=8,
            )

    # Off-scale baselines note for scientific completeness
    rnd_oh = 100.0 * (curves["random"][-1] / curves["oracle"][-1] - 1.0)
    ac_oh = 100.0 * (curves["aws_agentcore"][-1] / curves["oracle"][-1] - 1.0)
    lam_oh = 100.0 * (curves["aws_lambda"][-1] / curves["oracle"][-1] - 1.0)
    ax_gap.text(
        0.99,
        0.96,
        f"Off-scale baselines: Random +{rnd_oh:.0f}%, AgentCore +{ac_oh:.0f}%, Lambda +{lam_oh:.0f}%",
        transform=ax_gap.transAxes,
        fontsize=7.8,
        color="#6B7280",
        style="italic",
        ha="right",
        va="top",
    )

    ax_gap.set_ylim(-5, 110)
    ax_gap.set_yticks([0, 25, 50, 75, 100])
    ax_gap.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"+{int(v)}%" if v > 0 else "0%"))
    ax_gap.set_xticks(xticks)
    ax_gap.xaxis.set_major_locator(FixedLocator(xticks))
    ax_gap.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax_gap.grid(axis="y", color="#CBD5E1", alpha=0.45, linewidth=0.7, zorder=0)
    ax_gap.set_xlabel("Requests in arrival order", fontsize=10.5, labelpad=6)
    ax_gap.set_ylabel("Overhead vs.\nOracle (%)", fontsize=10.0, labelpad=6)
    ax_gap.set_title(
        "(c) Cumulative overhead relative to theoretical lower bound (Oracle = 0%)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=7,
        color="#111827",
    )

    gap_labels = [
        {
            "y": overhead["ali_agentrun"][-1],
            "text": f"Aliyun AgentRun   +{overhead['ali_agentrun'][-1]:.1f}%",
            "color": STRATEGY_STYLE["ali_agentrun"]["color"],
            "ls": STRATEGY_STYLE["ali_agentrun"]["ls"],
            "lw": STRATEGY_STYLE["ali_agentrun"]["lw"],
        },
        {
            "y": overhead["ali_fc"][-1],
            "text": f"Aliyun FC   +{overhead['ali_fc'][-1]:.1f}%",
            "color": STRATEGY_STYLE["ali_fc"]["color"],
            "ls": STRATEGY_STYLE["ali_fc"]["ls"],
            "lw": STRATEGY_STYLE["ali_fc"]["lw"],
        },
        {
            "y": overhead[WABBER][-1],
            "text": f"Wabber (Ours)   +{overhead[WABBER][-1]:.1f}%",
            "color": STRATEGY_STYLE[WABBER]["color"],
            "ls": STRATEGY_STYLE[WABBER]["ls"],
            "lw": STRATEGY_STYLE[WABBER]["lw"],
            "bold": True,
            "fontsize": 9.2,
        },
        {
            "y": 0.0,
            "text": "Theoretical Min. (Oracle)   0.0%",
            "color": STRATEGY_STYLE["oracle"]["color"],
            "ls": STRATEGY_STYLE["oracle"]["ls"],
            "lw": STRATEGY_STYLE["oracle"]["lw"],
        },
    ]
    _place_right_labels(
        ax_gap, gap_labels, count, min_gap=17.5, y_min=-1.5, y_max=98.0
    )

    save_figure(fig, folder, "long-run-cumulative-cost", dpi=300, tight=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RUN)
    folder = parser.parse_args().results
    totals, series, increments = read_results(folder)
    draw_table(folder, totals, len(increments))
    draw_cumulative_cost(folder, series, increments)


if __name__ == "__main__":
    main()
