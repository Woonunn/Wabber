"""Export a paper-style routing table from paired, incremental requests.csv costs."""

import argparse
import csv
import hashlib
import html
import json
import random
import textwrap
from decimal import Decimal, InvalidOperation
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.exp1.analysis.plot_cumulative_cost import STYLE


DEFAULT_PROVIDERS = (
    ("ali_fc", "Fixed FC", "fc_cost_cny"),
    ("ali_agentrun", "Fixed AgentRun", "agentrun_cost_cny"),
)


def summarize(source: Path, providers: tuple[tuple[str, str, str], ...] = DEFAULT_PROVIDERS,
              *, seed: int = 42) -> dict:
    """Compare seeded uniform random, fixed providers and Wabber on identical requests.

    Provider tuples are (provider ID, display label, incremental CNY cost column).
    All equal-cost minima count as correct; accuracy excludes routing overhead.
    """
    ids = [provider[0] for provider in providers]
    labels = [provider[1] for provider in providers]
    columns = [provider[2] for provider in providers]
    if (len(ids) < 2 or len(set(ids)) != len(ids) or len(set(labels)) != len(labels)
            or len(set(columns)) != len(columns) or any(not v.strip() for p in providers for v in p)
            or {"Random", "Wabber"}.intersection(labels)):
        raise ValueError("Specify at least two providers with unique IDs, labels and cost columns; Random/Wabber are reserved")
    required = {"request_index", "arrival_id", "selected_provider", "cost_cny",
                "routing_model_cost_cny", "routing_cost_complete", *columns}
    strategies = [{"label": label, "total_cost_cny": Decimal(0), "correct": 0}
                  for label in ["Random", *labels, "Wabber"]]
    rng = random.Random(seed)
    seen = set()
    count = 0
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not required.issubset(header):
            raise ValueError(f"Missing or duplicate CSV columns; required: {', '.join(sorted(required))}")
        for count, row in enumerate(reader, start=1):
            if None in row or any(row.get(key) is None for key in required):
                raise ValueError(f"Request {count}: wrong number of CSV fields")
            if row["request_index"] != str(count) or not row["arrival_id"] or row["arrival_id"] in seen:
                raise ValueError(f"Request {count}: expected sequential request_index and unique arrival_id")
            seen.add(row["arrival_id"])
            if row["selected_provider"] not in ids:
                raise ValueError(f"Request {count}: unknown selected_provider {row['selected_provider']!r}")
            if row["routing_cost_complete"].lower() != "true":
                raise ValueError(f"Request {count}: routing cost is incomplete; cannot report total cost")
            amounts = {}
            for column in [*columns, "cost_cny", "routing_model_cost_cny"]:
                try:
                    value = Decimal(row[column])
                except InvalidOperation as error:
                    raise ValueError(f"Request {count}, {column}: expected a nonnegative finite cost") from error
                if not value.is_finite() or value < 0:
                    raise ValueError(f"Request {count}, {column}: expected a nonnegative finite cost")
                amounts[column] = value
            costs = [amounts[column] for column in columns]
            selected = ids.index(row["selected_provider"])
            if amounts["cost_cny"] != costs[selected]:
                raise ValueError(f"Request {count}: cost_cny disagrees with selected provider cost")
            choices = [rng.randrange(len(ids)), *range(len(ids)), selected]
            for strategy, choice in zip(strategies, choices):
                strategy["total_cost_cny"] += costs[choice]
                strategy["correct"] += int(costs[choice] == min(costs))
            strategies[-1]["total_cost_cny"] += amounts["routing_model_cost_cny"]
    if not count:
        raise ValueError("No completed requests in input CSV")
    target = strategies[-1]
    comparisons = [{"baseline": s["label"],
                    "cost_reduction_pct": float((s["total_cost_cny"] - target["total_cost_cny"])
                                                / s["total_cost_cny"] * 100) if s["total_cost_cny"] else None,
                    "accuracy_gain_pp": (target["correct"] - s["correct"]) / count * 100,
                    "accuracy_gain_pct": (target["correct"] - s["correct"]) / s["correct"] * 100
                    if s["correct"] else None}
                   for s in strategies[:-1]]
    return {"requests": count, "currency": "CNY", "random_seed": seed,
            "random_basis": "Offline uniform random per request on the same measured provider costs; no routing overhead",
            "accuracy_basis": "Selected provider has minimum measured execution cost; all exact ties count as correct",
            "source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "providers": providers,
            "strategies": [{**s, "total_cost_cny": str(s["total_cost_cny"]),
                            "accuracy_pct": s["correct"] / count * 100} for s in strategies],
            "comparisons": comparisons}


def table_cells(summary: dict, *, accuracy_gain: str = "pp") -> tuple[list[str], list[list[str]]]:
    """Format two metric rows; ranges cover every baseline, retaining negative gains."""
    def interval(key: str, unit: str) -> str:
        values = [comparison[key] for comparison in summary["comparisons"]]
        if any(value is None for value in values):
            return "N/A"
        return f"{min(values):.2f}–{max(values):.2f}{unit}"

    strategies = summary["strategies"]
    return ["Metric", *[s["label"] for s in strategies], "Wabber gain"], [
        ["Total cost (CNY) ↓", *[f"{Decimal(s['total_cost_cny']):.6f}" for s in strategies],
         interval("cost_reduction_pct", "%")],
        ["Routing accuracy ↑", *[f"{s['accuracy_pct']:.2f}%" for s in strategies],
         interval("accuracy_gain_" + accuracy_gain, " pp" if accuracy_gain == "pp" else "%")],
    ]


def latex_table(headers: list[str], rows: list[list[str]], summary: dict) -> str:
    """Create a booktabs tabular; all user-provided labels are escaped."""
    def escape(value: str) -> str:
        special = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                   "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                   "↓": r"$\downarrow$", "↑": r"$\uparrow$", "–": "--"}
        return "".join(special.get(char, char) for char in value)

    lines = [r"% Requires \usepackage{booktabs}", r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
             r"\toprule", " & ".join(escape(h) for h in headers) + r" \\", r"\midrule"]
    for index, row in enumerate(rows):
        values = [Decimal(s["total_cost_cny"]) if index == 0 else s["correct"] for s in summary["strategies"]]
        best = min(values) if index == 0 else max(values)
        cells = [escape(cell) for cell in row]
        for col, value in enumerate(values, start=1):
            if value == best:
                cells[col] = r"\textbf{" + cells[col] + "}"
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def plot(source: Path, output: Path, providers: tuple[tuple[str, str, str], ...] = DEFAULT_PROVIDERS, *, seed: int = 42,
         accuracy_gain: str = "pp") -> list[Path]:
    """Save PDF/SVG/PNG, LaTeX, HTML and exact metrics; preserve previous exports."""
    if accuracy_gain not in {"pp", "pct"}:
        raise ValueError("accuracy_gain must be pp or pct")
    summary = summarize(source, providers, seed=seed)
    headers, rows = table_cells(summary, accuracy_gain=accuracy_gain)
    paths = [output.with_suffix(suffix) for suffix in (".pdf", ".svg", ".png", ".tex", ".html", ".json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Choose a new --output stem to preserve existing files")
    note = (f"N = {summary['requests']}; Random: uniform replay, seed {seed}; Wabber includes retrieval. "
            "Gain: Wabber vs. all baselines (min–max); ties count as correct. "
            + ("pp: percentage points." if accuracy_gain == "pp" else "Accuracy gain: relative %."))
    widths = [1.65, *[max(1.05, len(h) * .075) for h in headers[1:-1]], 1.7]
    width = sum(widths)
    with plt.rc_context({**STYLE, "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9}):
        fig, ax = plt.subplots(figsize=(width, 1.55))
        try:
            ax.axis("off")
            table = ax.table(cellText=rows, colLabels=headers, cellLoc="center", colLoc="center",
                             colWidths=[w / width for w in widths], bbox=(0, .3, 1, .68))
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            for (row, col), cell in table.get_celld().items():
                cell.visible_edges = "TB" if row == 0 else "B" if row == 2 else ""
                cell.set_linewidth(.9 if row == 2 else .65)
                cell.PAD = .08
                if col == 0:
                    cell.get_text().set_ha("left")
                if row == 0 and headers[col] == "Wabber":
                    cell.get_text().set_weight("bold")
            for row in (1, 2):
                values = [Decimal(s["total_cost_cny"]) if row == 1 else s["correct"] for s in summary["strategies"]]
                best = min(values) if row == 1 else max(values)
                for col, value in enumerate(values, start=1):
                    if value == best:
                        table[row, col].get_text().set_weight("bold")
            ax.text(0, .19, textwrap.fill(note, width=int(width * 19)), transform=ax.transAxes,
                    va="top", fontsize=7, linespacing=1.4)
            fig.subplots_adjust(left=.02, right=.98, top=.98, bottom=.02)
            output.parent.mkdir(parents=True, exist_ok=True)
            for path in paths[:3]:
                fig.savefig(path, dpi=400)
        finally:
            plt.close(fig)
    output.with_suffix(".tex").write_text("% " + note + "\n" + latex_table(headers, rows, summary), encoding="utf-8")
    markup = ('<!doctype html><html><head><meta charset="utf-8"><style>'
              'table{border-collapse:collapse;width:100%;font-family:Georgia,serif;font-size:13px}'
              'th,td{padding:12px 10px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}'
              'thead{border-top:2px solid;border-bottom:1px solid}tbody{border-bottom:2px solid}'
              'p{font-size:12px;color:var(--muted-foreground);line-height:1.5}</style></head><body>'
              '<div style="overflow-x:auto"><table><thead><tr>'
              + ''.join('<th scope="col">' + html.escape(h) + '</th>' for h in headers)
              + '</tr></thead><tbody>'
              + ''.join('<tr><th scope="row">' + html.escape(row[0]) + '</th>'
                        + ''.join('<td>' + html.escape(cell) + '</td>' for cell in row[1:]) + '</tr>' for row in rows)
              + '</tbody></table></div><p>' + html.escape(note) + '</p></body></html>')
    output.with_suffix(".html").write_text(markup, encoding="utf-8")
    summary["accuracy_gain_unit"] = accuracy_gain
    output.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> None:
    """Render existing replay data without invoking any cloud tools or models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Paired incremental requests.csv from routing replay")
    parser.add_argument("--output", required=True, type=Path, help="New output stem without extension")
    parser.add_argument("--seed", type=int, default=42, help="Uniform random replay seed")
    parser.add_argument("--provider", nargs=3, action="append", metavar=("ID", "LABEL", "COST_COLUMN"),
                        help="Repeat for every candidate provider; replaces the default FC/AgentRun list")
    parser.add_argument("--accuracy-gain", choices=("pp", "pct"), default="pp",
                        help="Percentage points (pp) or relative percent improvement (pct)")
    args = parser.parse_args(argv)
    try:
        paths = plot(args.input, args.output, tuple(args.provider or DEFAULT_PROVIDERS),
                     seed=args.seed, accuracy_gain=args.accuracy_gain)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print("\n".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
