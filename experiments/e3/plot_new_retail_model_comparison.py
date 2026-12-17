"""Redraw the original model-comparison style using the sealed new Retail cohort."""

import csv
import json
import shutil
from pathlib import Path

from experiments.e3 import plot_codex_model_comparison as comparison
from experiments.e3.cloud_replay_retail import OUTPUT as REPLAY
from experiments.e3.manifest import digest

OUTPUT = comparison.OUTPUT.with_name(comparison.OUTPUT.name + "-new-retail")


def main() -> None:
    """Reuse the existing renderer and check every point against the cost figure."""
    selection_path = REPLAY / "combined/selection.json"
    costs_path = REPLAY / "combined/formal/report/paired.csv"
    seal = json.loads((REPLAY / "result-seal.json").read_text())
    for path in (selection_path, costs_path):
        assert digest(path) == seal["files"][str(path.relative_to(REPLAY))]
    rows = json.loads(selection_path.read_text())["rows"]
    with costs_path.open() as stream:
        costs = {r["key"]: r for r in csv.DictReader(stream)}
    assert len(rows) == len(costs) == 394
    assert len({(r["model"], r["task"]) for r in rows}) == len(rows)
    for row in rows:
        assert row["business_passed"] and row["capture_complete"]
        assert row["D_llm_s"] == float(costs[row["key"]]["D_llm_s"])
        assert row["S_total_MiB"] == float(costs[row["key"]]["S_total_MiB"])
    columns = dict.fromkeys(key for row in rows for key in row)
    rows = [{key: row.get(key) for key in columns} for row in rows]
    sources = {str(p): digest(p) for p in (selection_path, costs_path, REPLAY / "result-seal.json")}
    comparison.OUTPUT = OUTPUT
    comparison.load_rows = lambda catalog, harness, model: (
        [r for r in rows if r["harness"] == harness and r["model"] == model], [], sources)
    summary = comparison.run()
    assert {model: r["plotted"] for model, r in summary["by_model"].items()} == {
        "qwen3.5-27b": 191, "deepseek-v4.1-flash": 203}
    assert summary["by_model"]["qwen3.5-27b"]["workloads"] == {
        "Filesystem": 65, "ScientificComputation": 71, "Retail": 55}
    assert summary["by_model"]["deepseek-v4.1-flash"]["workloads"] == {
        "Filesystem": 71, "ScientificComputation": 71, "Retail": 61}
    summary.update(selection="Historical successful Filesystem/ScientificComputation plus new successful Retail (Qwen55, DeepSeek61); all old Retail points replaced. Not paired-only. Billing interruptions are technical restarts, not business-score retries.",
        comparison_limit="New Retail: concurrency4 for both; Qwen uses Bailian qwen3.5-27b and DeepSeek uses official deepseek-flash under the catalog deepseek-v4.1-flash label. Historical provider/settings/concurrency retained. Differences do not isolate model speed.",
        new_retail={"qwen3.5-27b": 55, "deepseek-v4.1-flash": 61})
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    svg = (OUTPUT / "state_vs_llm.svg").read_text()
    (OUTPUT / "state_vs_llm.html").write_text('<!doctype html><html><head><meta charset="utf-8">'
        '<style>body{margin:0}svg{display:block;width:100%;height:500px}@media(max-width:480px){svg{height:300px}}</style>'
        '</head><body>' + svg[svg.index("<svg"):] + '</body></html>')
    producer = OUTPUT / "producer-source"
    producer.mkdir(exist_ok=True)
    for path in (Path(__file__), Path(comparison.__file__)):
        shutil.copy2(path, producer / path.name)
    (OUTPUT / "result-seal.json").write_text(json.dumps({"points": 394,
        "model_calls_for_plotting": 0, "files": {str(p.relative_to(OUTPUT)): digest(p)
            for p in OUTPUT.rglob("*") if p.is_file() and p != OUTPUT / "result-seal.json"}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
