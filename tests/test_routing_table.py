"""Routing table arithmetic, extensible providers and publication exports."""

import csv
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from experiments.e3.plot_routing_table import DEFAULT_PROVIDERS, latex_table, plot, summarize, table_cells


class RoutingTableTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "requests.csv"
        self.rows = [
            {"request_index": "1", "arrival_id": "a", "selected_provider": "ali_fc", "cost_cny": "1",
             "fc_cost_cny": "1", "agentrun_cost_cny": "3", "routing_model_cost_cny": "0.1",
             "routing_cost_complete": "True"},
            {"request_index": "2", "arrival_id": "b", "selected_provider": "ali_fc", "cost_cny": "4",
             "fc_cost_cny": "4", "agentrun_cost_cny": "2", "routing_model_cost_cny": "0.2",
             "routing_cost_complete": "True"},
        ]

    def write_rows(self, rows=None):
        rows = self.rows if rows is None else rows
        with self.source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_final_cost_includes_retrieval_accuracy_excludes_it_and_gains_can_be_negative(self):
        self.write_rows()
        summary = summarize(self.source)
        self.assertEqual(summary, summarize(self.source))
        self.assertEqual([Decimal(s["total_cost_cny"]) for s in summary["strategies"]],
                         [Decimal(5), Decimal(5), Decimal(5), Decimal("5.3")])
        self.assertEqual([s["correct"] for s in summary["strategies"]], [1, 1, 1, 1])
        self.assertEqual([c["cost_reduction_pct"] for c in summary["comparisons"]], [-6, -6, -6])
        _, rows = table_cells(summary)
        self.assertEqual(rows[0][-1], "-6.00–-6.00%")
        self.assertEqual(rows[1][-1], "0.00–0.00 pp")
        self.assertEqual(table_cells(summary, accuracy_gain="pct")[1][1][-1], "0.00–0.00%")

    def test_provider_extension_changes_random_fixed_columns_and_global_oracle(self):
        providers = (*DEFAULT_PROVIDERS, ("aws_lambda", "Fixed Lambda", "lambda_cost_cny"),
                     ("aws_agentcore", "Fixed AgentCore", "agentcore_cost_cny"))
        for row in self.rows:
            row.update(lambda_cost_cny="0", agentcore_cost_cny="9")
        self.write_rows()
        summary = summarize(self.source, providers)
        self.assertEqual([s["label"] for s in summary["strategies"]],
                         ["Random", "Fixed FC", "Fixed AgentRun", "Fixed Lambda", "Fixed AgentCore", "Wabber"])
        self.assertEqual([s["correct"] for s in summary["strategies"]], [0, 0, 0, 2, 0, 0])
        self.assertEqual(table_cells(summary)[1][0][-1], "N/A")
        self.assertEqual(table_cells(summary, accuracy_gain="pct")[1][1][-1], "N/A")
        self.assertEqual(table_cells(summary)[1][1][-1], "-100.00–0.00 pp")
        output = self.root / "four-platform"
        plot(self.source, output, providers, accuracy_gain="pct")
        svg = output.with_suffix(".svg").read_text()
        self.assertIn("Fixed Lambda", svg)
        self.assertIn("Fixed AgentCore", svg)

    def test_ties_zero_cost_and_relative_gains(self):
        tied = [{**r, "cost_cny": "0", "fc_cost_cny": "0", "agentrun_cost_cny": "0",
                 "routing_model_cost_cny": "0"} for r in self.rows]
        self.write_rows(tied)
        summary = summarize(self.source)
        self.assertEqual([s["accuracy_pct"] for s in summary["strategies"]], [100] * 4)
        self.assertEqual(table_cells(summary)[1][0][-1], "N/A")
        self.rows[1].update(selected_provider="ali_agentrun", cost_cny="2")
        self.write_rows()
        summary = summarize(self.source)
        self.assertEqual(summary["comparisons"][0]["accuracy_gain_pp"], 50)
        self.assertEqual(summary["comparisons"][0]["accuracy_gain_pct"], 100)

    def test_rejects_invalid_costs_pairing_and_incomplete_routing(self):
        changes = [{"fc_cost_cny": value} for value in ("", "NaN", "Infinity", "-1", "null")]
        changes += [{"selected_provider": "unknown"}, {"cost_cny": "2"}, {"request_index": "2"},
                    {"arrival_id": ""}, {"routing_cost_complete": "False"}]
        for change in changes:
            with self.subTest(change=change):
                self.write_rows([{**self.rows[0], **change}, self.rows[1]])
                with self.assertRaises(ValueError):
                    summarize(self.source)
        self.write_rows([self.rows[0], {**self.rows[1], "arrival_id": "a"}])
        with self.assertRaises(ValueError):
            summarize(self.source)
        self.write_rows([])
        with self.assertRaises(ValueError):
            summarize(self.source)
        self.source.write_text("request_index,arrival_id\n1,a\n")
        with self.assertRaises(ValueError):
            summarize(self.source)
        self.write_rows()
        with self.source.open("a") as stream:
            stream.write("3,missing,fields\n")
        with self.assertRaises(ValueError):
            summarize(self.source)
        for providers in (DEFAULT_PROVIDERS[:1], DEFAULT_PROVIDERS * 2,
                          (DEFAULT_PROVIDERS[0], ("other", "Random", "other_cost"))):
            with self.assertRaises(ValueError):
                summarize(self.source, providers)

    def test_renders_exports_escapes_labels_and_preserves_outputs(self):
        self.write_rows()
        output = self.root / "paper" / "table"
        paths = plot(self.source, output)
        self.assertEqual({p.suffix for p in paths}, {".pdf", ".svg", ".png", ".tex", ".html", ".json"})
        for path in paths:
            self.assertGreater(path.stat().st_size, 100)
        svg = output.with_suffix(".svg").read_text()
        self.assertIn("5.300000", svg)
        self.assertIn("Wabber gain", svg)
        saved = json.loads(output.with_suffix(".json").read_text())
        self.assertEqual(saved["accuracy_gain_unit"], "pp")
        headers, rows = table_cells(saved)
        headers[1] = "A&B_1%"
        tex = latex_table(headers, rows, saved)
        self.assertIn(r"A\&B\_1\%", tex)
        self.assertIn(r"\textbf{50.00\%}", tex)
        before = [path.read_bytes() for path in paths]
        with self.assertRaises(FileExistsError):
            plot(self.source, output)
        self.assertEqual(before, [path.read_bytes() for path in paths])


if __name__ == "__main__":
    unittest.main()
