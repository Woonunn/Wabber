"""Keep the new grading adapter strict about explicitly reported tensor names."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.e3.capture_codex_deepseek import compatible_solution_name
from experiments.e3 import dispatch_codex_deepseek as dispatcher


class ScientificAnswerTest(unittest.TestCase):
    def test_explicit_json_inside_prose(self):
        self.assertEqual(compatible_solution_name({"text": 'Solved and stored.\n```json\n{"solution_tensor":"X"}\n```'}, []), "X")

    def test_repeated_identical_name_is_unambiguous(self):
        self.assertEqual(compatible_solution_name({"text": '{"solution_tensor":"X"}\n{"solution_tensor":"X"}'}, []), "X")

    def test_conflicting_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            compatible_solution_name({"text": '{"solution_tensor":"X"}\n{"solution_tensor":"Y"}'}, [])

    def test_prose_does_not_invent_a_tensor_name(self):
        with self.assertRaises(ValueError):
            compatible_solution_name({"text": "The solution is probably X."}, [])

    def test_original_stored_svd_solution_fallback(self):
        calls = [{"tool_name": "scicom_solve_from_svd", "error": None,
                  "result": {"isError": False, "result": {"tensor_name": "X"}}}]
        self.assertEqual(compatible_solution_name({"text": "Finished."}, calls), "X")


class DispatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_total_and_scientific_limits_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "raw").mkdir()
            (output / "raw/plan.json").write_text("{}")
            (output / "manifest.json").write_text("{}")
            tasks = [{"id": str(i), "workload": "ScientificComputation" if i < 4 else "Filesystem"}
                     for i in range(18)]
            plan = {"tasks": tasks, "concurrency": 2, "numerical_threads": 2}
            active = {"total": 0, "science": 0, "peak_total": 0, "peak_science": 0}
            launch_order = []

            async def subprocess(*args, **kwargs):
                identity = args[args.index("--identity") + 1]
                task = next(t for t in tasks if t["id"] == identity)
                scientific = task["workload"] == "ScientificComputation"
                launch_order.append(task["workload"])

                class Child:
                    returncode = 0

                    async def wait(self):
                        active["total"] += 1
                        active["science"] += scientific
                        active["peak_total"] = max(active["peak_total"], active["total"])
                        active["peak_science"] = max(active["peak_science"], active["science"])
                        await asyncio.sleep(.02)
                        row = {**task, "success": True, "D_complete": True, "error": None,
                               "api_calls": 1, "D_api_s": 1, "S_total_MiB": 1}
                        (output / "raw/formal" / identity / "probe-result.json").write_text(json.dumps(row))
                        active["total"] -= 1
                        active["science"] -= scientific

                return Child()

            with patch.object(dispatcher.capture, "OUTPUT", output), \
                 patch.object(dispatcher.capture, "verify_plan", return_value=plan), \
                 patch.object(dispatcher.capture, "collect", return_value={}), \
                 patch.object(dispatcher, "events", return_value=[{"http_status": 200}]), \
                 patch.object(dispatcher.asyncio, "create_subprocess_exec", side_effect=subprocess), \
                 patch("builtins.print"):
                await dispatcher.run(8, 2)
            self.assertEqual(active["peak_total"], 8)
            self.assertEqual(active["peak_science"], 2)
            self.assertEqual(len(list((output / "raw/formal").glob("*/probe-result.json"))), 18)
            scientific_launches = [i for i, name in enumerate(launch_order) if name == "ScientificComputation"]
            self.assertLess(scientific_launches[2], 16, "Scientific work must not wait behind the whole small-task queue")
            self.assertEqual(json.loads((output / "summary.json").read_text())["concurrency"], 8)


if __name__ == "__main__":
    unittest.main()
