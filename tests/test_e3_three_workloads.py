"""Three-workload replacement preserves old arrivals and original agent settings."""

import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock, patch

from experiments.e3.capture_model import _capture
from experiments.e3.three_workloads import WORKLOADS, assign_arrivals
from experiments.e3.three_workloads import state_observation
from atsuite.tracing.storage import write_json


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        for i in range(54):
            for workload in ("DataSciBench", *WORKLOADS):
                if workload != "DataSciBench" and i == 53:
                    continue
                number = len(self.requests)
                self.requests.append({"arrival_id": str(number), "relative_arrival_ms": str(number),
                                      "source_partition": "original-partition", "original_timestamp_utc": str(number),
                                      "task": workload + str(i), "workload": workload})
        self.additions = [{"id": workload + "-new-" + str(i), "workload": workload}
                          for workload in WORKLOADS for i in range(18)]

    def test_only_datasci_assignments_change_and_three_counts_are_exactly_71(self):
        original = copy.deepcopy(self.requests)
        result = assign_arrivals(self.requests, self.additions, 9)
        self.assertEqual(Counter(r["workload"] for r in result), dict.fromkeys(WORKLOADS, 71))
        self.assertEqual(self.requests, original)
        self.assertEqual(result, assign_arrivals(self.requests, self.additions, 9))
        for before, after in zip(original, result):
            if before["workload"] != "DataSciBench":
                self.assertEqual(before, after)
            self.assertEqual({k: v for k, v in before.items() if k not in {"task", "workload"}},
                             {k: v for k, v in after.items() if k not in {"task", "workload"}})
        self.assertEqual(len({r["task"] for r in result}), 213)

    def test_incomplete_replacements_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "18 new requests"):
            assign_arrivals(self.requests, self.additions[:-1], 9)


class StateObservationTests(unittest.TestCase):
    def test_failed_body_keeps_reads_and_writes_and_missing_measurements_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = {"id": "one", "workload": "TravelPlanner", "trace": str(root)}
            trace = {"schema_version": 1, "request_id": "request", "session_id": "session", "spans": [
                {"id": "session", "kind": "session", "name": "request", "start_ns": 0,
                 "end_ns": 2_000_000_000, "duration_s": 2, "status": "error", "metadata": {}},
                {"id": "tool", "kind": "tool", "name": "write", "start_ns": 0,
                 "end_ns": 1_000_000_000, "duration_s": 1, "status": "error", "metadata": {
                     "logical_state": {"complete": True}, "state_accesses": [
                         {"object_id": "note", "operation": "read", "bytes": 5},
                         {"object_id": "note", "operation": "write", "bytes": 7}]}}]}
            write_json(root / "trace.json", trace)
            row = state_observation(root, capture)
            self.assertEqual((row["read_bytes"], row["write_bytes"], row["state_bytes"]), (5, 7, 12))
            trace["spans"][1]["metadata"] = {}
            write_json(root / "trace.json", trace)
            with self.assertRaisesRegex(ValueError, "Missing complete state"):
                state_observation(root, capture)


class OriginalModelCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_original_model_and_mounts_new_scientific_inputs_without_datasci_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            support, output = root / "local-capture", root / "output"
            support.mkdir()
            output.mkdir()
            (support / "tool_service.py").write_text("# fixture")
            (root / "plan.json").write_text("{}")
            config = {"model": {"name": "deepseek-flash", "thinking": "disabled", "seed": 17,
                                 "max_tokens": 4096, "retries": 0}, "max_iterations": 12}
            old = {"new": {"trace": "original-reference", "actual_agent_config": copy.deepcopy(config)}}
            plan = {"tasks": [{"id": "new", "task_id": "problem", "workload": "ScientificComputation",
                               "manifest": "task.json"}], "requests": []}

            # The network name is derived from the policy hash; return it dynamically for readback.
            commands = []

            async def docker(*args, **kwargs):
                commands.append(args)
                if args[:2] == ("docker", "inspect"):
                    network = next(call[4] for call in commands if call[:3] == ("docker", "network", "create"))
                    return json.dumps([{"NetworkSettings": {"Networks": {network: {"IPAddress": "172.20.0.2"}}}}])
                return ""

            captured = AsyncMock()
            with (patch("experiments.e3.capture_model.command", docker),
                  patch("experiments.e3.capture_model.ready", AsyncMock()),
                  patch("experiments.e3.capture_model.run", captured),
                  patch("experiments.e3.capture_model.outcome", return_value={
                      "capture_status": "complete", "task_status": "complete", "request_id": "fresh"})):
                result = await _capture(plan, old, root, output, None, 2)
            self.assertEqual(result["summary"]["capture_status"], {"complete": 1})
            self.assertEqual(captured.call_args.args[1]["model"], config["model"])
            self.assertEqual(old["new"]["actual_agent_config"], config)
            self.assertTrue(any(str(root / "runtime-inputs/scientific") in str(call) for call in commands))
            self.assertFalse(any("wabber-independent-datasci:local" in call for call in commands))


if __name__ == "__main__":
    unittest.main()
