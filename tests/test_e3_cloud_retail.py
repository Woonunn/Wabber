"""Check that replacement cohorts never mix old and new Retail points."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.e3.cloud_replay_retail import ROOT, merge_rows
from experiments.e3.workload_pilot import OUTPUT as PILOT


class RetailCloudTests(unittest.TestCase):
    def test_read_only_cloud_state_matches_the_captured_typed_database(self):
        code = """
from experiments.e3 import cloud_replay_tools as tools
tools.TASKS['read-only'] = {'workload': 'Retail', 'expected_final_state':
    {'sha256': '3ca5bd70e621602e23d909c87f26224a1a486e75955d8a6da53721ec224b23dc'}}
assert tools.replay_initialize.execute_from_dict({'task':'read-only','uid':'readonly'})['initialized']
user = next(iter(tools.retail_state.db['users']))
result = tools.replay_tool(name='get_user_details', arguments={'user_id':user}, uid='readonly')
assert result['status'] == 'ok', result
assert tools.replay_verify.execute_from_dict({'task':'read-only','uid':'readonly'})['ok']
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "replay"
            payload.mkdir()
            upstream = PILOT / "sources/tau2-bench"
            (payload / "deps").symlink_to(PILOT / "deps")
            (payload / "tau2").symlink_to(upstream / "src/tau2")
            (payload / "tau-data").symlink_to(upstream / "data")
            (payload / "retail-db.json").symlink_to(upstream / "data/tau2/domains/retail/db.json")
            (payload / "tasks.json").write_text("{}")
            for runtime in ("function", "mcp"):
                with self.subTest(runtime=runtime):
                    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                        env={**os.environ, "E3_REPLAY_PAYLOAD": str(payload),
                             "E3_REPLAY_WORKLOAD": "Retail", "PROVIDER": "", "ATSUITE_RUNTIME": runtime,
                             "ATSUITE_SESSION_ROOT": str(root / runtime), "ATSUITE_ALLOW_STATE_BOOTSTRAP": "false"})
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_replace_all_old_retail_and_preserve_other_workloads(self):
        kept = [{"key": f"keep-{i}", "workload": "Filesystem"} for i in range(278)]
        old = kept + [{"key": f"old-{i}", "workload": "Retail"} for i in range(142)]
        new = [{"key": f"new-{i}", "workload": "Retail"} for i in range(116)]
        self.assertEqual(merge_rows(old, new), kept + new)
        with self.assertRaises(AssertionError):
            merge_rows(old, new[:-1])
        with self.assertRaises(AssertionError):
            merge_rows(old, new[:-1] + new[:1])
        with self.assertRaises(AssertionError):
            merge_rows(old, [{**r, "workload": "Filesystem"} for r in new])


if __name__ == "__main__":
    unittest.main()
