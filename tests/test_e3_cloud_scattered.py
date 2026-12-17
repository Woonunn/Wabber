"""Keep archived access denials portable without granting filesystem access."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

from experiments.e3.cloud_replay_scattered import PREVIOUS, ROOT, denied_paths_only


class ScatteredCloudTests(unittest.TestCase):
    def test_real_filesystem_errors_keep_captured_paths_without_enabling_access(self):
        code = """
from experiments.e3 import cloud_replay_tools as tools
result = tools.replay_tool(name='create_directory', arguments={'path':'${WORKSPACE}/missing/child'}, uid='test')
assert result['status'] == 'error', result
assert result['error'] == 'Parent directory does not exist: ${WORKSPACE}/missing', result
result = tools.replay_tool(name='get_file_info', arguments={'path':'/outside/secret'}, uid='test')
assert result['status'] == 'error', result
assert result['error'] == 'Access denied - path outside allowed directories: /outside/secret not in ${WORKSPACE}', result
"""
        for runtime in ("function", "mcp"):
            with self.subTest(runtime=runtime), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                    env={**os.environ, "E3_REPLAY_PAYLOAD": str(PREVIOUS / "compact-image/replay"),
                         "E3_REPLAY_WORKLOAD": "Filesystem", "PROVIDER": "", "ATSUITE_RUNTIME": runtime,
                         "ATSUITE_SESSION_ROOT": directory, "ATSUITE_ALLOW_STATE_BOOTSTRAP": "false"})
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_valid_paths_rebind_and_unobserved_outside_paths_fail(self):
        self.assertEqual(denied_paths_only({"path": "/old/a"}, "/old", "${WORKSPACE}", set()),
                         {"path": "${WORKSPACE}/a"})
        for path in ("/other/secret", "/old/../secret"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                denied_paths_only({"path": path}, "/old", "${WORKSPACE}", set())

    def test_only_exact_captured_denial_retains_its_rejected_arguments(self):
        args = {"path": "/outside/missing"}
        rejected = {json.dumps(args, sort_keys=True)}
        self.assertEqual(denied_paths_only(args, "/old", "${WORKSPACE}", rejected), args)
        with self.assertRaises(ValueError):
            denied_paths_only({"path": "/outside/other"}, "/old", "${WORKSPACE}", rejected)


if __name__ == "__main__":
    unittest.main()
