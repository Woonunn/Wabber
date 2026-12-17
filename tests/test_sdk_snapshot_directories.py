"""FaaS snapshots retain empty directories across isolated invocations."""

import os
import tempfile
import unittest
from unittest.mock import patch

from atsuite_sdk.state import StateRuntime


class SnapshotDirectoryTests(unittest.TestCase):
    def test_file_permissions_and_mtime_survive_isolated_invocations(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "ATSUITE_RUNTIME": "function", "PROVIDER": "", "ATSUITE_SESSION_ROOT": root,
        }):
            runtime = StateRuntime()
            modified = 1700000000123456789
            with runtime.execution("tool", "request", "rw"):
                path = runtime.session_path("code.py")
                path.write_text("original")
                path.chmod(0o664)
                os.utime(path, ns=(modified, modified))
            with runtime.execution("tool", "request", "r"):
                path = runtime.session_path("code.py")
                self.assertEqual(path.stat().st_mode & 0o777, 0o664)
                self.assertEqual(path.stat().st_mtime_ns, modified)
                self.assertEqual(path.read_text(), "original")
            with self.assertRaises(ValueError):
                runtime._restore_files("request", {"bad": ""}, file_metadata={
                    "bad": {"mode": 0o4777, "mtime_ns": modified}})

    def test_empty_directory_survives_next_invocation(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "ATSUITE_RUNTIME": "function", "PROVIDER": "", "ATSUITE_SESSION_ROOT": root,
        }):
            runtime = StateRuntime()
            with runtime.execution("tool", "request", "rw"):
                runtime.session_path("empty/nested").mkdir(parents=True)
            with runtime.execution("tool", "request", "rw"):
                runtime.session_path("empty/nested/result.txt").write_text("preserved")
            with runtime.execution("tool", "request", "r"):
                self.assertEqual(runtime.session_path("empty/nested/result.txt").read_text(), "preserved")
            with runtime.execution("tool", "other", "r"):
                self.assertFalse(runtime.session_path("empty").exists())

    def test_directory_traversal_is_rejected_and_old_snapshots_work(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "ATSUITE_RUNTIME": "function", "PROVIDER": "", "ATSUITE_SESSION_ROOT": root,
        }):
            runtime = StateRuntime()
            runtime._restore_files("request", {})
            with self.assertRaises(ValueError):
                runtime._restore_files("request", {}, ["../escape"])


if __name__ == "__main__":
    unittest.main()
