import os
import unittest
from pathlib import Path
from unittest.mock import patch

from atsuite.gcp.auth import cloud_run_auth
from atsuite.gcp.fc import GCPFC
from atsuite.pipeline import resolve_benchmark, target_image_tag


class WabberGCPTests(unittest.TestCase):
    @patch.dict(os.environ, GCP_RUNTIME_SERVICE_ACCOUNT="runtime@example.test",
                GCP_IMAGE_PREFIX="us-east4-docker.pkg.dev/test/wabber")
    def test_private_targets(self):
        services = set()
        for provider, kind in (("gcp_faas", "function"), ("gcp_mcp", "mcp")):
            path = Path(__file__).resolve().parents[1] / "benchmarks/E3Tools/config" / (provider + ".json")
            plan = resolve_benchmark(path, provider)
            target, = plan.targets.values()
            tag = target_image_tag(plan.bench_name, target)
            fn = GCPFC(target.name, [], tag, "test", "us-east4", typ=kind)
            with patch("atsuite.gcp.fc.run") as run, patch.object(fn, "_get_service_url"):
                fn.deploy()
            cmd = run.call_args.args[0]
            services.add(cmd[3])
            self.assertNotIn("--allow-unauthenticated", cmd)
            self.assertEqual(cmd[cmd.index("--service-account") + 1], "runtime@example.test")
            self.assertEqual(cmd[cmd.index("--min-instances") + 1], "0")
            self.assertEqual("--session-affinity" in cmd, kind == "mcp")
            self.assertEqual(cmd[cmd.index("--image") + 1], f"us-east4-docker.pkg.dev/test/wabber/{tag}:latest")
        self.assertEqual(len(services), 2)

    @patch.dict(os.environ, GCP_RUNTIME_SERVICE_ACCOUNT="runtime@example.test")
    def test_other_origins_receive_no_google_auth(self):
        for url in ("http://a.run.app", "https://a.run.app.invalid", "https://example.org/a.run.app"):
            self.assertIsNone(cloud_run_auth(url))
