"""Retirement removes obsolete task records while keeping official and other workloads."""

import unittest

from experiments.e3.purge_legacy_retail import is_retired_deployment, strip_retired


class RetireRetailTests(unittest.TestCase):
    def test_official_aws_deployment_is_preserved_inside_mixed_cohort(self):
        self.assertFalse(is_retired_deployment('Retail:aws_lambda', {'name': 'e3codexaws-retail-20261110-lambda'}))
        self.assertTrue(is_retired_deployment('Retail:aws_lambda', {'name': 'e3dshaws-retail-20261111-lambda'}))
        self.assertFalse(is_retired_deployment('Retail:ali_fc', {'name': 'e3dsh-retail-official61-20261111-fc'}))

    def test_removes_rows_references_and_namespaced_keys(self):
        data = {"rows": [{"task": "retail-easy-001", "workload": "Retail", "prompt": "old"},
                         {"task": "retail-official-1", "workload": "Retail", "prompt": "keep"},
                         {"task": "filesystem-easy-001", "workload": "Filesystem"}],
                "evidence": {"dsh--retail-easy-001": 4, "retail-official-1": 5}}
        result = strip_retired(data)
        self.assertEqual([r['task'] for r in result['rows']], ['retail-official-1', 'filesystem-easy-001'])
        self.assertEqual(result['evidence'], {'retail-official-1': 5})
        self.assertEqual(result['rows'][0]['prompt'], 'keep')
        self.assertEqual(strip_retired({'tasks': [{'id': 'dsh--retail-easy-010'}]} )['tasks'], [])


if __name__ == '__main__':
    unittest.main()
