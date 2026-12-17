"""Paired task comparisons must retain uncertainty for small samples."""

import unittest

from experiments.e3.compare_codex_llm_times import paired_ratio


class PairedRatioTest(unittest.TestCase):
    def test_consistently_longer_tasks_pass_the_declared_threshold(self):
        result = paired_ratio([2.] * 12)
        self.assertEqual(result["ci95"], [2., 2.])
        self.assertTrue(result["clearly_longer"])

    def test_small_difference_is_not_called_clearly_longer(self):
        self.assertFalse(paired_ratio([1.05] * 12)["clearly_longer"])

    def test_small_samples_do_not_claim_a_confidence_interval(self):
        result = paired_ratio([3., 3.])
        self.assertIsNone(result["ci95"])
        self.assertIsNone(result["clearly_longer"])


if __name__ == "__main__":
    unittest.main()
