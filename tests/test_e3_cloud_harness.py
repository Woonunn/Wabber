"""Memory screening uses this Harness's complete request evidence, never zero fill."""

import unittest

from experiments.e3.cloud_replay_harness import request_memory_peak


class HarnessMemoryTests(unittest.TestCase):
    def setUp(self):
        self.receipt = {"initialize": {"provider_request_id": "i"}, "native_request_ids": ["t"],
                        "verification": {"provider_request_id": "v"}}
        self.index = {"i": [{"memoryusagemb": "100"}], "t": [{"memoryusagemb": "2900"}],
                      "v": [{"memoryusagemb": "3100"}]}

    def test_final_validation_peak_is_included(self):
        self.assertEqual(request_memory_peak(self.receipt, self.index), 3100)
        self.index["v"] = [{"memoryusagemb": "3008"}]
        self.assertEqual(request_memory_peak(self.receipt, self.index), 3008)

    def test_missing_invalid_or_negative_memory_is_unknown(self):
        for events in ([], [{"memoryusagemb": "null"}], [{"memoryusagemb": "NaN"}], [{"memoryusagemb": "-1"}]):
            self.index["v"] = events
            self.assertIsNone(request_memory_peak(self.receipt, self.index))


if __name__ == "__main__":
    unittest.main()
