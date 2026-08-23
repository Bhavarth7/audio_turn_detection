import unittest

import numpy as np

from app import analyze


class AppContractTests(unittest.TestCase):
    def test_analyze_returns_decision_and_threshold(self):
        sample_rate = 16_000
        t = np.arange(sample_rate * 2) / sample_rate
        tone = (0.25 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        samples = np.concatenate([tone, np.zeros(sample_rate // 2, dtype=np.float32)])
        _, details = analyze((sample_rate, samples), 0.70, "Heuristic")
        self.assertIn(details["decision"], {"COMPLETE", "INCOMPLETE"})
        self.assertEqual(details["threshold"], 0.70)
        self.assertIn("p_complete", details)


if __name__ == "__main__":
    unittest.main()
