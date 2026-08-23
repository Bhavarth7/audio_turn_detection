import unittest

import numpy as np

from turn_detection.baseline import preprocess_audio, predict_turn


class TurnDetectorTests(unittest.TestCase):
    def test_resamples_and_keeps_last_eight_seconds(self):
        source_rate = 8_000
        audio = np.linspace(-0.2, 0.2, source_rate * 10, dtype=np.float32)
        processed, rate, original_duration = preprocess_audio((source_rate, audio))
        self.assertEqual(rate, 16_000)
        self.assertEqual(len(processed), 16_000 * 8)
        self.assertAlmostEqual(original_duration, 10.0)

    def test_stereo_is_downmixed(self):
        stereo = np.column_stack([np.ones(16_000), -np.ones(16_000)]).astype(np.float32)
        processed, _, _ = preprocess_audio((16_000, stereo))
        self.assertTrue(np.allclose(processed, 0.0))

    def test_prediction_contract(self):
        rate = 16_000
        t = np.arange(rate * 2) / rate
        tone = (0.25 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        audio = np.concatenate([tone, np.zeros(rate // 2, dtype=np.float32)])
        result = predict_turn((rate, audio), threshold=0.7)
        self.assertIn(result.decision, {"COMPLETE", "INCOMPLETE"})
        self.assertAlmostEqual(result.p_complete + result.p_incomplete, 1.0, places=3)
        self.assertEqual(result.backend, "acoustic-heuristic-v0")

    def test_rejects_silence(self):
        with self.assertRaisesRegex(ValueError, "No clear speech"):
            predict_turn((16_000, np.zeros(16_000, dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()
