import unittest

from turn_detection.learned import learned_model_available, learned_model_metadata


class LearnedDetectorTests(unittest.TestCase):
    def test_artifact_and_metadata_are_available_after_training(self):
        self.assertTrue(learned_model_available())
        metadata = learned_model_metadata()
        self.assertEqual(metadata["backend"], "whisper-tiny-frozen-head-v1")
        self.assertGreaterEqual(metadata["threshold"], 0.5)
        self.assertLessEqual(metadata["threshold"], 0.99)


if __name__ == "__main__":
    unittest.main()
