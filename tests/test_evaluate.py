import unittest

from turn_detection.metrics import endpoint_metrics, select_threshold, slice_metrics


class EvaluationTests(unittest.TestCase):
    def test_endpoint_metrics(self):
        records = [
            {"label": 0, "p_complete": 0.1},
            {"label": 0, "p_complete": 0.8},
            {"label": 1, "p_complete": 0.9},
            {"label": 1, "p_complete": 0.4},
        ]
        report = endpoint_metrics(records, 0.5)
        self.assertEqual(report["confusion"], {"tp": 1, "tn": 1, "fp": 1, "fn": 1})
        self.assertEqual(report["false_completion_rate"], 0.5)
        self.assertEqual(report["endpoint_recall"], 0.5)
        self.assertEqual(report["balanced_accuracy"], 0.5)

    def test_constrained_threshold_selection(self):
        records = [
            {"label": 0, "p_complete": 0.1},
            {"label": 0, "p_complete": 0.4},
            {"label": 1, "p_complete": 0.6},
            {"label": 1, "p_complete": 0.9},
        ]
        selection = select_threshold(records, 0.0, thresholds=[0.4, 0.41, 0.7])
        self.assertEqual(selection["selected"]["threshold"], 0.41)
        self.assertEqual(selection["selected"]["endpoint_recall"], 1.0)

    def test_slice_metrics(self):
        records = [
            {"label": 0, "p_complete": 0.1, "language_mode": "hi"},
            {"label": 1, "p_complete": 0.9, "language_mode": "hi"},
            {"label": 0, "p_complete": 0.2, "language_mode": "en"},
        ]
        report = slice_metrics(records, 0.5, fields=["language_mode"])
        self.assertEqual(report["language_mode"]["hi"]["num_records"], 2)
        self.assertEqual(report["language_mode"]["en"]["num_records"], 1)
        self.assertIsNone(report["language_mode"]["en"]["endpoint_recall"])
        self.assertIsNone(report["language_mode"]["en"]["balanced_accuracy"])


if __name__ == "__main__":
    unittest.main()
