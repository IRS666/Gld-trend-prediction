import unittest

import numpy as np
import pandas as pd

from src.evaluate import classification_metrics, select_threshold


class EvaluationTests(unittest.TestCase):
    def test_threshold_is_selected_from_requested_grid(self) -> None:
        y = pd.Series([0, 0, 1, 1])
        probability = np.array([0.1, 0.4, 0.6, 0.9])
        threshold, search = select_threshold(y, probability, 0.3, 0.7, 5)
        self.assertIn(threshold, search["threshold"].tolist())
        self.assertTrue(0.3 <= threshold <= 0.7)

    def test_classification_metrics_include_required_outputs(self) -> None:
        metrics = classification_metrics(
            pd.Series([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5
        )
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])


if __name__ == "__main__":
    unittest.main()
