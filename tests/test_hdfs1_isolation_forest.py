"""Isolation score orientation and training/selection boundary checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import IsolationForest

from util.hdfs1_isolation_forest import anomaly_scores, isolation_metrics, run_search


class IsolationForestTests(unittest.TestCase):
    def test_anomalies_have_larger_scores_and_brier_is_not_reported(self):
        rng = np.random.default_rng(42)
        fit = rng.normal(0, .1, (300, 2))
        model = IsolationForest(random_state=42, n_estimators=50).fit(fit)
        scores = anomaly_scores(model, [[0, 0], [20, 20]])
        self.assertGreater(scores[1], scores[0])
        metrics = isolation_metrics([0, 1], scores, scores.mean())
        self.assertEqual(metrics["fbeta"], 1.)
        self.assertEqual(metrics["roc_auc"], 1.)
        self.assertIsNone(metrics["brier"])

    def test_fit_does_not_receive_labels_and_search_never_opens_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature = root / "data/hdfs1/experiments/features/counts"
            feature.mkdir(parents=True)
            (feature / "metadata.json").write_text("{}")
            (root / "util").mkdir()
            (root / "util/hdfs1_experiments.py").write_text("# fixture")
            X = sparse.csr_matrix([[0., 0.], [0., .1], [.1, 0.], [.1, .1]] * 10)
            V = sparse.csr_matrix([[0., 0.], [4., 4.]])
            fit_rows = pd.DataFrame({"block_id": range(40), "label": [0, 1] * 20})
            val_rows = pd.DataFrame({"block_id": [100, 101], "label": [0, 1]})
            calls = []
            original = IsolationForest.fit

            def observed_fit(estimator, features, *args, **kwargs):
                calls.append((features.shape[0], args, kwargs))
                return original(estimator, features, *args, **kwargs)

            grid = {"n_estimators": [10], "max_samples": [16], "max_features": [1.]}
            with patch("util.hdfs1_isolation_forest.load_features", return_value=(X, V, fit_rows, val_rows)), \
                    patch.object(IsolationForest, "fit", observed_fit):
                result = run_search(root, "counts", grid)
            self.assertEqual(calls, [(40, (), {})])
            self.assertEqual(result["n_fit"], 40)
            self.assertEqual(result["n_eval"], 2)
            self.assertFalse((root / "data/hdfs1/experiments/isolation_forest/test").exists())
            predictions = pd.read_parquet(root / "data/hdfs1/experiments/isolation_forest/runs/counts/validation_predictions.parquet")
            self.assertAlmostEqual(result["fbeta"], isolation_metrics(
                val_rows.label, predictions.score, result["threshold"])["fbeta"])


if __name__ == "__main__":
    unittest.main()
