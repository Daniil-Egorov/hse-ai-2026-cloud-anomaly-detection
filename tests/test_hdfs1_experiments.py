"""Numerical, feature-leakage, and selection-contract tests."""
import tempfile
from pathlib import Path
import unittest
import json

import joblib

import numpy as np
import pandas as pd
from scipy import sparse

from util.hdfs1_experiments import (
    BM25Transformer, best_f1_threshold, best_fbeta_threshold, build_feature_set, development_partition,
    documents, feature_transformer, make_model, metric_row, run_search, restore_model_params,
)
from util.hdfs1_error_analysis import matching_training_labels


class FeatureTests(unittest.TestCase):
    def test_class_weights_round_trip_through_json(self):
        params = {'model__C': 10, 'model__class_weight': {0: 1, 1: 10}}
        saved = json.loads(json.dumps(params))
        restored = restore_model_params(saved)
        self.assertEqual(restored, params)
        X = sparse.csr_matrix([[1., 0.], [0., 1.]] * 10)
        make_model('logreg').set_params(**restored).fit(X, [0, 1] * 10)

    def test_f2_threshold_prioritizes_recall_and_metric_matches_formula(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1])
        scores = np.array([.9, .8, .75, .7, .65, .6, .55, .5, .4])
        self.assertEqual(best_f1_threshold(y, scores), .8)
        self.assertEqual(best_fbeta_threshold(y, scores, beta=2), .4)
        result = metric_row(y, scores, .4, beta=2)
        self.assertAlmostEqual(result['fbeta'], .8)
        self.assertEqual(result['beta'], 2)
        self.assertEqual(result['recall'], 1.)
        with self.assertRaises(ValueError):
            best_fbeta_threshold(y, scores, beta=-1)

    def test_error_context_separates_ambiguity_from_unseen_vectors(self):
        X = sparse.csr_matrix([[1., 0.], [1., 0.], [0., 2.]])
        validation = sparse.csr_matrix([[1., 0.], [0., 2.], [3., 0.]])
        result = matching_training_labels(X, [0, 1, 1], validation)
        self.assertEqual(result.values.tolist(), [[1, 1], [0, 1], [0, 0]])

    def test_bm25_formula_and_frozen_statistics(self):
        X = sparse.csr_matrix([[2., 0.], [1., 1.]])
        model = BM25Transformer(k1=1.5, b=.75).fit(X)
        expected_idf = np.log1p(np.array([.5 / 2.5, 1.5 / 1.5]))
        expected = np.array([[expected_idf[0] * 2 * 2.5 / 3.5, 0],
                             [expected_idf[0], expected_idf[1]]])
        np.testing.assert_allclose(model.transform(X).toarray(), expected)
        before = model.idf_.copy()
        average = model.avg_length_
        # A long unseen document changes only its own TF/length weighting.
        transformed = model.transform(sparse.csr_matrix([[100., 1.], [0., 0.]]))
        np.testing.assert_array_equal(model.idf_, before)
        self.assertEqual(model.avg_length_, average)
        self.assertTrue(np.isfinite(transformed.data).all())
        self.assertEqual(transformed[1].nnz, 0)
        with self.assertRaises(ValueError):
            model.transform(sparse.csr_matrix([[1., 2., 3.]]))

    def test_order_and_no_validation_vocabulary_leakage(self):
        fit = ["E1 E2 E2 E3", "E1 E3 E2 E2"]
        uni = feature_transformer("counts")
        X = uni.fit_transform(fit).toarray()
        np.testing.assert_array_equal(X[0], X[1])
        bi = feature_transformer("counts_bigrams")
        XB = bi.fit_transform(fit).toarray()
        self.assertFalse(np.array_equal(XB[0], XB[1]))
        bi.transform(["SECRET E1"])
        self.assertNotIn("SECRET", bi.get_feature_names_out())
        self.assertEqual(uni.get_feature_names_out().tolist(), ["E1", "E2", "E3"])
        np.testing.assert_array_equal(X[0], [1, 2, 1])

    def test_inner_partition_preserves_outer_test(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "data/hdfs1/processed"
            p.mkdir(parents=True)
            rows = pd.DataFrame({"block_id": [f"blk_{i}" for i in range(25)],
                "original_label": ["Normal"] * 10 + ["Anomaly"] * 10 + ["Normal"] * 5,
                "label": [0] * 10 + [1] * 10 + [0] * 5,
                "split": ["train"] * 20 + ["test"] * 5})
            rows.to_parquet(p / "split_assignments.parquet", index=False)
            partition = development_partition(directory)
            self.assertEqual(partition.role.value_counts().to_dict(), {"fit": 16, "test": 5, "validation": 4})
            self.assertEqual(partition.loc[20:, "role"].tolist(), ["test"] * 5)
            self.assertTrue((partition.loc[partition.role.eq("fit"), "split"] == "train").all())

    def test_threshold_uses_scores_and_metrics_handle_majority(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .2, .3, .4])
        threshold = best_f1_threshold(y, scores)
        self.assertEqual(threshold, .3)
        self.assertEqual(metric_row(y, scores, threshold)["f1"], 1.)
        dummy = metric_row(y, np.zeros(4))
        self.assertEqual(dummy["average_precision"], .5)
        self.assertEqual(dummy["roc_auc"], .5)
        self.assertEqual(dummy["f1"], 0.)

    def test_each_model_accepts_sparse_features(self):
        X = sparse.csr_matrix([[0., 1.], [0., 2.], [1., 0.], [2., 0.]] * 20)
        y = np.array([0, 0, 1, 1] * 20)
        for kind in ["logreg", "tree", "lightgbm"]:
            with self.subTest(kind=kind):
                model = make_model(kind).fit(X, y)
                p = model.predict_proba(X)[:, 1]
                self.assertEqual(p.shape, y.shape)
                self.assertTrue(np.all((0 <= p) & (p <= 1)))

    def test_search_does_not_refit_scaler_on_validation(self):
        # A supervised integration test: the selected model must still be fitted
        # on fit rows only, not GridSearchCV's combined fit+validation matrix.
        with tempfile.TemporaryDirectory() as directory:
            exp = Path(directory) / "data/hdfs1/experiments"
            (exp / "prepared").mkdir(parents=True)
            (exp / "prepared/manifest.json").write_text("{}", encoding="utf-8")
            fit = pd.DataFrame({"block_id": [f"blk_{i}" for i in range(20)],
                "event_ids": [["E1"]] * 10 + [["E2", "E2"]] * 10,
                "label": [0] * 10 + [1] * 10, "n_events": [1] * 10 + [2] * 10})
            val = pd.DataFrame({"block_id": ["blk_20", "blk_21"],
                "event_ids": [["E1"] * 10, ["E2"] * 10], "label": [0, 1], "n_events": [10, 10]})
            build_feature_set(directory, "counts", fit, val)
            result = run_search(directory, "logreg", "counts", {"model__C": [1.0]})
            out = exp / "runs/logreg__counts"
            model = joblib.load(out / "model.joblib")
            self.assertEqual(model.named_steps["scale"].n_samples_seen_, len(fit))
            predictions = pd.read_parquet(out / "validation_predictions.parquet")
            self.assertEqual(predictions.block_id.tolist(), val.block_id.tolist())
            self.assertEqual(result["average_precision"], 1.)
            self.assertEqual(result["selection_metric"], "fbeta")
            self.assertEqual(result["beta"], 2)
            self.assertFalse((Path(directory) / "data/hdfs1/processed/test.parquet").exists())


if __name__ == "__main__":
    unittest.main()
