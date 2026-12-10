"""Registry fixtures are temporary files; no production artifacts are read."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from util.ml_metrics import (
    ACTIVE_TEST_PROTOCOL, ACTIVE_VALIDATION_PROTOCOL, HISTORY_VALIDATION_PROTOCOL,
    collect_local, import_records, read_ledger, render_methods, render_results,
    sha256_file, update_registry, upsert_records, validate_record, write_ledger,
    render_research_summaries,
)


def sample_record(**changes):
    row = {"run_id": "alice_logreg_counts_holdout_v1", "author": "alice", "dataset": "HDFS_v1",
           "model": "logreg", "feature_set": "counts", "beta": 2, "fbeta": .8,
           "protocol_id": "alice_holdout_v1", "evaluation_scope": "holdout_validation",
           "stage": "validation", "score_origin": "reported_not_reproduced",
           "threshold_policy": "fixed_0.5", "threshold": .5,
           "notebook_path": "notebooks/ml/alice/research.ipynb",
           "source_artifacts": [{"path": "fixture.json", "sha256": "a" * 64}]}
    row.update(changes)
    return row


class MetricsRegistryTests(unittest.TestCase):
    def test_summary_selects_within_validation_and_does_not_rank_by_test_or_reference(self):
        rows = [
            sample_record(run_id="active_counts", author="wtislve", model="lightgbm",
                          protocol_id=ACTIVE_VALIDATION_PROTOCOL, status="current", fbeta=.90),
            sample_record(run_id="active_bm25", author="wtislve", model="lightgbm", feature_set="bm25",
                          protocol_id=ACTIVE_VALIDATION_PROTOCOL, status="current", fbeta=.92),
            sample_record(run_id="reference_cv", author="degorov42", stage="reference",
                          protocol_id="degorov42_5fold_cv_v1", evaluation_scope="cv_mean", fbeta=1.),
            sample_record(run_id="test_counts", author="wtislve", model="lightgbm", stage="test",
                          protocol_id=ACTIVE_TEST_PROTOCOL, evaluation_scope="outer_test",
                          status="exploratory", test_reused=True, fbeta=.99),
            sample_record(run_id="test_bm25", author="wtislve", model="lightgbm", feature_set="bm25",
                          stage="test", protocol_id=ACTIVE_TEST_PROTOCOL, evaluation_scope="outer_test",
                          status="exploratory", test_reused=True, fbeta=.40),
        ]
        with tempfile.TemporaryDirectory() as directory:
            render_research_summaries([validate_record(r) for r in rows], directory)
            text = (Path(directory) / "notebooks/ml/README.md").read_text(encoding="utf-8")
            self.assertIn("**LightGBM + BM25 по Drain: F₂ на test: 0.400000", text)
            self.assertIn("F₂ на validation: 0.920000", text)
            self.assertIn("F₂ на test: 0.400000", text)
            self.assertNotIn("F₂ на test: 0.990000", text)
            self.assertEqual(text.count("| Метод | F₂ |"), 2)
            self.assertNotIn("| Оценка |", text)
            self.assertTrue((Path(directory) / "notebooks/README.md").is_file())
            self.assertTrue((Path(directory) / "notebooks/ml/degorov42/README.md").is_file())
            self.assertTrue((Path(directory) / "notebooks/ml/wtislve/README.md").is_file())

    def test_team_summary_keeps_editorial_notes_and_labels_colleague_scores_as_validation(self):
        rows = [sample_record(run_id="time", author="RoMaIlIka", model="logreg",
                             feature_set="words_time", protocol_id="romailika_word_holdout_v1",
                             status="current", fbeta=.93),
                sample_record(run_id="svm", author="dmakger", model="linear_svm",
                              feature_set="words", protocol_id="rom_dem_word_holdout_v1",
                              status="current", fbeta=.94)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notebooks/ml/README.md"
            path.parent.mkdir(parents=True)
            path.write_text("<!-- team-notes:start -->\nHuman conclusion.\n<!-- team-notes:end -->", encoding="utf-8")
            for _ in range(2):
                render_research_summaries([validate_record(r) for r in rows], directory)
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.count("Human conclusion."), 1)
            self.assertIn("## RoMaIlIka", text)
            self.assertIn("## dmakger", text)
            self.assertEqual(text.count("Test-оценка не опубликована."), 2)
            self.assertIn("0.930000", text)
            self.assertIn("0.940000", text)
            self.assertNotIn("F₂ на test: 0.940000", text)

    def test_refresh_preserves_commit_only_for_identical_hashed_artifacts(self):
        known = validate_record(sample_record(source_commit="b" * 40))
        refreshed = upsert_records([known], [sample_record()])[0]
        self.assertEqual(refreshed["source_commit"], "b" * 40)
        changed = sample_record(source_artifacts=[{"path": "fixture.json", "sha256": "c" * 64}])
        self.assertIsNone(upsert_records([known], [changed])[0]["source_commit"])

    def test_validation_preserves_unknowns_and_rejects_bad_values(self):
        row = validate_record(sample_record())
        self.assertIsNone(row["precision"])
        self.assertIsNone(row["source_commit"])
        for changes in [{"fbeta": 1.1}, {"fbeta": float("nan")}, {"beta": 0},
                        {"beta": True}, {"n_fit": -1}, {"source_artifacts": []},
                        {"mcc": -1.1}, {"source_commit": "not-a-sha"}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_record(sample_record(**changes))

    def test_confusion_matrix_checks_beta_and_size(self):
        good = sample_record(fbeta=5 / 7, tn=1, fp=2, fn=0, tp=1, n_eval=4)
        validate_record(good)
        with self.assertRaises(ValueError):
            validate_record({**good, "fbeta": .5})
        with self.assertRaises(ValueError):
            validate_record({**good, "n_eval": 3})

    def test_upsert_is_stable_and_protocol_changes_need_new_id(self):
        initial = upsert_records([], [sample_record()])
        updated = upsert_records(initial, [sample_record(fbeta=.9)])
        self.assertEqual(len(updated), 1)
        self.assertEqual(updated[0]["fbeta"], .9)
        self.assertEqual(updated, upsert_records(updated, [sample_record(fbeta=.9)]))
        with self.assertRaises(ValueError):
            upsert_records(updated, [sample_record(protocol_id="different_split")])
        with self.assertRaises(ValueError):
            upsert_records(initial * 2, [])

    def test_jsonl_roundtrip_and_grouped_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = upsert_records([], [sample_record(), sample_record(
                run_id="bob_cv", author="bob", protocol_id="bob_cv_v1", evaluation_scope="cv_mean")])
            path = root / "metrics.jsonl"
            write_ledger(path, rows)
            first = path.read_bytes()
            reloaded = read_ledger(path)
            write_ledger(path, upsert_records(reloaded, rows))
            self.assertEqual(first, path.read_bytes())
            render_results(rows, root / "RESULTS.md")
            text = (root / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("## alice_holdout_v1", text)
            self.assertIn("## bob_cv_v1", text)
            self.assertIn("н/д", text)

    def test_reference_envelope_does_not_invent_test_or_secondary_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "reference.json"
            payload = {"source": {"author": "bob", "commit": "a" * 40,
                         "url": "https://example.org/notebook", "notebook_path": "notebooks/bob.ipynb"},
                "protocol": {"dataset": "HDFS_v1"}, "protocol_id": "bob_cv_v1", "runs": [{
                    "run_id": "bob_cv", "model": "logreg", "feature_set": "words", "beta": 2,
                    "fbeta": .993912, "fbeta_std": .000425, "score_rounded": True,
                    "evaluation_scope": "cv_mean", "stage": "reference", "n_fit": 460048,
                    "score_origin": "reported_not_reproduced"}]}
            path.write_text(json.dumps(payload), encoding="utf-8")
            row = import_records(path, root)[0]
            self.assertEqual(row["author"], "bob")
            self.assertEqual(row["source_commit"], "a" * 40)
            self.assertIsNone(row["n_test"])
            self.assertIsNone(row["precision"])
            self.assertIsNone(row["threshold"])
            self.assertIsNone(row["fbeta_at_0_5"])
            self.assertEqual(row["threshold_policy"], "reported_unspecified")
            self.assertTrue(row["score_rounded"])
            self.assertEqual(len(upsert_records([row], import_records(path, root))), 1)

    def test_historical_f2_uses_saved_predictions_at_original_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exp = root / "data/hdfs1/experiments"
            feature = exp / "features/counts"
            feature.mkdir(parents=True)
            (feature / "metadata.json").write_text(json.dumps({"fit_blocks": 8}), encoding="utf-8")
            old = exp / "history/ap_f1_v1/runs/logreg__counts"
            old.mkdir(parents=True)
            result = {"model": "logreg", "feature_set": "counts", "threshold": .65,
                      "selection_metric": "average_precision", "f1": 2 / 3,
                      "feature_metadata_sha256": sha256_file(feature / "metadata.json")}
            (old / "result.json").write_text(json.dumps(result), encoding="utf-8")
            pd.DataFrame({"label": [0, 0, 0, 1, 1], "score": [.1, .7, .8, .9, .95]}).to_parquet(
                old / "validation_predictions.parquet", index=False)
            rows = collect_local(root)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertAlmostEqual(row["fbeta"], 10 / 12)
            self.assertEqual(row["threshold"], .65)
            self.assertEqual(row["protocol_id"], HISTORY_VALIDATION_PROTOCOL)
            self.assertEqual(row["score_origin"], "retrospective_from_saved_predictions")
            self.assertEqual(row["selection_objective"], "average_precision")
            self.assertEqual(row["n_fit"], 8)
            self.assertEqual(row["n_eval"], 5)
            self.assertEqual(row["threshold_prediction_rule"], "score >= threshold")
            self.assertIsNone(row["grid_prediction_rule"])

    def test_current_commit_does_not_replace_historical_execution_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exp = root / "data/hdfs1/experiments"
            feature = exp / "features/counts"
            feature.mkdir(parents=True)
            (feature / "metadata.json").write_text(json.dumps({"fit_blocks": 99}), encoding="utf-8")
            old = exp / "history/ap_f1_v1/runs/logreg__counts"
            old.mkdir(parents=True)
            (exp / "history/ap_f1_v1/history.json").write_text(
                json.dumps({"source_commit": "68c9259"}), encoding="utf-8")
            result = {"model": "logreg", "feature_set": "counts", "threshold": .5,
                      "feature_metadata_sha256": "a" * 64}
            (old / "result.json").write_text(json.dumps(result), encoding="utf-8")
            pd.DataFrame({"label": [0, 1], "score": [.1, .9]}).to_parquet(
                old / "validation_predictions.parquet", index=False)
            row = collect_local(root, source_commit="b" * 40)[0]
            self.assertEqual(row["source_commit"], "68c9259")
            self.assertFalse(row["feature_metadata_verified"])
            self.assertIsNone(row["n_fit"])
            self.assertEqual(row["executed_feature_metadata_sha256"], "a" * 64)
            self.assertFalse(any(a["kind"] == "feature_metadata" for a in row["source_artifacts"]))
            self.assertTrue(any(a["kind"] == "historical_protocol" for a in row["source_artifacts"]))
            # A per-run historical commit is more specific than the archive fallback.
            result["source_commit"] = "c" * 40
            (old / "result.json").write_text(json.dumps(result), encoding="utf-8")
            self.assertEqual(collect_local(root, source_commit="b" * 40)[0]["source_commit"], "c" * 40)

    def test_reused_test_requires_exploratory_label(self):
        row = sample_record(run_id="reused_test", protocol_id=ACTIVE_TEST_PROTOCOL,
                            evaluation_scope="outer_test", stage="test")
        with self.assertRaises(ValueError):
            validate_record(row)
        validated = validate_record({**row, "status": "exploratory", "test_reused": True})
        self.assertTrue(validated["test_reused"])

    def test_active_record_discloses_grid_and_threshold_tie_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exp = root / "data/hdfs1/experiments"
            feature = exp / "features/counts"
            feature.mkdir(parents=True)
            (feature / "metadata.json").write_text(json.dumps({"fit_blocks": 12}), encoding="utf-8")
            active = exp / "runs/logreg__counts"
            active.mkdir(parents=True)
            result = {"model": "logreg", "feature_set": "counts", "threshold": .6,
                      "selection_metric": "fbeta", "beta": 2, "fbeta": 1.,
                      "fbeta_at_0_5": 5 / 6}
            (active / "result.json").write_text(json.dumps(result), encoding="utf-8")
            pd.DataFrame({"label": [0, 1], "score": [.5, .9]}).to_parquet(
                active / "validation_predictions.parquet", index=False)
            row = collect_local(root, source_commit="b" * 40)[0]
            self.assertEqual(row["source_commit"], "b" * 40)
            self.assertEqual(row["grid_prediction_rule"],
                             "estimator.predict (binary probability ties choose class 0)")
            self.assertEqual(row["threshold_prediction_rule"], "score >= threshold")
            self.assertAlmostEqual(row["fbeta_at_0_5"], 5 / 6)
            self.assertEqual(row["fbeta"], 1.)

    def test_methods_deltas_are_within_same_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [sample_record(run_id="a", author="wtislve", protocol_id=ACTIVE_VALIDATION_PROTOCOL,
                                  status="current", fbeta=.9),
                    sample_record(run_id="b", author="wtislve", protocol_id=ACTIVE_VALIDATION_PROTOCOL,
                                  status="current", feature_set="counts_bigrams", fbeta=.92),
                    sample_record(run_id="c", author="wtislve", protocol_id=ACTIVE_VALIDATION_PROTOCOL,
                                  status="current", feature_set="bm25", fbeta=.89),
                    sample_record(run_id="reference", protocol_id="bob_cv_v1", fbeta=1.)]
            path = Path(directory) / "METHODS.md"
            render_methods([validate_record(r) for r in rows], path)
            text = path.read_text(encoding="utf-8")
            self.assertIn("+0.020000", text)
            self.assertIn("-0.010000", text)
            self.assertNotIn("1.000000", text)
            self.assertNotIn("—", text)


if __name__ == "__main__":
    unittest.main()
