"""Isolation Forest extension; preserves the existing supervised run artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import ParameterGrid

from util.hdfs1_experiments import (
    FEATURES, N_THREADS, SEED, best_fbeta_threshold, documents, experiment_root,
    load_features, metric_row, read_json, write_json,
)
from util.hdfs1_pipeline import digest_file

PARAM_GRID = {"n_estimators": [100, 300], "max_samples": [256, 4096],
              "max_features": [0.5, 1.0]}
NOTEBOOK = "notebooks/ml/wtislve/06_isolation_forest.ipynb"
TEST_PROTOCOL = "wtislve_outer_test_isolation_forest_f2_v1"


def anomaly_scores(model, X):
    """Higher means more anomalous; these scores are not probabilities."""
    return -model.score_samples(X)


def isolation_metrics(y, scores, threshold):
    result = metric_row(y, scores, threshold)
    result["brier"] = None  # Brier loss is not meaningful for uncalibrated anomaly scores.
    return result


def output_dir(root):
    return experiment_root(root) / "isolation_forest"


def run_search(root, feature_set, param_grid=None):
    """Fit on all inner-fit blocks, ignoring labels; select on validation only."""
    root = Path(root)
    out = output_dir(root) / "runs" / feature_set
    feature_dir = experiment_root(root) / "features" / feature_set
    signature = {"param_grid": param_grid or PARAM_GRID, "seed": SEED,
                 "training_scope": "all inner-fit blocks, no labels passed to fit",
                 "selection": "maximum validation F2 at score >= 0.5, then optimize threshold",
                 "feature_metadata_sha256": digest_file(feature_dir / "metadata.json"),
                 "experiment_code_sha256": digest_file(Path(__file__)),
                 "metrics_code_sha256": digest_file(root / "util/hdfs1_experiments.py")}
    if (out / "result.json").exists():
        cached = read_json(out / "result.json")
        if cached.get("search_signature") == signature and all((out / f).exists() for f in
                ("model.joblib", "validation_predictions.parquet", "search_results.csv")):
            print(f"Reusing Isolation Forest / {feature_set}", flush=True)
            return cached
    X_fit, X_val, fit_rows, val_rows = load_features(root, feature_set)
    X_fit = X_fit.astype(np.float32).tocsc()
    X_val = X_val.astype(np.float32).tocsr()
    start = time.perf_counter()
    search_rows = []
    best = None
    for params in ParameterGrid(param_grid or PARAM_GRID):
        model = IsolationForest(**params, contamination="auto", random_state=SEED, n_jobs=N_THREADS)
        model.fit(X_fit)  # Deliberately no y; anomalies remain in the fit population.
        scores = anomaly_scores(model, X_val)
        metrics = isolation_metrics(val_rows.label, scores, .5)
        search_rows.append({**params, **metrics})
        if best is None or metrics["fbeta"] > best[0]:
            best = (metrics["fbeta"], model, scores, params)
        print(f"Isolation Forest / {feature_set} / {params}: F2@0.5={metrics['fbeta']:.6f}", flush=True)
    _, model, scores, params = best
    threshold = best_fbeta_threshold(val_rows.label, scores)
    result = {"model": "isolation_forest", "feature_set": feature_set,
              "best_params": params, "search_signature": signature,
              "feature_metadata_sha256": signature["feature_metadata_sha256"],
              "experiment_code_sha256": signature["experiment_code_sha256"],
              "n_fit": len(fit_rows), "n_eval": len(val_rows),
              "fit_seconds": round(time.perf_counter() - start, 3),
              "fbeta_at_0_5": best[0], "selection_metric": "fbeta",
              **isolation_metrics(val_rows.label, scores, threshold)}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search_rows).to_csv(out / "search_results.csv", index=False)
    val_rows.assign(score=scores).to_parquet(out / "validation_predictions.parquet", index=False)
    joblib.dump(model, out / "model.joblib")
    write_json(out / "result.json", result)
    return result


def results_table(root):
    rows = [read_json(output_dir(root) / "runs" / feature / "result.json") for feature in FEATURES]
    return pd.DataFrame(rows).sort_values(["fbeta", "recall", "precision"], ascending=False).reset_index(drop=True)


def freeze_selection(root):
    rows = results_table(root)
    best = rows.iloc[0]
    selection = {"model": "isolation_forest", "feature_set": best.feature_set,
                 "best_params": best.best_params, "threshold": float(best.threshold),
                 "validation_fbeta": float(best.fbeta), "test_used_for_selection": False,
                 "training_scope": "inner fit only; no refit before test",
                 "feature_metadata_sha256": best.feature_metadata_sha256,
                 "experiment_code_sha256": digest_file(Path(__file__))}
    write_json(output_dir(root) / "selection.json", selection)
    return selection


def evaluate_test(root, selection):
    """Apply the frozen inner-fit model and transformer without refitting on validation."""
    root = Path(root)
    if read_json(output_dir(root) / "selection.json") != selection or selection["test_used_for_selection"]:
        raise ValueError("Freeze a validation-only selection before test")
    feature = selection["feature_set"]
    feature_dir = experiment_root(root) / "features" / feature
    if digest_file(feature_dir / "metadata.json") != selection["feature_metadata_sha256"]:
        raise ValueError("Features changed after selection")
    run = output_dir(root) / "runs" / feature
    if read_json(run / "result.json")["search_signature"]["experiment_code_sha256"] != digest_file(Path(__file__)):
        raise ValueError("Training code changed after model fitting")
    out = output_dir(root) / "test"
    signature = {"selection_sha256": digest_file(output_dir(root) / "selection.json"),
                 "model_sha256": digest_file(run / "model.joblib"),
                 "test_sha256": digest_file(experiment_root(root) / "prepared/test.parquet"),
                 "transformer_sha256": digest_file(feature_dir / "transformer.joblib")}
    if (out / "result.json").exists() and read_json(out / "result.json").get("inputs") == signature:
        return read_json(out / "result.json")
    test = pd.read_parquet(experiment_root(root) / "prepared/test.parquet")
    transformer = joblib.load(feature_dir / "transformer.joblib")
    X_test = transformer.transform(documents(test)).astype(np.float32).tocsr()
    model = joblib.load(run / "model.joblib")
    scores = anomaly_scores(model, X_test)
    result = {"model": "isolation_forest", "feature_set": feature, "inputs": signature,
              "n_fit": read_json(run / "result.json")["n_fit"], "n_eval": len(test),
              "test_reused": True, **isolation_metrics(test.label, scores, selection["threshold"])}
    out.mkdir(parents=True, exist_ok=True)
    test[["block_id", "label", "n_events"]].assign(score=scores).to_parquet(
        out / "test_predictions.parquet", index=False)
    write_json(out / "result.json", result)
    return result


def export_metrics(root, source_commit=None):
    """Export explicit provenance and evaluation policy for automatic summary imports."""
    from util.ml_metrics import ACTIVE_VALIDATION_PROTOCOL, artifact, validate_record
    root = Path(root)
    rows = []
    candidates = [(output_dir(root) / "runs" / feature, False) for feature in FEATURES]
    if (output_dir(root) / "test/result.json").exists():
        candidates.append((output_dir(root) / "test", True))
    for directory, is_test in candidates:
        result = read_json(directory / "result.json")
        prediction = directory / ("test_predictions.parquet" if is_test else "validation_predictions.parquet")
        frame = pd.read_parquet(prediction)
        actual = isolation_metrics(frame.label, frame.score, result["threshold"])
        if not np.isclose(actual["fbeta"], result["fbeta"], atol=1e-12, rtol=0):
            raise ValueError("Prediction artifact and metrics disagree")
        feature_dir = experiment_root(root) / "features" / result["feature_set"]
        feature_meta = read_json(feature_dir / "metadata.json")
        if feature_meta["prepared_manifest_sha256"] != digest_file(experiment_root(root) / "prepared/manifest.json"):
            raise ValueError("Stale feature metadata")
        artifacts = [artifact(root, directory / "result.json", "metrics"),
                     artifact(root, prediction, "predictions"),
                     artifact(root, feature_dir / "metadata.json", "feature_metadata"),
                     artifact(root, root / "util/hdfs1_isolation_forest.py", "training_code")]
        rows.append(validate_record({
            "run_id": f"wtislve_isolation_forest_{result['feature_set']}_{'test' if is_test else 'holdout'}_f2_v1",
            "author": "wtislve", "dataset": "HDFS_v1", "model": "isolation_forest",
            "feature_set": result["feature_set"],
            "protocol_id": TEST_PROTOCOL if is_test else ACTIVE_VALIDATION_PROTOCOL,
            "evaluation_scope": "outer_test" if is_test else "holdout_validation",
            "stage": "test" if is_test else "validation", "status": "exploratory" if is_test else "current",
            "score_origin": "executed_locally", "source_commit": source_commit,
            "selection_objective": "fbeta", "notebook_path": NOTEBOOK,
            "threshold_policy": "validation_fbeta_optimized_then_frozen" if is_test else "validation_fbeta_optimized",
            "threshold_prediction_rule": "-score_samples >= threshold",
            "grid_prediction_rule": "-score_samples >= 0.5", "grid_threshold": .5,
            "score_kind": "uncalibrated_anomaly_score", "training_mode": "unsupervised",
            "n_fit": result["n_fit"], "n_eval": len(frame),
            "n_test": len(frame) if is_test else None, "test_reused": is_test,
            "source_artifacts": artifacts, "best_params": result.get("best_params", {}),
            "notes": ("Frozen inner-fit model; no outer-train refit. Reused test is exploratory." if is_test else
                      "Fit uses all inner-fit blocks without labels. Hyperparameters selected by F2 at 0.5; threshold then tuned on labelled validation."),
            "fbeta_at_0_5": isolation_metrics(frame.label, frame.score, .5)["fbeta"], **actual}))
    destination = root / "reports/ml/isolation_forest.json"
    write_json(destination, rows)
    return destination
