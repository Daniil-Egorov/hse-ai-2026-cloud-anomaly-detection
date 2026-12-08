"""Features, fixed-holdout model search, and final evaluation for HDFS_v1.

Notebooks expose each feature/model separately. This module holds reusable IO,
metrics, and plots. No test outcome is read by feature building or model search.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, make_scorer, matthews_corrcoef,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, PredefinedSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

from util.hdfs1_pipeline import (
    digest_file, export_sequences, fit_drain, load_labels, parse_events, write_manifest,
)

SEED = 42
VALIDATION_SIZE = 0.2
N_THREADS = 4
BETA = 2.0
FEATURES = ("counts", "counts_bigrams", "bm25")
MODELS = ("logreg", "tree", "lightgbm")


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def experiment_root(root):
    path = Path(root) / "data/hdfs1/experiments"
    path.mkdir(parents=True, exist_ok=True)
    return path


def development_partition(root):
    """Keep the team's outer train/test intact; split only outer train again."""
    assignments = pd.read_parquet(Path(root) / "data/hdfs1/processed/split_assignments.parquet")
    assignments["role"] = "test"
    outer_train = assignments.loc[assignments.split.eq("train")]
    hashes = pd.util.hash_pandas_object(outer_train.block_id + f"|validation|{SEED}")
    ranks = hashes.groupby(outer_train.original_label).rank(method="first", pct=True)
    assignments.loc[outer_train.index, "role"] = np.where(
        ranks <= 1 - VALIDATION_SIZE, "fit", "validation")
    assert assignments.block_id.is_unique
    assert set(assignments.role) == {"fit", "validation", "test"}
    assert (assignments.loc[assignments.role.eq("test"), "split"] == "test").all()
    return assignments


def prepare_development(root, partition):
    """Refit Drain on fit blocks only. Original outer artifacts stay untouched."""
    root = Path(root)
    exp = experiment_root(root)
    out = exp / "prepared"
    out.mkdir(exist_ok=True)
    signature = {
        "protocol_version": 1,
        "outer_manifest_sha256": digest_file(root / "data/hdfs1/processed/manifest.json"),
        "parser_code_sha256": digest_file(root / "util/hdfs1_pipeline.py"),
        "partition_sha256": digest_bytes(partition[["block_id", "label", "role"]].to_csv(index=False).encode()),
        "validation_size": VALIDATION_SIZE, "seed": SEED,
    }
    cache = out / "protocol.json"
    if cache.exists() and read_json(cache).get("signature") == signature:
        manifest = read_json(out / "manifest.json")
        if all((out / name).exists() and digest_file(out / name) == info["sha256"]
               for name, info in manifest["artifacts"].items()):
            print("Reusing verified development parser and sequences", flush=True)
            return out
    labels = load_labels(root / "data/hdfs1/raw/anomaly_label.csv")
    roles = partition.set_index("block_id").role.to_dict()
    parser_split = {b: "train" if role == "fit" else "held_out" for b, role in roles.items()}
    miner, templates, fit_stats = fit_drain(root / "data/hdfs1/raw/HDFS.log", parser_split)
    sequences, vocab, counts = parse_events(root / "data/hdfs1/raw/HDFS.log", miner, templates, labels, out)
    # Export retains the original team outer split. role controls inner model fitting.
    summary = export_sequences(sequences, vocab, labels, partition.drop(columns="role"), out)
    manifest = write_manifest(out, read_json(root / "data/hdfs1/processed/manifest.json")["source"],
                              counts, fit_stats, summary)
    manifest["parser_fit_scope"] = "development fit blocks only; validation and test excluded"
    write_json(out / "manifest.json", manifest)
    partition.to_parquet(exp / "partition.parquet", index=False)
    write_json(cache, {"signature": signature, "parser_fit_scope": manifest["parser_fit_scope"]})
    return out


def digest_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def load_development(root):
    exp = experiment_root(root)
    partition = pd.read_parquet(exp / "partition.parquet")
    # Read inner fit/validation rows only, not outer test sequences.
    fit = pd.read_parquet(exp / "prepared/train.parquet")
    fit = fit.merge(partition[["block_id", "role"]], on="block_id", validate="one_to_one", sort=False)
    return (fit.loc[fit.role.eq("fit")].reset_index(drop=True),
            fit.loc[fit.role.eq("validation")].reset_index(drop=True))


class BM25Transformer(TransformerMixin, BaseEstimator):
    """Positive-IDF BM25 weights, without a query or a classifier.

    idf=log(1+(N-df+0.5)/(df+0.5)); weight=idf*tf*(k1+1)/
    (tf+k1*(1-b+b*document_length/average_training_length)). No L2 normalization.
    """
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b

    def fit(self, X, y=None):
        X = sparse.csr_matrix(X, dtype=np.float64)
        if X.shape[0] == 0 or self.k1 <= 0 or not 0 <= self.b <= 1 or (X.data < 0).any():
            raise ValueError("BM25 needs nonempty nonnegative counts, k1>0, 0<=b<=1")
        X.eliminate_zeros()
        n_docs = X.shape[0]
        df = np.asarray((X > 0).sum(axis=0)).ravel()
        self.idf_ = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        self.avg_length_ = float(np.asarray(X.sum(axis=1)).mean())
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self, "idf_")
        X = sparse.csr_matrix(X, dtype=np.float64).copy()
        if X.shape[1] != self.n_features_in_ or (X.data < 0).any():
            raise ValueError("BM25 input dimension or counts mismatch")
        lengths = np.asarray(X.sum(axis=1)).ravel()
        rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        norm = self.k1 * (1 - self.b + self.b * lengths / max(self.avg_length_, 1e-12))
        X.data = self.idf_[X.indices] * X.data * (self.k1 + 1) / (X.data + norm[rows])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None
                          else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def documents(frame):
    return frame.event_ids.map(lambda events: " ".join(events)).tolist()


def feature_transformer(kind, k1=1.5, b=0.75):
    if kind not in FEATURES:
        raise ValueError(kind)
    counts = CountVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b",
                             ngram_range=(1, 2) if kind == "counts_bigrams" else (1, 1),
                             dtype=np.float64)
    if kind == "bm25":
        return Pipeline([("counts", counts), ("bm25", BM25Transformer(k1=k1, b=b))])
    return Pipeline([("counts", counts)])


def build_feature_set(root, kind, fit, validation, k1=1.5, b=0.75):
    exp = experiment_root(root)
    out = exp / "features" / kind
    out.mkdir(parents=True, exist_ok=True)
    transformer = feature_transformer(kind, k1=k1, b=b)
    X_fit = transformer.fit_transform(documents(fit))
    X_validation = transformer.transform(documents(validation))
    sparse.save_npz(out / "fit.npz", X_fit)
    sparse.save_npz(out / "validation.npz", X_validation)
    fit[["block_id", "label", "n_events"]].to_parquet(out / "fit_rows.parquet", index=False)
    validation[["block_id", "label", "n_events"]].to_parquet(out / "validation_rows.parquet", index=False)
    joblib.dump(transformer, out / "transformer.joblib")
    names = transformer.get_feature_names_out().tolist()
    pd.Series(names, name="feature").to_frame().to_parquet(out / "feature_names.parquet", index=False)
    meta = {"feature_set": kind, "fit_blocks": X_fit.shape[0], "validation_blocks": X_validation.shape[0],
            "n_features": X_fit.shape[1], "density": X_fit.nnz / np.prod(X_fit.shape),
            "bm25_k1": k1 if kind == "bm25" else None, "bm25_b": b if kind == "bm25" else None,
            "prepared_manifest_sha256": digest_file(exp / "prepared/manifest.json"),
            "transformer_sha256": digest_file(out / "transformer.joblib")}
    write_json(out / "metadata.json", meta)
    return meta


def feature_preview(root, kind, n=5):
    out = experiment_root(root) / "features" / kind
    X = sparse.load_npz(out / "fit.npz")[:n]
    names = pd.read_parquet(out / "feature_names.parquet").feature.to_numpy()
    selected = np.flatnonzero(np.asarray(X.sum(axis=0)).ravel())[:12]
    table = pd.DataFrame(X[:, selected].toarray(), columns=names[selected])
    table.insert(0, "block_id", pd.read_parquet(out / "fit_rows.parquet").block_id.iloc[:n].to_numpy())
    return table


def feature_inventory(root):
    return pd.DataFrame([read_json(experiment_root(root) / "features" / k / "metadata.json") for k in FEATURES])


def load_features(root, kind):
    out = experiment_root(root) / "features" / kind
    meta = read_json(out / "metadata.json")
    if meta["prepared_manifest_sha256"] != digest_file(experiment_root(root) / "prepared/manifest.json"):
        raise ValueError("Features are stale: rerun the feature notebook")
    return (sparse.load_npz(out / "fit.npz"), sparse.load_npz(out / "validation.npz"),
            pd.read_parquet(out / "fit_rows.parquet"), pd.read_parquet(out / "validation_rows.parquet"))


def make_model(kind):
    if kind == "logreg":
        return Pipeline([("scale", StandardScaler(with_mean=False)),
                         ("model", LogisticRegression(solver="liblinear", max_iter=2000, random_state=SEED))])
    if kind == "tree":
        return Pipeline([("model", DecisionTreeClassifier(random_state=SEED))])
    if kind == "lightgbm":
        return Pipeline([("model", LGBMClassifier(n_estimators=150, learning_rate=0.05,
                         min_child_samples=20, random_state=SEED, n_jobs=N_THREADS,
                         verbosity=-1, deterministic=True, force_col_wise=True, importance_type="gain"))])
    raise ValueError(kind)


def restore_model_params(params):
    """JSON object keys are strings; sklearn needs integer class labels."""
    params = dict(params)
    weights = params.get("model__class_weight")
    if isinstance(weights, dict):
        params["model__class_weight"] = {int(label): value for label, value in weights.items()}
    return params


def best_fbeta_threshold(y, scores, beta=BETA):
    if beta <= 0:
        raise ValueError("beta must be positive")
    precision, recall, thresholds = precision_recall_curve(y, scores)
    denominator = beta ** 2 * precision[:-1] + recall[:-1]
    values = np.divide((1 + beta ** 2) * precision[:-1] * recall[:-1], denominator,
                       out=np.zeros_like(thresholds), where=denominator > 0)
    # In a tied optimum prefer the larger threshold (fewer positive predictions).
    return float(thresholds[np.flatnonzero(values == values.max())[-1]])


def best_f1_threshold(y, scores):
    """Backward-compatible utility for reproducing historical F1 thresholds."""
    return best_fbeta_threshold(y, scores, beta=1)


def metric_row(y, scores, threshold=0.5, beta=BETA):
    y = np.asarray(y)
    prediction = np.asarray(scores) >= threshold
    precision, recall, _ = precision_recall_curve(y, scores)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"average_precision": float(average_precision_score(y, scores)),
            "beta": float(beta),
            "fbeta": float(fbeta_score(y, prediction, beta=beta, zero_division=0)),
            "pr_auc_trapezoid": float(auc(recall, precision)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "f1": float(f1_score(y, prediction, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "brier": float(brier_score_loss(y, scores)), "threshold": float(threshold),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def run_dummy(root):
    _, X_val, fit_rows, val_rows = load_features(root, "counts")
    model = DummyClassifier(strategy="most_frequent", random_state=SEED)
    model.fit(np.zeros((len(fit_rows), 1)), fit_rows.label)
    scores = model.predict_proba(np.zeros((X_val.shape[0], 1)))[:, 1]
    result = {"model": "majority", "feature_set": "none", "best_params": {},
              "fit_seconds": 0.0,
              "feature_metadata_sha256": digest_file(experiment_root(root) / "features/counts/metadata.json"),
              "experiment_code_sha256": digest_file(Path(__file__)),
              **metric_row(val_rows.label, scores)}
    out = experiment_root(root) / "runs/majority"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", result)
    val_rows.assign(score=scores).to_parquet(out / "validation_predictions.parquet", index=False)
    return result


def run_search(root, kind, feature_set, param_grid):
    out = experiment_root(root) / "runs" / f"{kind}__{feature_set}"
    signature = {"param_grid": param_grid, "beta": BETA, "selection_metric": "fbeta",
                 "feature_metadata_sha256":
                 digest_file(experiment_root(root) / "features" / feature_set / "metadata.json"),
                 "experiment_code_sha256": digest_file(Path(__file__))}
    signature = json.loads(json.dumps(signature))
    if (out / "result.json").exists():
        cached = read_json(out / "result.json")
        if cached.get("search_signature") == signature and all((out / f).exists() for f in
                ["model.joblib", "validation_predictions.parquet", "search_results.csv"]):
            print(f"Reusing verified configuration: {kind} / {feature_set}", flush=True)
            return cached
    X_fit, X_val, fit_rows, val_rows = load_features(root, feature_set)
    y_fit, y_val = fit_rows.label.to_numpy(), val_rows.label.to_numpy()
    cv = PredefinedSplit(np.r_[np.full(len(y_fit), -1), np.zeros(len(y_val))].astype(int))
    X = sparse.vstack([X_fit, X_val], format="csr")
    y = np.r_[y_fit, y_val]
    scorer = make_scorer(fbeta_score, beta=BETA, zero_division=0)
    search = GridSearchCV(make_model(kind), param_grid, scoring=scorer, cv=cv,
                          refit=False, n_jobs=1, error_score="raise", return_train_score=True)
    start = time.perf_counter()
    print(f"Searching {kind} / {feature_set}", flush=True)
    with threadpool_limits(limits=N_THREADS):
        search.fit(X, y)
        best = make_model(kind).set_params(**search.best_params_)
        best.fit(X_fit, y_fit)
        scores = best.predict_proba(X_val)[:, 1]
    threshold = best_fbeta_threshold(y_val, scores, beta=BETA)
    at_half = metric_row(y_val, scores, 0.5)
    result = {"model": kind, "feature_set": feature_set, "best_params": search.best_params_,
              "fit_seconds": round(time.perf_counter() - start, 3),
              "search_cv": "one fixed inner holdout via PredefinedSplit; refit=False",
              "selection_metric": "fbeta", "fbeta_at_0_5": at_half["fbeta"],
              "f1_at_0_5": at_half["f1"],
              "precision_at_0_5": at_half["precision"], "recall_at_0_5": at_half["recall"],
              "search_signature": signature,
              "experiment_code_sha256": signature["experiment_code_sha256"],
              "feature_metadata_sha256": digest_file(experiment_root(root) / "features" / feature_set / "metadata.json"),
              **metric_row(y_val, scores, threshold)}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search.cv_results_).to_csv(out / "search_results.csv", index=False)
    val_rows.assign(score=scores).to_parquet(out / "validation_predictions.parquet", index=False)
    joblib.dump(best, out / "model.joblib")
    write_json(out / "result.json", result)
    print(f"Done: F{BETA:g}={result['fbeta']:.6f}; Recall={result['recall']:.6f}; "
          f"{result['fit_seconds']:.1f}s", flush=True)
    return result


def all_results(root):
    rows = [read_json(p) for p in (experiment_root(root) / "runs").glob("*/result.json")]
    if not rows:
        raise ValueError("Run baseline and tree notebooks first")
    for row in rows:
        feature_set = "counts" if row["model"] == "majority" else row["feature_set"]
        actual = digest_file(experiment_root(root) / "features" / feature_set / "metadata.json")
        if actual != row["feature_metadata_sha256"] or digest_file(Path(__file__)) != row["experiment_code_sha256"]:
            raise ValueError("Model search is stale: rerun training notebooks")
    table = pd.DataFrame(rows)
    table["_model_order"] = table.model.map({"logreg": 0, "tree": 1, "lightgbm": 2, "majority": 3})
    table["_feature_order"] = table.feature_set.map({"counts": 0, "bm25": 1, "counts_bigrams": 2, "none": 3})
    return table.sort_values(["fbeta", "recall", "precision", "_model_order", "_feature_order"],
                            ascending=[False, False, False, True, True]).drop(
                                columns=["_model_order", "_feature_order"]).reset_index(drop=True)


def freeze_selection(root):
    results = all_results(root)
    actual = set(zip(results.model, results.feature_set))
    expected = {(m, f) for m in MODELS for f in FEATURES} | {("majority", "none")}
    if actual != expected:
        raise ValueError("Complete all nine model/feature combinations and majority baseline")
    winner = results.loc[results.model.ne("majority")].iloc[0].to_dict()
    feature_meta = read_json(experiment_root(root) / "features" / winner["feature_set"] / "metadata.json")
    feature_params = ({"k1": feature_meta["bm25_k1"], "b": feature_meta["bm25_b"]}
                      if winner["feature_set"] == "bm25" else {})
    selection = {"model": winner["model"], "feature_set": winner["feature_set"],
                 "feature_params": feature_params,
                 "best_params": winner["best_params"], "threshold": winner["threshold"],
                 "validation_average_precision": winner["average_precision"],
                 "validation_f1": winner["f1"],
                 "validation_fbeta": winner["fbeta"], "beta": BETA,
                 "selection_metric": "fbeta",
                 "rule": "maximum validation F-beta; ties: recall, precision, then fixed simpler-model/feature order",
                 "test_used_for_selection": False,
                 "outer_test_previously_seen": True,
                 "prepared_manifest_sha256": digest_file(experiment_root(root) / "prepared/manifest.json")}
    write_json(experiment_root(root) / "selection.json", selection)
    return selection


def run_path(root, model, feature_set):
    return experiment_root(root) / "runs" / f"{model}__{feature_set}"


def plot_validation_curves(root):
    import matplotlib.pyplot as plt
    results = all_results(root)
    best = results.loc[results.model.isin(MODELS)].drop_duplicates("model")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for row in best.itertuples():
        p = pd.read_parquet(run_path(root, row.model, row.feature_set) / "validation_predictions.parquet")
        precision, recall, _ = precision_recall_curve(p.label, p.score)
        fpr, tpr, _ = roc_curve(p.label, p.score)
        actual, predicted = calibration_curve(p.label, p.score, n_bins=8, strategy="uniform")
        label = f"{row.model} / {row.feature_set}"
        axes[0].plot(recall, precision, label=label)
        axes[1].plot(fpr, tpr, label=label)
        axes[2].plot(predicted, actual, marker="o", label=label)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Validation: precision–recall")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=.4)
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Validation: ROC")
    axes[2].plot([0, 1], [0, 1], "k--", alpha=.4)
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed anomaly fraction", title="Validation: calibration")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def diagnose_learning(root, selection, fractions=(0.1, 0.4, 1.0)):
    """Refit feature statistics on each subset, not on all development rows."""
    fit, val = load_development(root)
    rows = []
    for fraction in fractions:
        if fraction == 1:
            sub = fit
        else:
            idx, _ = train_test_split(np.arange(len(fit)), train_size=fraction,
                                       stratify=fit.label, random_state=SEED)
            sub = fit.iloc[idx]
        transformer = feature_transformer(selection["feature_set"], **selection.get("feature_params", {}))
        X = transformer.fit_transform(documents(sub))
        XV = transformer.transform(documents(val))
        model = make_model(selection["model"]).set_params(**restore_model_params(selection["best_params"]))
        with threadpool_limits(limits=N_THREADS):
            model.fit(X, sub.label)
            train_score = fbeta_score(sub.label, model.predict_proba(X)[:, 1] >= selection['threshold'],
                                     beta=selection['beta'], zero_division=0)
            val_score = fbeta_score(val.label, model.predict_proba(XV)[:, 1] >= selection['threshold'],
                                   beta=selection['beta'], zero_division=0)
        rows.append({"fit_blocks": len(sub), "train_fbeta": train_score, "validation_fbeta": val_score})
        print(f"Learning curve: {len(sub):,} blocks", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(experiment_root(root) / "learning_curve.csv", index=False)
    return result


def diagnose_parameter(root, selection):
    X, XV, fit, val = load_features(root, selection["feature_set"])
    choices = {"logreg": ("model__C", [0.01, 0.1, 1.0]),
               "tree": ("model__max_depth", [3, 6, 10]),
               "lightgbm": ("model__num_leaves", [7, 15, 31])}
    parameter, values = choices[selection["model"]]
    rows = []
    for value in values:
        model = make_model(selection["model"]).set_params(**restore_model_params(selection["best_params"]))
        model.set_params(**{parameter: value})
        with threadpool_limits(limits=N_THREADS):
            model.fit(X, fit.label)
            train_score = fbeta_score(fit.label, model.predict_proba(X)[:, 1] >= selection['threshold'],
                                     beta=selection['beta'], zero_division=0)
            val_score = fbeta_score(val.label, model.predict_proba(XV)[:, 1] >= selection['threshold'],
                                   beta=selection['beta'], zero_division=0)
        rows.append({"parameter": parameter, "value": value, "train_fbeta": train_score,
                     "validation_fbeta": val_score})
    result = pd.DataFrame(rows)
    result.to_csv(experiment_root(root) / "validation_curve.csv", index=False)
    return result


def plot_diagnostic(table, x, xlabel):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(table[x], table.train_fbeta, "o-", label="Fit")
    ax.plot(table[x], table.validation_fbeta, "o-", label="Validation")
    ax.set(xlabel=xlabel, ylabel=f"F-beta (beta={BETA:g})")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def feature_importance(root, selection, limit=15):
    model = joblib.load(run_path(root, selection["model"], selection["feature_set"]) / "model.joblib")
    estimator = model.named_steps["model"]
    names = pd.read_parquet(experiment_root(root) / "features" / selection["feature_set"] /
                            "feature_names.parquet").feature.to_numpy()
    values = estimator.coef_[0] if hasattr(estimator, "coef_") else estimator.feature_importances_
    templates = pd.read_parquet(experiment_root(root) / "prepared/event_templates.parquet")
    descriptions = templates.set_index("event_id").event_template.to_dict()
    table = pd.DataFrame({"feature": names, "importance": values})
    table["description"] = table.feature.map(lambda name: " → ".join(descriptions.get(t, t) for t in name.split()))
    table = table.iloc[np.argsort(-np.abs(values))].reset_index(drop=True)
    table.to_csv(experiment_root(root) / "feature_importance.csv", index=False)
    return table.head(limit)


def validation_errors(root, selection):
    predictions = pd.read_parquet(run_path(root, selection["model"], selection["feature_set"]) /
                                  "validation_predictions.parquet")
    predictions["prediction"] = (predictions.score >= selection["threshold"]).astype(int)
    errors = predictions.loc[predictions.prediction.ne(predictions.label)].copy()
    errors["error"] = np.where(errors.label.eq(0), "FP", "FN")
    fit, val = load_development(root)
    errors = errors.merge(val[["block_id", "event_ids"]], on="block_id", validate="one_to_one")
    errors.to_parquet(experiment_root(root) / "validation_errors.parquet", index=False)
    # One row per distinct event history makes repeated examples less noisy to read.
    errors["history"] = errors.event_ids.map(tuple)
    return errors.sort_values("score").drop_duplicates(["error", "history"])


def inspect_error(root, block_id, limit=12):
    import pyarrow.dataset as ds
    data = ds.dataset(experiment_root(root) / "prepared/events.parquet", format="parquet")
    table = data.to_table(columns=["line_id", "event_id", "text"], filter=ds.field("block_id") == block_id)
    return table.slice(0, limit).to_pandas()


def fit_final_and_test(root, selection):
    """Only called after selection. Refit entire pipeline on the outer train."""
    root = Path(root)
    exp = experiment_root(root)
    frozen = read_json(exp / "selection.json")
    if frozen != selection or frozen["test_used_for_selection"]:
        raise ValueError("Freeze a validation-only selection before opening test")
    out = exp / "final"
    out.mkdir(exist_ok=True)
    inputs = {"selection_sha256": digest_file(exp / "selection.json"),
              "outer_manifest_sha256": digest_file(root / "data/hdfs1/processed/manifest.json"),
              "experiment_code_sha256": digest_file(Path(__file__))}
    if (out / "metadata.json").exists() and read_json(out / "metadata.json").get("inputs") == inputs:
        print("Reusing frozen final evaluation (no new selection on test)")
        return read_json(out / "test_metrics.json")
    train = pd.read_parquet(root / "data/hdfs1/processed/train.parquet")
    test = pd.read_parquet(root / "data/hdfs1/processed/test.parquet")
    assert set(train.block_id).isdisjoint(test.block_id)
    # Original parser was fitted on outer train only: valid for this final refit.
    transformer = feature_transformer(selection["feature_set"], **selection.get("feature_params", {}))
    X = transformer.fit_transform(documents(train))
    XT = transformer.transform(documents(test))
    model = make_model(selection["model"]).set_params(**restore_model_params(selection["best_params"]))
    start = time.perf_counter()
    with threadpool_limits(limits=N_THREADS):
        model.fit(X, train.label)
        scores = model.predict_proba(XT)[:, 1]
    result = {"model": selection["model"], "feature_set": selection["feature_set"],
              "train_blocks": len(train), "test_blocks": len(test), "n_features": X.shape[1],
              "fit_seconds": time.perf_counter() - start,
              "test_reused": True, "confirmatory": False,
              **metric_row(test.label, scores, selection["threshold"], beta=selection['beta'])}
    test[["block_id", "label", "n_events"]].assign(
        score=scores, prediction=(scores >= selection["threshold"]).astype(int)
    ).to_parquet(out / "test_predictions.parquet", index=False)
    joblib.dump({"features": transformer, "model": model, "threshold": selection["threshold"]}, out / "pipeline.joblib")
    # Bundle the matching parser vocabulary and protocol alongside the classifier.
    import shutil
    shutil.copyfile(root / "data/hdfs1/processed/event_templates.parquet", out / "event_templates.parquet")
    write_json(out / "test_metrics.json", result)
    write_json(out / "metadata.json", {"inputs": inputs, "best_params": selection["best_params"],
        "selection_metric": "fbeta", "beta": selection['beta'],
        "test_reused": True,
        "parser_fit_scope": "original outer train only; refit after validation selection",
        "versions": {p: importlib.metadata.version(p) for p in
                     ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib"]}})
    return result


def plot_final(root, result):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    p = pd.read_parquet(experiment_root(root) / "final/test_predictions.parquet")
    precision, recall, _ = precision_recall_curve(p.label, p.score)
    fpr, tpr, _ = roc_curve(p.label, p.score)
    observed, predicted = calibration_curve(p.label, p.score, n_bins=8, strategy="uniform")
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.7))
    axes[0].plot(recall, precision)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Test: PR")
    axes[1].plot(fpr, tpr)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=.3)
    axes[1].set(xlabel="FPR", ylabel="TPR", title="Test: ROC")
    axes[2].plot(predicted, observed, "o-")
    axes[2].plot([0, 1], [0, 1], "k--", alpha=.3)
    axes[2].set(xlabel="Predicted probability", ylabel="Observed fraction", title="Test: calibration")
    ConfusionMatrixDisplay(confusion_matrix(p.label, p.prediction, labels=[0, 1]),
                           display_labels=["Normal", "Anomaly"]).plot(ax=axes[3], colorbar=False)
    axes[3].set_title(f"Test: threshold={result['threshold']:.3g}")
    fig.tight_layout()
    return fig
