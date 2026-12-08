"""Describe validation mistakes without fitting or selecting any models."""
from collections import Counter

import pandas as pd

from util.hdfs1_experiments import experiment_root, load_features, run_path


def matching_training_labels(X_fit, y_fit, X_validation):
    """Count training labels for exactly equal feature vectors, including ties."""
    X_fit = X_fit.tocsr(copy=True)
    X_validation = X_validation.tocsr(copy=True)
    X_fit.sort_indices()
    X_validation.sort_indices()

    def key(X, i):
        start, end = X.indptr[i:i + 2]
        # Convert indices to a common dtype; fit/validation CSR may differ in index width.
        return (X.indices[start:end].astype('int64').tobytes(),
                X.data[start:end].astype('float64').tobytes())

    groups = {}
    for i, label in enumerate(y_fit):
        groups.setdefault(key(X_fit, i), Counter())[int(label)] += 1
    rows = []
    for i in range(X_validation.shape[0]):
        labels = groups.get(key(X_validation, i), {})
        rows.append((labels.get(0, 0), labels.get(1, 0)))
    return pd.DataFrame(rows, columns=['matching_fit_normal', 'matching_fit_anomaly'])


def error_context(root, selection):
    X, XV, fit_rows, val_rows = load_features(root, selection['feature_set'])
    predictions = pd.read_parquet(run_path(root, selection['model'], selection['feature_set']) /
                                  'validation_predictions.parquet')
    assert predictions.block_id.tolist() == val_rows.block_id.tolist()
    prediction = predictions.score.ge(selection['threshold']).astype(int)
    mask = prediction.ne(predictions.label)
    context = matching_training_labels(X, fit_rows.label, XV[mask.to_numpy()])
    errors = predictions.loc[mask].reset_index(drop=True)
    errors['error'] = errors.label.map({0: 'FP', 1: 'FN'})
    errors = pd.concat([errors, context], axis=1)
    errors['unseen_vector'] = errors[['matching_fit_normal', 'matching_fit_anomaly']].sum(axis=1).eq(0)
    errors['ambiguous_vector'] = errors.matching_fit_normal.gt(0) & errors.matching_fit_anomaly.gt(0)
    errors.to_parquet(experiment_root(root) / 'validation_error_context.parquet', index=False)
    return errors
