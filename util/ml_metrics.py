"""Import, validate and upsert team ML metrics without mixing evaluation protocols."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


SCHEMA_VERSION = 1
ACTIVE_VALIDATION_PROTOCOL = "wtislve_inner_holdout_f2_v1"
ACTIVE_TEST_PROTOCOL = "wtislve_outer_test_f2_v1"
HISTORY_VALIDATION_PROTOCOL = "wtislve_inner_holdout_ap_f1_v1"
HISTORY_TEST_PROTOCOL = "wtislve_outer_test_ap_f1_v1"
REFERENCE_PROTOCOL = "degorov42_5fold_cv_v1"
GRID_PREDICTION_RULE = "estimator.predict (binary probability ties choose class 0)"
THRESHOLD_PREDICTION_RULE = "score >= threshold"
UNIT_METRICS = ("fbeta", "fbeta_std", "precision", "recall", "f1", "average_precision",
                "roc_auc", "pr_auc_trapezoid", "balanced_accuracy", "brier", "fbeta_at_0_5")
NULLABLE_FIELDS = ("fbeta_std", "precision", "recall", "f1", "average_precision", "roc_auc",
                   "pr_auc_trapezoid", "mcc", "balanced_accuracy", "brier", "threshold",
                   "n_fit", "n_eval", "n_test", "tn", "fp", "fn", "tp", "source_commit", "fbeta_at_0_5")
REQUIRED_TEXT = ("run_id", "author", "dataset", "model", "feature_set", "protocol_id",
                 "evaluation_scope", "stage", "score_origin", "threshold_policy", "notebook_path")


def sha256_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def validate_record(record):
    """Normalize unknown values to null and reject ambiguous or invalid metrics."""
    row = dict(record)
    row.setdefault("schema_version", SCHEMA_VERSION)
    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported metrics schema version")
    for name in REQUIRED_TEXT:
        if not isinstance(row.get(name), str) or not row[name].strip():
            raise ValueError(f"Missing nonempty field: {name}")
    for name in NULLABLE_FIELDS:
        row.setdefault(name, None)
    _finite_number(row.get("beta"), "beta")
    if row["beta"] <= 0:
        raise ValueError("beta must be positive")
    if row.get("fbeta") is None:
        raise ValueError("fbeta is required; do not infer it from rounded secondary metrics")
    for name in UNIT_METRICS:
        if row.get(name) is not None:
            _finite_number(row[name], name)
            if not 0 <= row[name] <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
    if row["mcc"] is not None:
        _finite_number(row["mcc"], "mcc")
        if not -1 <= row["mcc"] <= 1:
            raise ValueError("mcc must lie in [-1, 1]")
    if row["threshold"] is not None:
        _finite_number(row["threshold"], "threshold")
    for name in ("n_fit", "n_eval", "n_test", "tn", "fp", "fn", "tp"):
        value = row[name]
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer or null")
    row.setdefault("test_reused", False)
    if not isinstance(row["test_reused"], bool):
        raise ValueError("test_reused must be boolean")
    if row["source_commit"] is not None and not re.fullmatch(r"[0-9a-fA-F]{7,40}", row["source_commit"]):
        raise ValueError("source_commit must be a git SHA or null")
    if not isinstance(row.get("source_artifacts"), list) or not row["source_artifacts"]:
        raise ValueError("At least one source artifact is required")
    for artifact in row["source_artifacts"]:
        if not isinstance(artifact, dict) or not artifact.get("path"):
            raise ValueError("Each source artifact needs a path")
        digest = artifact.get("sha256")
        if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid artifact SHA-256")
    if all(row[k] is not None for k in ("tn", "fp", "fn", "tp")):
        size = sum(row[k] for k in ("tn", "fp", "fn", "tp"))
        if row["n_eval"] is not None and size != row["n_eval"]:
            raise ValueError("Confusion matrix does not match n_eval")
        if row["evaluation_scope"] not in {"cv_mean", "cv_mean_std"}:
            beta2 = row["beta"] ** 2
            denominator = (1 + beta2) * row["tp"] + beta2 * row["fn"] + row["fp"]
            expected = (1 + beta2) * row["tp"] / denominator if denominator else 0.
            if not math.isclose(row["fbeta"], expected, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("fbeta conflicts with the confusion matrix and beta")
    if row["protocol_id"] == ACTIVE_TEST_PROTOCOL:
        if not row["test_reused"] or row.get("status") != "exploratory":
            raise ValueError("The reused outer test must be marked exploratory/test_reused")
    json.dumps(row, allow_nan=False)
    return row


def upsert_records(existing, incoming):
    """One current record per run_id; a different protocol needs a new run_id."""
    result = {}
    for original in existing:
        row = validate_record(original)
        if row["run_id"] in result:
            raise ValueError(f"Duplicate existing run_id: {row['run_id']}")
        result[row["run_id"]] = row
    identity = ("author", "dataset", "model", "feature_set", "protocol_id", "evaluation_scope", "beta")
    for original in incoming:
        row = validate_record(original)
        previous = result.get(row["run_id"])
        if previous is not None and any(previous[k] != row[k] for k in identity):
            raise ValueError(f"run_id identity changed: {row['run_id']}; choose a new run_id")
        # A routine refresh must not erase a verified execution commit. Preserve
        # it only when every underlying artifact has an unchanged content hash.
        if (previous is not None and row["source_commit"] is None
                and previous["source_commit"] is not None
                and previous["source_artifacts"] == row["source_artifacts"]
                and all(a.get("sha256") for a in row["source_artifacts"])):
            row["source_commit"] = previous["source_commit"]
        result[row["run_id"]] = row
    return [result[key] for key in sorted(result)]


def read_ledger(path):
    if not Path(path).exists():
        return []
    records = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                records.append(validate_record(json.loads(line)))
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid metrics ledger line {number}: {error}") from error
    return records


def write_ledger(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(validate_record(row), ensure_ascii=False, sort_keys=True,
                              allow_nan=False) + "\n" for row in records)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def artifact(root, path, kind):
    path = Path(path)
    try:
        name = path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        name = str(path.resolve())
    return {"path": name, "kind": kind, "sha256": sha256_file(path)}


def import_records(path, root):
    """Read JSON records, a source/runs envelope, or JSONL from another author."""
    path = Path(path)
    source = {}
    protocol = {}
    default_protocol = None
    if path.suffix.lower() == ".jsonl":
        data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        payload = read_json(path)
        if isinstance(payload, dict) and "runs" in payload:
            source = payload.get("source", {})
            protocol = payload.get("protocol", {})
            default_protocol = payload.get("protocol_id")
            data = payload["runs"]
        else:
            data = payload if isinstance(payload, list) else [payload]
    result = []
    for item in data:
        row = dict(item)
        row.setdefault("author", source.get("author"))
        row.setdefault("dataset", protocol.get("dataset"))
        row.setdefault("protocol_id", default_protocol)
        row.setdefault("source_commit", source.get("commit"))
        row.setdefault("notebook_path", source.get("notebook_path"))
        row.setdefault("selection_objective", "fbeta")
        row.setdefault("threshold_policy", "default_0.5" if default_protocol == REFERENCE_PROTOCOL
                       else "reported_unspecified")
        if default_protocol == REFERENCE_PROTOCOL:
            row.setdefault("threshold_prediction_rule", GRID_PREDICTION_RULE)
            row.setdefault("grid_prediction_rule", GRID_PREDICTION_RULE if row.get("evaluation_scope") == "cv_mean" else None)
        if row.get("threshold") == .5 and row["threshold_policy"] in {"default_0.5", "fixed_0.5"}:
            row.setdefault("fbeta_at_0_5", row.get("fbeta"))
        row.setdefault("status", "reference")
        row.setdefault("test_reused", False)
        row.setdefault("n_eval", row.get("n_fit") if row.get("evaluation_scope") in {"oof_pooled", "cv_mean"} else None)
        origins = list(row.get("source_artifacts", []))
        imported = artifact(root, path, "imported_metrics")
        if imported not in origins:
            origins.append(imported)
        if source.get("url"):
            remote = {"path": source["url"], "kind": "source_notebook", "sha256": None,
                      "git_blob": source.get("blob")}
            if remote not in origins:
                origins.append(remote)
        row["source_artifacts"] = origins
        if source.get("repository"):
            row.setdefault("source_repository", source["repository"])
        result.append(validate_record(row))
    return result


def _read_predictions(path, threshold):
    """Exact retrospective scores use saved probabilities, never rounded P/R."""
    import pandas as pd
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
        confusion_matrix, f1_score, fbeta_score, matthews_corrcoef, precision_score,
        recall_score, roc_auc_score)
    frame = pd.read_parquet(path)
    if not {"label", "score"}.issubset(frame):
        raise ValueError(f"Prediction artifact lacks label/score: {path}")
    if not frame.label.isin([0, 1]).all() or frame.label.nunique() != 2:
        raise ValueError("Prediction metrics require both binary classes")
    predicted = frame.score.ge(threshold)
    tn, fp, fn, tp = confusion_matrix(frame.label, predicted, labels=[0, 1]).ravel()
    return {"fbeta": float(fbeta_score(frame.label, predicted, beta=2, zero_division=0)),
            "fbeta_at_0_5": float(fbeta_score(frame.label, frame.score.ge(.5), beta=2, zero_division=0)),
            "beta": 2, "f1": float(f1_score(frame.label, predicted, zero_division=0)),
            "precision": float(precision_score(frame.label, predicted, zero_division=0)),
            "recall": float(recall_score(frame.label, predicted, zero_division=0)),
            "average_precision": float(average_precision_score(frame.label, frame.score)),
            "roc_auc": float(roc_auc_score(frame.label, frame.score)),
            "mcc": float(matthews_corrcoef(frame.label, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(frame.label, predicted)),
            "brier": float(brier_score_loss(frame.label, frame.score)),
            "n_eval": len(frame), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _notebook_for(model, final=False):
    filename = "05_evaluation.ipynb" if final else (
        "03_baselines.ipynb" if model in {"logreg", "majority"} else "04_trees.ipynb")
    return f"notebooks/ml/wtislve/{filename}"


def _feature_metadata(root, feature_set):
    key = "counts" if feature_set == "none" else feature_set
    path = Path(root) / "data/hdfs1/experiments/features" / key / "metadata.json"
    return (read_json(path), path) if path.exists() else ({}, None)


def collect_run(root, directory, historical=False, source_commit=None):
    result_path = directory / "result.json"
    result = read_json(result_path)
    if not historical and (result.get("fbeta") is None or result.get("beta") != 2):
        return None  # An AP/F1 run in transit is not a fresh F2 experiment.
    feature = result["feature_set"]
    model = result["model"]
    meta, meta_path = _feature_metadata(root, feature)
    recorded_meta_hash = result.get("feature_metadata_sha256")
    verified_metadata = meta_path is not None and (
        not historical or (recorded_meta_hash is not None and sha256_file(meta_path) == recorded_meta_hash))
    threshold = float(result.get("threshold", .5))
    predictions = directory / "validation_predictions.parquet"
    metrics = _read_predictions(predictions, threshold)
    if not historical and not math.isclose(float(result["fbeta"]), metrics["fbeta"], abs_tol=1e-10):
        raise ValueError(f"Saved F2 differs from predictions: {result_path}")
    protocol_id = HISTORY_VALIDATION_PROTOCOL if historical else ACTIVE_VALIDATION_PROTOCOL
    artifacts = [artifact(root, result_path, "metrics"), artifact(root, predictions, "predictions")]
    if verified_metadata:
        artifacts.append(artifact(root, meta_path, "feature_metadata"))
    row = {"run_id": f"wtislve_{model}_{feature}_{'holdout_ap_f1_v1' if historical else 'holdout_f2_v1'}",
           "author": "wtislve", "dataset": "HDFS_v1", "model": model, "feature_set": feature,
           "protocol_id": protocol_id, "evaluation_scope": "holdout_validation",
           "stage": "historical_validation" if historical else "validation",
           "status": "historical" if historical else "current",
           "score_origin": "retrospective_from_saved_predictions" if historical else "executed_locally",
           "selection_objective": "average_precision" if historical else "fbeta",
           "grid_prediction_rule": GRID_PREDICTION_RULE if not historical and model != "majority" else None,
           "threshold_prediction_rule": THRESHOLD_PREDICTION_RULE,
           "threshold_policy": "fixed_0.5_majority" if model == "majority" else (
               "validation_f1_optimized" if historical else "validation_fbeta_optimized"),
           "grid_threshold": .5, "threshold": threshold,
           "n_fit": meta.get("fit_blocks") if verified_metadata else None,
           "n_test": None, "fbeta_std": None, "test_reused": False,
           "notebook_path": _notebook_for(model), "source_artifacts": artifacts,
           "source_commit": result.get("source_commit") or source_commit,
           "training_code_sha256": result.get("experiment_code_sha256"),
           "executed_feature_metadata_sha256": result.get("feature_metadata_sha256"),
           "feature_metadata_verified": verified_metadata,
           "best_params": result.get("best_params", {}),
           "notes": ("F2 recalculated at the original F1-selected threshold; no F2 retuning." if historical else
                     "One inner holdout; hyperparameters and threshold selected on this validation. This is a selection score."),
           **metrics}
    if result.get("pr_auc_trapezoid") is not None:
        row["pr_auc_trapezoid"] = result["pr_auc_trapezoid"]
    if result.get("fbeta_at_0_5") is not None:
        row["fbeta_at_0_5"] = result["fbeta_at_0_5"]
    return validate_record(row)


def collect_final(root, experiment_dir, historical=False, source_commit=None):
    directory = experiment_dir / "final"
    result_path = directory / "test_metrics.json"
    if not result_path.exists():
        return None
    result = read_json(result_path)
    if not historical and (result.get("fbeta") is None or result.get("beta") != 2):
        return None
    threshold = float(result.get("threshold", .5))
    predictions = directory / "test_predictions.parquet"
    metrics = _read_predictions(predictions, threshold)
    if not historical and not math.isclose(float(result["fbeta"]), metrics["fbeta"], abs_tol=1e-10):
        raise ValueError(f"Saved final F2 differs from predictions: {result_path}")
    artifacts = [artifact(root, result_path, "metrics"), artifact(root, predictions, "predictions")]
    selection_path = experiment_dir / "selection.json"
    if selection_path.exists():
        artifacts.append(artifact(root, selection_path, "selection"))
    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        artifacts.append(artifact(root, metadata_path, "model_metadata"))
    return validate_record({
        "run_id": f"wtislve_{result['model']}_{result['feature_set']}_{'test_ap_f1_v1' if historical else 'test_f2_v1'}",
        "author": "wtislve", "dataset": "HDFS_v1", "model": result["model"],
        "feature_set": result["feature_set"],
        "protocol_id": HISTORY_TEST_PROTOCOL if historical else ACTIVE_TEST_PROTOCOL,
        "evaluation_scope": "outer_test", "stage": "historical_test" if historical else "test",
        "status": "historical" if historical else "exploratory",
        "test_reused": not historical,
        "selection_objective": "average_precision" if historical else "fbeta",
        "grid_prediction_rule": GRID_PREDICTION_RULE if not historical else None,
        "threshold_prediction_rule": THRESHOLD_PREDICTION_RULE,
        "threshold_policy": "validation_f1_optimized_then_frozen" if historical else "validation_fbeta_optimized_then_frozen",
        "threshold": threshold, "n_fit": result.get("train_blocks"),
        "n_test": result.get("test_blocks"), "fbeta_std": None,
        "score_origin": "retrospective_from_saved_predictions" if historical else "executed_locally",
        "source_commit": result.get("source_commit") or source_commit,
        "notebook_path": _notebook_for(result["model"], final=True), "source_artifacts": artifacts,
        "pr_auc_trapezoid": result.get("pr_auc_trapezoid"),
        "notes": ("Original AP/F1-selected test result; F2 computed retrospectively at its frozen threshold." if historical else
                  "Exploratory: this test was already inspected under the earlier AP/F1 experiment. Not a new untouched confirmation."),
        **metrics})


def collect_local(root, source_commit=None):
    root = Path(root)
    exp = root / "data/hdfs1/experiments"
    result = []
    for directory, historical in [(exp, False), (exp / "history/ap_f1_v1", True)]:
        if not directory.exists():
            continue
        execution_commit = source_commit
        history_path = directory / "history.json"
        if historical:
            execution_commit = read_json(history_path).get("source_commit") if history_path.exists() else None
        for path in sorted((directory / "runs").glob("*/result.json")):
            row = collect_run(root, path.parent, historical=historical, source_commit=execution_commit)
            if row is not None and historical and history_path.exists():
                row["source_artifacts"].append(artifact(root, history_path, "historical_protocol"))
            if row is not None:
                result.append(row)
        row = collect_final(root, directory, historical=historical, source_commit=execution_commit)
        if row is not None and historical and history_path.exists():
            row["source_artifacts"].append(artifact(root, history_path, "historical_protocol"))
        if row is not None:
            result.append(row)
    return result


def _fmt(value, signed=False):
    if value is None:
        return "н/д"
    return f"{value:+.6f}" if signed else f"{value:.6f}"


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_results(records, path):
    groups = {}
    for row in records:
        key = (row["protocol_id"], row["evaluation_scope"], row["beta"])
        groups.setdefault(key, []).append(row)
    lines = ["# Результаты ML", "", "Источник: [metrics.jsonl](metrics.jsonl). Обновление: `python -m util.ml_metrics`.",
             "", "Сравниваем только одинаковые протоколы и способы оценки. CV, holdout и повторно использованный test не образуют общий рейтинг. `н/д` означает, что значение не опубликовано.", ""]
    for (protocol, scope, beta), rows in sorted(groups.items()):
        lines += [f"## {protocol}", "", f"Оценка: `{scope}`, beta={beta:g}.", ""]
        if protocol == ACTIVE_TEST_PROTOCOL:
            lines += ["Исследовательская оценка: test уже просматривался в AP/F1-эксперименте. Нужна будущая независимая проверка.", ""]
        if protocol.startswith("degorov42"):
            lines += ["Числа опубликованы автором, локально не воспроизведены. Полный протокол: [аудит источника](../../docs/ml/reference_degorov42.md).", ""]
        if "ap_f1" in protocol:
            lines += ["История: параметры выбирались по AP, порог по F1. F₂ вычислен позже по сохранённым прогнозам, без нового подбора.", ""]
        lines += ["| Автор | Модель | Признаки | F-beta | F-beta@0.5 | Std | Precision | Recall | F1 | AP | ROC AUC | Порог |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in sorted(rows, key=lambda x: (-x["fbeta"], x["run_id"])):
            values = [row["author"], row["model"], row["feature_set"], _fmt(row["fbeta"]),
                      _fmt(row.get("fbeta_at_0_5")), _fmt(row.get("fbeta_std")), _fmt(row.get("precision")), _fmt(row.get("recall")),
                      _fmt(row.get("f1")), _fmt(row.get("average_precision")),
                      _fmt(row.get("roc_auc")), _fmt(row.get("threshold"))]
            lines.append("| " + " | ".join(_cell(v) for v in values) + " |")
        lines.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def render_methods(records, path):
    active = [r for r in records if r["protocol_id"] == ACTIVE_VALIDATION_PROTOCOL
              and r["evaluation_scope"] == "holdout_validation" and r.get("status") == "current"]
    indexed = {(r["model"], r["feature_set"]): r for r in active}
    lines = ["# Рассмотренные методы", "", "Автор дополнений: **wtislve**. Исходная текстовая ветка degorov42 сохранена [отдельно](reference_degorov42.md). Числа ниже относятся только к нашему F₂-holdout.", "",
             "## Признаки", "", "| Представление | Что меняет |", "|---|---|",
             "| counts | Количество каждого типа события Drain |",
             "| counts_bigrams | Количества событий и соседних пар; добавляет локальный порядок |",
             "| bm25 | Взвешивает отдельные события по редкости, длине истории и насыщению повторов |", "",
             "## Модели", "", "| Метод | Роль |", "|---|---|",
             "| majority | Предсказание нормы, нижняя планка |",
             "| logreg | Линейный бейзлайн, L2 и веса классов |",
             "| tree | Нелинейные правила, глубина и веса классов |",
             "| lightgbm | Бустинг деревьев, число листьев и вес аномального класса |", "",
             "## Изменение F₂ относительно counts", "",
             "Каждый вариант получил собственный подбор параметров и порога. Разность не отделяет влияние признаков от влияния настройки.", "",
             "| Модель | counts | С биграммами | ΔF₂ | BM25 | ΔF₂ |",
             "|---|---:|---:|---:|---:|---:|"]
    for model in ("logreg", "tree", "lightgbm"):
        baseline = indexed.get((model, "counts"))
        bigrams = indexed.get((model, "counts_bigrams"))
        bm25 = indexed.get((model, "bm25"))
        value = lambda row: row["fbeta"] if row else None
        delta_bi = bigrams["fbeta"] - baseline["fbeta"] if bigrams and baseline else None
        delta_bm = bm25["fbeta"] - baseline["fbeta"] if bm25 and baseline else None
        lines.append(f"| {model} | {_fmt(value(baseline))} | {_fmt(value(bigrams))} | {_fmt(delta_bi, True)} | {_fmt(value(bm25))} | {_fmt(delta_bm, True)} |")
    if active:
        winner = max((r for r in active if r["model"] != "majority"), key=lambda r: r["fbeta"], default=None)
        if winner:
            lines += ["", f"Максимальный F₂ в этом holdout: **{winner['model']} + {winner['feature_set']}**, {_fmt(winner['fbeta'])}. Это результат подбора на validation, а не независимый test."]
    lines += ["", "## Что пока не запускалось в нашей ветке", "",
              "TF-IDF, эмбеддинги, PCA/SVD, SMOTE, undersampling, SVM, KNN, случайный лес, Isolation Forest и SSM. TF-IDF уже исследован коллегой, но это другая ветка и протокол.", "",
              "## Как читать результаты", "",
              "F₂ даёт полноте больший вес. Для выбора одновременно смотрим precision, recall и число ложных тревог. У нового F₂-test статус exploratory: этот test уже был просмотрен ранее. Прямое заявление о превосходстве над CV коллеги пока не делаем.", "",
              "Предыдущая диагностика неизменённого разбиения counts: 368 038 обучающих блоков дали 513 различных векторов; у 91 958 из 92 010 validation-блоков вектор уже встречался в fit. Незнакомых векторов было только 52. Это ранее измеренная диагностика, не новый расчёт экспортёра. Высокое качество внутри HDFS_v1 не доказывает перенос на новые паттерны или системы.", "",
              "Полные метрики: [RESULTS.md](../../reports/ml/RESULTS.md). Правила добавления: [METRICS.md](METRICS.md)."]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def update_registry(root, imports=(), source_commit=None):
    root = Path(root).resolve()
    ledger = root / "reports/ml/metrics.jsonl"
    incoming = []
    reference = root / "reports/ml/reference_degorov42.json"
    if reference.exists():
        incoming.extend(import_records(reference, root))
    incoming.extend(collect_local(root, source_commit=source_commit))
    for path in imports:
        incoming.extend(import_records(path, root))
    records = upsert_records(read_ledger(ledger), incoming)
    write_ledger(ledger, records)
    render_results(records, root / "reports/ml/RESULTS.md")
    render_methods(records, root / "docs/ml/METHODS.md")
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--import", dest="imports", type=Path, action="append", default=[])
    parser.add_argument("--source-commit", default=None, help="Explicit execution source SHA, if known")
    args = parser.parse_args(argv)
    records = update_registry(args.root, args.imports, source_commit=args.source_commit)
    print(f"Metrics registry: {len(records)} unique runs; reports/ml/metrics.jsonl")


if __name__ == "__main__":
    main()
