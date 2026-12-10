# Журнал метрик

[Таблица](../../reports/ml/RESULTS.md) · [Данные JSONL](../../reports/ml/metrics.jsonl) · [Эффект методов](METHODS.md).

Обновление из корня:

```bash
python -m util.ml_metrics
python -m util.ml_metrics --import reports/ml/new_author_results.json
```

Записи обновляются по run_id. Для нового протокола нужен новый run_id. CV, validation и test записываются отдельно. Неизвестные значения: null.

Сводные README и таблицы формируются из журнала этой же командой. Новые результаты добавляются в JSON/JSONL, а не правятся вручную в таблицах.

Общие выводы в `notebooks/ml/README.md` редактируются между маркерами `team-notes:start` и `team-notes:end`. При обновлении таблиц этот текст сохраняется.

## Формат

```json
{
  "run_id": "author_model_features_holdout_v1",
  "author": "author",
  "dataset": "HDFS_v1",
  "model": "model_name",
  "feature_set": "feature_name",
  "beta": 2,
  "fbeta": 0.99,
  "protocol_id": "author_holdout_v1",
  "evaluation_scope": "holdout_validation",
  "stage": "validation",
  "score_origin": "reported_not_reproduced",
  "threshold": 0.5,
  "threshold_policy": "fixed_0.5",
  "notebook_path": "notebooks/ml/author/research.ipynb",
  "source_artifacts": [{"path": "notebooks/ml/author/research.ipynb", "sha256": null}]
}
```

Дополнительные поля: precision, recall, f1, average_precision, roc_auc, размеры выборок, параметры, source_commit. `--source-commit SHA` указывается для известной версии выполненного кода.

## Протокол

Основная метрика: F₂. `fbeta` относится к выбранному порогу; `fbeta_at_0_5` сохраняется отдельно. Grid использует predict, подбор порога использует score ≥ t. При точных 0.5 решения могут различаться.

Средний F₂ по folds и общий F₂ по OOF-прогнозам имеют разные evaluation_scope. Наш повторный test помечен `test_reused=true`, `status=exploratory`.

Структура исследования: данные, очистка, признаки, модели, подбор параметров, метрики, выводы. Авторские ноутбуки сохраняются отдельно.

Isolation Forest: `reports/ml/isolation_forest.json` импортируется автоматически. `score = -score_samples` не является вероятностью; Brier оставлен null. Лес обучается без меток, настройка использует размеченную validation. Test зафиксированного inner-fit леса хранится отдельным протоколом `wtislve_outer_test_isolation_forest_f2_v1`.
