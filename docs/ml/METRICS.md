# Общий журнал метрик

Источник истины: [reports/ml/metrics.jsonl](../../reports/ml/metrics.jsonl). Читаемая таблица: [RESULTS.md](../../reports/ml/RESULTS.md). Методы и изменения качества: [METHODS.md](METHODS.md).

## Обновление

```bash
python -m util.ml_metrics
python -m util.ml_metrics --import reports/ml/new_author_results.json
```

Экспортёр переносит опубликованные результаты degorov42, наши активные F₂-запуски и архив AP/F1. Повторный запуск обновляет строки по стабильному run_id, не дублирует их. Новому протоколу или способу оценки нужен новый run_id. Сгенерированные таблицы вручную не редактируем.

## Что записывать

Обязательные поля: run_id, author, dataset, model, feature_set, beta, fbeta, protocol_id, evaluation_scope, stage, score_origin, threshold_policy, notebook_path, source_artifacts.

Дополнительно: n_fit, n_eval, n_test, порог, F1, precision, recall, AP, ROC AUC, std по folds, параметры модели, source_commit. Неизвестные значения сохраняем как null. Порог задаётся вместе с правилом его выбора. SHA файлов позволяет проверить происхождение чисел; source_commit остаётся null, если коммит выполнения неизвестен. Опция `--source-commit SHA` допустима только при известном соответствии кода запуску.

`fbeta` относится к указанному threshold; `fbeta_at_0_5` отдельно показывает качество при стандартном пороге. У источника degorov42 порог 0.5, у наших моделей он подбирается на validation. Эти режимы нельзя незаметно подменять друг другом.

У наших grid-search запусков `grid_prediction_rule=estimator.predict`: при точном равенстве вероятностей 0.5 sklearn выбирает класс 0. Последующий подбор порога и наш F₂@0.5 используют `threshold_prediction_rule=score >= threshold`. Поэтому F₂@0.5 может отличаться от grid-оценки при точных равенствах. Это явно разделённые этапы, не ошибка вычисления F₂. В исходном ноутбуке коллеги используется estimator.predict.

Для CV размеры описывают весь оцениваемый пул, а не один fold. Общий F₂ по OOF-прогнозам и средний F₂ по folds записываем с разными evaluation_scope. Std по folds не заменяет доверительный интервал.

## Пример результата коллеги

JSON может содержать одну запись, список записей или объект с source, protocol и runs.

```json
{
  "run_id": "new_author_model_features_holdout_v1",
  "author": "new_author",
  "dataset": "HDFS_v1",
  "model": "model_name",
  "feature_set": "feature_name",
  "beta": 2,
  "fbeta": 0.99,
  "protocol_id": "new_author_holdout_v1",
  "evaluation_scope": "holdout_validation",
  "stage": "validation",
  "score_origin": "reported_not_reproduced",
  "threshold": 0.5,
  "threshold_policy": "fixed_0.5",
  "notebook_path": "notebooks/ml/new_author/research.ipynb",
  "source_artifacts": [{"path": "notebooks/ml/new_author/research.ipynb", "sha256": null}],
  "notes": "Указать split, обучение преобразований и подбор параметров."
}
```

## Правила сравнения

- Целевая метрика проекта: F-beta при beta=2. Сравниваем только одинаковые beta и протоколы.
- Наши F₂-holdout, reference CV и история AP/F1 представлены отдельно. Нельзя объявлять победу над CV по одной holdout-цифре.
- Исторический F₂ вычисляется по сохранённым прогнозам на прежнем пороге. Параметры и порог задним числом не переоптимизируются.
- Внешний test уже просматривался при AP/F1. Новая оценка на нём имеет `test_reused=true`, `status=exploratory` и не считается новой независимой проверкой.
- Validation-результат после выбора параметров и порога является результатом подбора. Нужна последующая независимая оценка.

## Единый формат исследования

В каждом авторском исследовании: автор и источник, данные и split, очистка, признаки, модели, регуляризация и поиск параметров, F₂ и вспомогательные метрики, ошибки, краткие выводы. Оригинальные исследования сохраняем отдельно; общий обзор сшиваем через журнал, не через копирование чужих ячеек в один файл.
