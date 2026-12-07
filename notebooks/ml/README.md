# ML: HDFS_v1

Основная метрика: F₂. Протоколы CV, validation и test записываются отдельно.

| Автор | Исследование |
|---|---|
| degorov42 | [Очистка текста, BoW/TF-IDF/BM25, логрег, 5-fold CV](degorov42/ml_degorov42.ipynb) |
| wtislve | [Drain, биграммы, BM25 событий, логрег, деревья](wtislve/00_overview.ipynb) |

Этапы wtislve: [данные](wtislve/01_data_preparation.ipynb), [признаки](wtislve/02_features.ipynb), [бейзлайны](wtislve/03_baselines.ipynb), [деревья](wtislve/04_trees.ipynb), [результаты](wtislve/05_evaluation.ipynb).

[Метрики](../../reports/ml/RESULTS.md) · [Эффект методов](../../docs/ml/METHODS.md) · [Формат записей](../../docs/ml/METRICS.md).

Запуск из корня: `python -m util.run_hdfs1_experiments`. Перед первым запуском нужен этап подготовки данных.
