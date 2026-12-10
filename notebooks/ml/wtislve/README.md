# wtislve: HDFS_v1

Одинаковая validation для всех комбинаций. Параметры и порог подобраны по F₂. Isolation Forest обучен без меток; параметры и порог выбраны по размеченной validation.

Drain: количества шаблонов в блоке. Drain + биграммы: дополнительно количества соседних пар. BM25 по Drain: взвешенные количества шаблонов.

| Метод | F₂ |
|---|---:|
| Логрег + Drain | 0.995858 |
| Логрег + BM25 по Drain | 0.995933 |
| Логрег + Drain + биграммы | 0.996224 |
| Дерево решений + Drain | 0.991925 |
| Дерево решений + BM25 по Drain | 0.996811 |
| Дерево решений + Drain + биграммы | 0.992590 |
| LightGBM + Drain | 0.998813 |
| LightGBM + BM25 по Drain | 0.999184 |
| LightGBM + Drain + биграммы | 0.998664 |
| Isolation Forest + Drain | 0.831686 |
| Isolation Forest + BM25 по Drain | 0.816562 |
| Isolation Forest + Drain + биграммы | 0.637849 |
| Всегда Normal | 0.000000 |

Текущий выбор: **LightGBM + BM25 по Drain**. F₂ на validation: 0.999184.
F₂ на test: 0.998991. Test использовался ранее; оценка исследовательская.

[Подготовка](01_data_preparation.ipynb) · [Признаки](02_features.ipynb) · [Бейзлайны](03_baselines.ipynb) · [Деревья](04_trees.ipynb) · [Оценка](05_evaluation.ipynb) · [Isolation Forest](06_isolation_forest.ipynb).
