# Ранжирование объявлений в поиске Авито (NDCG@10)

Воспроизводимое решение задачи поискового ранжирования (`target ∈ {0, 1, 3}`, метрика `NDCG@10` с линейными весами и лексикографическим тай-брейком по `item_id`).

## Структура проекта

```text
DS-search-ranking/
├── pack_submission.py                  # Упаковщик прогнозов под Stepik
├── src/
│   ├── utils.py                        # Кэш parquet, точный NDCG@10, 5-fold StratifiedGroupKFold + Temporal split, LightGBM, сабмит
│   ├── features.py                     # Stage 2 фичи: таблично-выдачные, leak-free OOF-статистики, IR / within-slate BM25 / транслит
│   └── neural.py                       # Stage 3 нейросети на Apple M4 MPS: 64-d LSA, InfoNCE Bi-Encoder, OOF Cross-Ranker, SetRank
├── tests/
│   └── test_core.py                    # Юнит-тесты метрики, фолдов, отсутствия утечек, IR-краевых случаев и SetRank
└── notebooks/
    ├── 01_eda_and_baseline.ipynb       # EDA, разбор дрейфа дней 8..12, бейзлайн LightGBM и первый сабмит
    ├── 02_features_and_ir.ipynb        # Контекстные/OOF/IR-признаки и пошаговая абляция
    └── 03_nlp_models_and_ensemble.ipynb# Нейросетевые NLP-сигналы, 6 моделей Level-1, SetRank MPS и Nested-CV ансамбль
```

*(Папки `data/`, `cache/` и генерируемые `submissions/*.csv`, `submissions/*.txt` исключены из git через `.gitignore`.)*

## Результаты экспериментов

| Этап / Модель | Фичей | 5-fold OOF NDCG@10 | OOF Контакты (`y=3`) | Recall@10 контактов | Temporal день 4 NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Константа `0` (порядок `item_id`) | — | `0.176167` | — | — | — |
| Сырой `pctr` | 1 | `0.274857` | `0.315195` | `0.4923` | `0.263564` |
| Эвристика `pctr + 0.1*(user_item_views > 0)` | 2 | `0.281095` | `0.324946` | — | — |
| Stage 1: `LightGBM lambdarank` (база) | 15 | `0.289382` | `0.339709` | `0.5223` | `0.267471` |
| Stage 2: + Tabular & Slate | 110 | `0.290794` | `0.337682` | `0.5268` | `0.268349` |
| Stage 2: + Leak-Free OOF | 136 | `0.297540` | `0.350313` | `0.5453` | `0.268871` |
| Stage 2: + Classical & Within-Slate IR | 208 | `0.314236` | `0.375068` | `0.5682` | `0.290945` |
| Stage 3: `LightGBM lambdarank` (+Neural NLP) | 229 | `0.316454` | `0.377500` | `0.5784` | `0.288287` |
| Stage 3: `CatBoost YetiRank` | 229 | `0.318146` | `0.378886` | `0.5810` | `0.300033` |
| Stage 3: `LightGBM Pointwise EU` (`P(>=1)+2P(=3)`) | 229 | `0.319877` | `0.382176` | `0.5855` | `0.296565` |
| Stage 3: `LightGBM rank_xendcg` | 229 | `0.320231` | `0.385064` | `0.5931` | `0.298725` |
| Stage 3: `PyTorch SetRank` (`MPS`) | 229 | `0.320397` | `0.382804` | `0.5912` | `0.298166` |
| Stage 3: `XGBoost rank:ndcg` (`ndcg_exp_gain=False`) | 229 | `0.320631` | `0.379060` | `0.5791` | `0.292938` |
| **Stage 3: Nested-CV Ensemble (z-score)** | **6 мод.** | **`0.327806`** | **`0.392318`** | **`0.5931`** | **`0.305411`** |

Веса финального ансамбля (усреднённые по 5 вложенным фолдам после внутривыдачной z-score нормализации): `SetRank NN` (`0.409`), `LightGBM Pointwise EU` (`0.289`), `LightGBM lambdarank` (`0.094`), `XGBoost rank:ndcg` (`0.078`), `LightGBM rank_xendcg` (`0.073`), `CatBoost YetiRank` (`0.056`).

## Как воспроизвести

В проекте используются два локальных Python-окружения (через `cache/*.parquet` и `cache/*.npz`/`.npy`):
- **Python 3.14** (`python3`): `pyarrow`, `lightgbm`, `xgboost`, `catboost`, `scikit-learn`, `jupyter`.
- **Conda `base`** (`/opt/miniconda3/bin/python`): `torch 2.15.0` с поддержкой Apple Silicon `MPS` (без `pyarrow`, чтобы не смешивать `lightgbm` и `torch` OpenMP в одном процессе).

```bash
# 1. Прогон юнит-тестов (в обоих окружениях)
python3 -m unittest discover -s tests -v
/opt/miniconda3/bin/python -m unittest discover -s tests -v

# 2. Предрасчёт нейросетевых NLP-признаков на MPS (LSA + InfoNCE Bi-Encoder + OOF Cross-Ranker)
/opt/miniconda3/bin/python -m src.neural --step nlp_features --epochs 5

# 3. Выполнение ноутбуков по порядку (или интерактивно в Jupyter)
# notebooks/01_eda_and_baseline.ipynb -> 02_features_and_ir.ipynb -> 03_nlp_models_and_ensemble.ipynb

# 4. Проверка и упаковка финального сабмита
python3 pack_submission.py submissions/final_submission.csv --candidates data/test.csv.gz --output submissions/final_top10.txt
```
