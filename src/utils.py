"""Общие вещи для всех ноутбуков: загрузка данных, метрика NDCG@10, фолды и обёртки над LightGBM."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
SUB_DIR = ROOT / "submissions"
PACK_SCRIPT = ROOT / "pack_submission.py"

HIDDEN_MARKER = "[скрыто]"
STR_COLS = ("search_id", "item_id", "query", "title")
INT32_COLS = ("day", "category", "location_id")
USER_BASE_COLS = (
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
)
FLOAT32_COLS = (
    "pctr",
    "item_age_days",
    *USER_BASE_COLS,
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
)
BASE_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    *USER_BASE_COLS,
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
CAT_FEATURES = ["category"]

DEFAULT_LGBM_PARAMS = {
    "objective": "lambdarank",
    "label_gain": [0, 1, 2, 3],
    "lambdarank_truncation_level": 12,
    "n_estimators": 1500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def read_raw_csv(path, is_train=True):
    """Читаем исходный csv.gz с явными типами: так он занимает в разы меньше памяти."""
    dtypes = {c: "string" for c in STR_COLS}
    for c in INT32_COLS:
        dtypes[c] = "int32"
    num_cols = [*INT32_COLS, "price", *FLOAT32_COLS]
    if is_train:
        dtypes["target"] = "int32"
        num_cols = [*num_cols, "target"]
    # цена бывает больше 3e9, в int32 не влезает
    dtypes["price"] = "int64"
    for c in FLOAT32_COLS:
        dtypes[c] = "float32"

    df = pd.read_csv(path, dtype=dtypes, keep_default_na=False, na_values={c: [""] for c in num_cols})
    # в текстовых колонках пустые значения не нужны, оставляем пустые строки
    for c in STR_COLS:
        if df[c].isna().any():
            df[c] = df[c].fillna("")
    return df


def load_data(force=False, cols_train=None, cols_test=None):
    """Читаем train/test. Первый раз перекладываем csv.gz в parquet — дальше читается секунды."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr_pq = CACHE_DIR / "train.parquet"
    te_pq = CACHE_DIR / "test.parquet"

    if force or not tr_pq.exists():
        print("Конвертируем train.csv.gz в cache/train.parquet ...")
        read_raw_csv(DATA_DIR / "train.csv.gz", is_train=True).to_parquet(tr_pq, index=False, compression="zstd")
    if force or not te_pq.exists():
        print("Конвертируем test.csv.gz в cache/test.parquet ...")
        read_raw_csv(DATA_DIR / "test.csv.gz", is_train=False).to_parquet(te_pq, index=False, compression="zstd")

    return pd.read_parquet(tr_pq, columns=cols_train), pd.read_parquet(te_pq, columns=cols_test)


def ndcg_per_search(df, score_col="score", k=10):
    """NDCG@10 по каждой выдаче, где было хотя бы одно действие.

    Сортировка ровно как в сабмите: скор по убыванию, при равных скорах выше объявление
    с меньшим item_id. Вклад считается как target / log2(позиция + 1), позиции с единицы.
    """
    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"в колонке {score_col} есть NaN или бесконечность")
    targets = df["target"].to_numpy(dtype=np.float64)
    if (targets < 0).any():
        raise ValueError("target не может быть отрицательным")

    work = pd.DataFrame({"search_id": df["search_id"], "item_id": df["item_id"], "target": targets, "score": scores})
    pos_mask = work.groupby("search_id", sort=False)["target"].transform("max").to_numpy() > 0
    d = work[pos_mask]
    empty = pd.DataFrame(columns=["search_id", "ndcg", "dcg", "idcg", "max_target", "n_contacts", "top_k_contacts"])
    if len(d) == 0:
        return empty

    # зачётный порядок
    d = d.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True], kind="mergesort")
    pos = d.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    dcg_part = d["target"].to_numpy() / np.log2(pos + 1)
    top = pos <= k
    dcg = d.loc[top].assign(v=dcg_part[top]).groupby("search_id", sort=False)["v"].sum()

    # идеальный порядок — просто по убыванию target
    ideal_pos = d.groupby("search_id", sort=False)["target"].rank(ascending=False, method="first").to_numpy()
    ideal_part = d["target"].to_numpy() / np.log2(ideal_pos + 1)
    idcg = d.loc[ideal_pos <= k].assign(v=ideal_part[ideal_pos <= k]).groupby("search_id", sort=False)["v"].sum()
    idcg = idcg.reindex(dcg.index)

    out = pd.DataFrame({"search_id": dcg.index})
    out["ndcg"] = np.divide(dcg.to_numpy(), idcg.to_numpy(), out=np.zeros(len(dcg)), where=idcg.to_numpy() > 0)
    out["dcg"] = dcg.to_numpy()
    out["idcg"] = idcg.to_numpy()
    out["max_target"] = d.groupby("search_id", sort=False)["target"].max().to_numpy().astype(np.int32)
    out["n_contacts"] = d.loc[d["target"] == 3].groupby("search_id", sort=False).size().reindex(dcg.index, fill_value=0).to_numpy()
    out["top_k_contacts"] = (
        d.loc[top & (d["target"] == 3)].groupby("search_id", sort=False).size().reindex(dcg.index, fill_value=0).to_numpy()
    )

    # для разбивки метрики по дням и по наличию истории
    meta_cols = [c for c in ("day", "user_history_present") if c in df.columns]
    if meta_cols:
        meta = df.loc[pos_mask, ["search_id", *meta_cols]].groupby("search_id", sort=False, as_index=False).first()
        out = out.merge(meta, on="search_id", how="left", sort=False)
    return out


def ndcg_at_10(df, score_col="score"):
    per_search = ndcg_per_search(df, score_col=score_col, k=10)
    return 0.0 if per_search.empty else float(per_search["ndcg"].mean())


def eval_ranking(df, score_col="score"):
    """Кроме NDCG@10 отдаём ещё метрики по контактам и разбивку по дням — удобно смотреть прогресс."""
    per_search = ndcg_per_search(df, score_col=score_col, k=10)
    if per_search.empty:
        return {"ndcg@10": 0.0, "n_pos_searches": 0}

    res = {"ndcg@10": float(per_search["ndcg"].mean()), "n_pos_searches": int(len(per_search))}

    with_contact = per_search[per_search["max_target"] == 3]
    res["ndcg_contact"] = float(with_contact["ndcg"].mean()) if len(with_contact) else None

    total_contacts = int(per_search["n_contacts"].sum())
    res["top10_contact_recall"] = (
        float(per_search["top_k_contacts"].sum() / total_contacts) if total_contacts > 0 else None
    )

    if "day" in per_search.columns:
        res["by_day"] = {int(day): float(g["ndcg"].mean()) for day, g in per_search.groupby("day", sort=True)}
    if "user_history_present" in per_search.columns:
        uhp = per_search["user_history_present"].astype("object").where(per_search["user_history_present"].notna(), "missing")
        res["by_user_history"] = {
            ("missing" if key == "missing" else str(int(float(key)))): float(g["ndcg"].mean())
            for key, g in per_search.groupby(uhp, sort=True)
        }
    return res


def make_folds(train, n_splits=5, seed=42, force=False, save_path=None):
    """5 фолдов так, чтобы одна выдача целиком попадала в один фолд и классы были примерно поровну."""
    if save_path is not False:
        pq_path = Path(save_path) if save_path is not None else (CACHE_DIR / "folds.parquet")
        csv_path = pq_path.with_suffix(".csv")
        if pq_path.exists() and not force:
            folds = pd.read_parquet(pq_path)
            if not csv_path.exists():
                folds.to_csv(csv_path, index=False)
            return folds

    # одна строка на выдачу
    agg = {"max_t": ("target", "max")}
    if "day" in train.columns:
        agg["day"] = ("day", "first")
    if "category" in train.columns:
        agg["cat"] = ("category", "first")
    searches = train.groupby("search_id", sort=False, as_index=False).agg(**agg)

    # стратифицируем по (день, макс. target, категория), но если таких групп мало — по более крупным
    strat = searches["max_t"].astype(str)
    if "day" in searches.columns and "cat" in searches.columns:
        fine = searches["day"].astype(str) + "_" + strat + "_" + searches["cat"].astype(str)
        coarse = searches["day"].astype(str) + "_" + strat
        strat = fine.where(fine.map(fine.value_counts()) >= n_splits, coarse)
    elif "day" in searches.columns:
        strat = searches["day"].astype(str) + "_" + strat
    if (strat.value_counts() < n_splits).any():
        strat = searches["max_t"].astype(str)
        if (strat.value_counts() < n_splits).any():
            strat = pd.Series("all", index=searches.index)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.full(len(searches), -1, dtype=np.int32)
    dummy = np.zeros((len(searches), 1), dtype=np.int8)
    for fold, (_, val_idx) in enumerate(splitter.split(dummy, strat.to_numpy(), groups=searches["search_id"].to_numpy())):
        fold_ids[val_idx] = fold

    folds = pd.DataFrame({"search_id": searches["search_id"].astype("string"), "fold": fold_ids})
    if save_path is not False:
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        folds.to_parquet(pq_path, index=False, compression="zstd")
        folds.to_csv(csv_path, index=False)
    return folds


def temporal_mask(train, train_days=(0, 1, 2), val_days=(4,)):
    """Проверка на будущем: учимся на первых днях, проверяемся на последнем."""
    days = train["day"].to_numpy()
    return np.isin(days, train_days), np.isin(days, val_days)


def _prep_lgbm_slice(df, feats, pos_only=True):
    """LightGBM нужен список групп (размеры выдач), поэтому строки сортируем по search_id."""
    work = df
    if pos_only:
        work = work.loc[work.groupby("search_id", sort=False)["target"].transform("max").to_numpy() > 0]
    sids = work["search_id"].to_numpy()
    if len(sids) and (int(np.sum(sids[1:] != sids[:-1])) + 1 != work["search_id"].nunique()):
        work = work.sort_values("search_id", kind="mergesort")
    groups = work.groupby("search_id", sort=False).size().to_numpy(dtype=np.int32)
    return work[list(feats)], work["target"].to_numpy(dtype=np.int32), groups


def fit_lgbm(df_tr, df_va, feats, params=None, cats=CAT_FEATURES, early_stop=100, pos_only=True):
    """Обучаем LightGBM-ранкер с ранней остановкой на валидации."""
    import lightgbm as lgb

    cfg = {**DEFAULT_LGBM_PARAMS, **(params or {})}
    if cfg.get("label_gain") is None:
        cfg.pop("label_gain", None)
    X_tr, y_tr, g_tr = _prep_lgbm_slice(df_tr, feats, pos_only=pos_only)
    X_va, y_va, g_va = _prep_lgbm_slice(df_va, feats, pos_only=pos_only)
    use_cats = [c for c in (cats or []) if c in feats]

    model = lgb.LGBMRanker(**cfg)
    fit_kw = {
        "group": g_tr,
        "eval_group": [g_va],
        "eval_at": [10],
        "categorical_feature": use_cats if use_cats else "auto",
        "callbacks": [lgb.early_stopping(early_stop, first_metric_only=True, verbose=False)],
    }
    # в новых версиях LightGBM eval_set для sklearn-обёртки заменили на eval_X/eval_y
    if tuple(int(x) for x in lgb.__version__.split(".")[:2]) >= (4, 7):
        fit_kw["eval_X"] = X_va
        fit_kw["eval_y"] = y_va
    else:
        fit_kw["eval_set"] = [(X_va, y_va)]
    model.fit(X_tr, y_tr, **fit_kw)
    return model


def run_lgbm_cv(train, folds, feats, test=None, params=None, cats=CAT_FEATURES, verbose=True):
    """Кросс-валидация по готовым фолдам: возвращаем OOF, усреднённый прогноз на тест и метрики."""
    fold_map = pd.Series(folds["fold"].to_numpy(), index=folds["search_id"])
    row_folds = train["search_id"].map(fold_map).to_numpy(dtype=np.int32)

    oof = np.full(len(train), np.nan, dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64) if test is not None else None
    fold_scores, gains = [], []

    for fold in range(int(folds["fold"].nunique())):
        va_mask = row_folds == fold
        df_tr, df_va = train.loc[~va_mask], train.loc[va_mask]
        model = fit_lgbm(df_tr, df_va, feats, params=params, cats=cats)

        preds = model.predict(df_va[list(feats)], num_iteration=model.best_iteration_)
        oof[va_mask] = preds
        score = ndcg_at_10(df_va[["search_id", "item_id", "target"]].assign(score=preds))
        fold_scores.append({"fold": fold, "ndcg@10": score, "best_iter": int(model.best_iteration_)})
        gains.append(model.booster_.feature_importance("gain"))
        if verbose:
            print(f"  Фолд {fold}: NDCG@10 = {score:.6f} (итераций {model.best_iteration_})")
        if test is not None:
            test_preds += model.predict(test[list(feats)], num_iteration=model.best_iteration_) / int(folds["fold"].nunique())

    eval_cols = [c for c in ("search_id", "item_id", "target", "day", "user_history_present") if c in train.columns]
    metrics = eval_ranking(train[eval_cols].assign(score=oof))
    importance = (
        pd.DataFrame({"feature": list(feats), "mean_gain": np.mean(gains, axis=0)})
        .sort_values("mean_gain", ascending=False)
        .reset_index(drop=True)
    )
    return {"oof": oof, "test": test_preds, "metrics": metrics, "folds": fold_scores, "importance": importance}


def validate_submission(sub, candidates):
    """Проверяем, что сабмит совпадает по ключам с sample_submission и скоры конечные."""
    preds = (
        sub.copy()
        if isinstance(sub, pd.DataFrame)
        else pd.read_csv(sub, dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False, float_precision="round_trip")
    )
    keys = (
        candidates[["search_id", "item_id"]].copy()
        if isinstance(candidates, pd.DataFrame)
        else pd.read_csv(candidates, usecols=["search_id", "item_id"], dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False)
    )

    if list(preds.columns) != ["search_id", "item_id", "score"]:
        raise ValueError("ожидаются ровно три колонки: search_id, item_id, score")

    for frame in (keys, preds):
        if frame.empty or frame[["search_id", "item_id"]].isna().any().any() or frame[["search_id", "item_id"]].eq("").any().any():
            raise ValueError("пустые или отсутствующие search_id/item_id")
        if frame.duplicated(["search_id", "item_id"]).any():
            raise ValueError("есть повторяющиеся пары (search_id, item_id)")

    scores = pd.to_numeric(preds["score"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(scores).all():
        raise ValueError("скоры должны быть конечными числами")
    if len(preds) != len(keys):
        raise ValueError("число строк в сабмите не совпадает с числом кандидатов")

    merged = keys.merge(
        preds[["search_id", "item_id"]].assign(score=scores),
        on=["search_id", "item_id"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if merged["score"].isna().any():
        raise ValueError("ключи сабмита не совпадают с кандидатами")
    return merged


def save_and_pack_submission(test_keys, scores, csv_path, txt_path=None, candidates_path=None):
    """Сохраняем csv и сразу упаковываем его в текст для Stepik через pack_submission.py."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame(
        {
            "search_id": test_keys["search_id"].astype("string"),
            "item_id": test_keys["item_id"].astype("string"),
            "score": np.asarray(scores, dtype=np.float64),
        }
    )
    aligned = validate_submission(sub_df, test_keys)
    aligned.to_csv(csv_path, index=False)
    info = {"csv_path": str(csv_path), "n_rows": len(aligned)}

    if txt_path is not None:
        txt_path = Path(txt_path)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        if txt_path.exists():
            txt_path.unlink()
        candidates = Path(candidates_path) if candidates_path is not None else (DATA_DIR / "test.csv.gz")
        proc = subprocess.run(
            [sys.executable, str(PACK_SCRIPT), str(csv_path), "--candidates", str(candidates), "--output", str(txt_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout)
        lines = txt_path.read_text(encoding="ascii").strip().splitlines()
        info.update({"txt_path": str(txt_path), "txt_bytes": txt_path.stat().st_size, "fingerprint": lines[1]})
    return info
