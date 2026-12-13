import os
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
    int32_cols = (*INT32_COLS, "target") if is_train else INT32_COLS
    num_cols = (*int32_cols, "price", *FLOAT32_COLS)
    dtypes = {c: "string" for c in STR_COLS}
    for c in int32_cols:
        dtypes[c] = "int32"
    dtypes["price"] = "int64"  # max price ~3e9 overflows int32
    for c in FLOAT32_COLS:
        dtypes[c] = "float32"

    df = pd.read_csv(
        path,
        dtype=dtypes,
        keep_default_na=False,
        na_values={c: [""] for c in num_cols},
    )
    for c in STR_COLS:
        if df[c].isna().any():
            df[c] = df[c].fillna("")
    return df


def load_data(force=False, cols_train=None, cols_test=None):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr_pq = CACHE_DIR / "train.parquet"
    te_pq = CACHE_DIR / "test.parquet"

    if force or not tr_pq.exists():
        print("Converting train.csv.gz -> cache/train.parquet ...")
        tr = read_raw_csv(DATA_DIR / "train.csv.gz", is_train=True)
        tr.to_parquet(tr_pq, index=False, compression="zstd")
    if force or not te_pq.exists():
        print("Converting test.csv.gz -> cache/test.parquet ...")
        te = read_raw_csv(DATA_DIR / "test.csv.gz", is_train=False)
        te.to_parquet(te_pq, index=False, compression="zstd")

    return pd.read_parquet(tr_pq, columns=cols_train), pd.read_parquet(te_pq, columns=cols_test)


def ndcg_per_search(df, score_col="score", k=10):
    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"{score_col} contains NaN or inf")
    targets = df["target"].to_numpy(dtype=np.float64)
    if (targets < 0).any():
        raise ValueError("target cannot be negative")

    work = pd.DataFrame(
        {"search_id": df["search_id"], "item_id": df["item_id"], "target": targets, score_col: scores}
    )
    pos_mask = work.groupby("search_id", sort=False)["target"].transform("max").to_numpy() > 0
    if not pos_mask.any():
        return pd.DataFrame(columns=["search_id", "ndcg", "dcg", "idcg", "max_target", "n_contacts", "top_k_contacts"])

    # Sort identically to pack_submission.py for exact lexicographic tie-breaking
    ranked = work.loc[pos_mask].sort_values(["search_id", score_col, "item_id"], ascending=[True, False, True])
    sids = ranked["search_id"].to_numpy()
    n = len(ranked)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = sids[1:] != sids[:-1]

    g_idx = np.cumsum(is_new) - 1
    n_groups = int(g_idx[-1]) + 1
    starts = np.flatnonzero(is_new)
    pos = np.arange(n) - starts[g_idx]
    discounts = 1.0 / np.log2(np.arange(1, k + 1, dtype=np.float64) + 1.0)
    t_arr = ranked["target"].to_numpy(dtype=np.float64)

    top = pos < k
    dcg = np.bincount(g_idx[top], weights=t_arr[top] * discounts[pos[top]], minlength=n_groups)

    ideal_ord = np.lexsort((-t_arr, g_idx))
    id_grp = g_idx[ideal_ord]
    id_t = t_arr[ideal_ord]
    id_pos = np.arange(n) - starts[id_grp]
    id_top = id_pos < k
    idcg = np.bincount(id_grp[id_top], weights=id_t[id_top] * discounts[id_pos[id_top]], minlength=n_groups)

    out = pd.DataFrame(
        {
            "search_id": sids[starts],
            "ndcg": np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0),
            "dcg": dcg,
            "idcg": idcg,
            "max_target": np.maximum.reduceat(t_arr, starts).astype(np.int32),
            "n_contacts": np.bincount(g_idx, weights=(t_arr == 3).astype(np.float64), minlength=n_groups).astype(np.int32),
            "top_k_contacts": np.bincount(g_idx[top], weights=(t_arr[top] == 3).astype(np.float64), minlength=n_groups).astype(np.int32),
        }
    )
    meta_cols = [c for c in ("day", "user_history_present") if c in df.columns]
    if meta_cols:
        meta = df.loc[pos_mask, ["search_id", *meta_cols]].groupby("search_id", sort=False, as_index=False).first()
        out = out.merge(meta, on="search_id", how="left", sort=False)
    return out


def ndcg_at_10(df, score_col="score"):
    ps = ndcg_per_search(df, score_col=score_col, k=10)
    return 0.0 if ps.empty else float(ps["ndcg"].mean())


def eval_ranking(df, score_col="score"):
    ps = ndcg_per_search(df, score_col=score_col, k=10)
    if ps.empty:
        return {"ndcg@10": 0.0, "n_pos_searches": 0}
    c3 = ps[ps["max_target"] == 3]
    tot_c = int(ps["n_contacts"].sum())
    res = {
        "ndcg@10": float(ps["ndcg"].mean()),
        "n_pos_searches": int(len(ps)),
        "ndcg_contact": float(c3["ndcg"].mean()) if not c3.empty else None,
        "top10_contact_recall": float(ps["top_k_contacts"].sum() / tot_c) if tot_c > 0 else None,
    }
    if "day" in ps.columns:
        res["by_day"] = {int(d): float(g["ndcg"].mean()) for d, g in ps.groupby("day", sort=True)}
    if "user_history_present" in ps.columns:
        uh = ps["user_history_present"].astype("object").where(ps["user_history_present"].notna(), "missing")
        res["by_user_history"] = {
            ("missing" if k == "missing" else str(int(float(k)))): float(g["ndcg"].mean())
            for k, g in ps.groupby(uh, sort=True)
        }
    return res


def make_folds(train, n_splits=5, seed=42, force=False, save_path=None):
    if save_path is not False:
        pq_path = Path(save_path) if save_path is not None else (CACHE_DIR / "folds.parquet")
        csv_path = pq_path.with_suffix(".csv")
        if pq_path.exists() and not force:
            folds = pd.read_parquet(pq_path)
            if not csv_path.exists():
                folds.to_csv(csv_path, index=False)
            return folds

    agg = {"max_t": ("target", "max")}
    if "day" in train.columns:
        agg["day"] = ("day", "first")
    if "category" in train.columns:
        agg["cat"] = ("category", "first")
    searches = train.groupby("search_id", sort=False, as_index=False).agg(**agg)

    strat = searches["max_t"].astype(str)
    if "day" in searches.columns and "cat" in searches.columns:
        fine = searches["day"].astype(str) + "_" + strat + "_" + searches["cat"].astype(str)
        day_t = searches["day"].astype(str) + "_" + strat
        strat = fine.where(fine.map(fine.value_counts()) >= n_splits, day_t)
    elif "day" in searches.columns:
        strat = searches["day"].astype(str) + "_" + strat
    if (strat.value_counts() < n_splits).any():
        strat = searches["max_t"].astype(str)
        if (strat.value_counts() < n_splits).any():
            strat = pd.Series("all", index=searches.index)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.full(len(searches), -1, dtype=np.int32)
    dummy = np.zeros((len(searches), 1), dtype=np.int8)
    for f, (_, va_pos) in enumerate(sgkf.split(dummy, strat.to_numpy(), groups=searches["search_id"].to_numpy())):
        fold_ids[va_pos] = f

    folds = pd.DataFrame({"search_id": searches["search_id"].astype("string"), "fold": fold_ids})
    if save_path is not False:
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        folds.to_parquet(pq_path, index=False, compression="zstd")
        folds.to_csv(csv_path, index=False)
    return folds


def temporal_mask(train, train_days=(0, 1, 2), val_days=(4,)):
    days = train["day"].to_numpy()
    return np.isin(days, train_days), np.isin(days, val_days)


def _prep_lgbm_slice(df, feats, pos_only=True):
    work = df
    if pos_only:
        work = work.loc[work.groupby("search_id", sort=False)["target"].transform("max").to_numpy() > 0]
    sids = work["search_id"].to_numpy()
    if len(sids) and (int(np.sum(sids[1:] != sids[:-1])) + 1 != work["search_id"].nunique()):
        work = work.sort_values("search_id", kind="mergesort")
    groups = work.groupby("search_id", sort=False).size().to_numpy(dtype=np.int32)
    return work[list(feats)], work["target"].to_numpy(dtype=np.int32), groups


def fit_lgbm(df_tr, df_va, feats, params=None, cats=CAT_FEATURES, early_stop=100, pos_only=True):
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
    if tuple(int(x) for x in lgb.__version__.split(".")[:2]) >= (4, 7):
        fit_kw["eval_X"] = X_va
        fit_kw["eval_y"] = y_va
    else:
        fit_kw["eval_set"] = [(X_va, y_va)]
    model.fit(X_tr, y_tr, **fit_kw)
    return model


def run_lgbm_cv(train, folds, feats, test=None, params=None, cats=CAT_FEATURES, verbose=True):
    fold_map = pd.Series(folds["fold"].to_numpy(), index=folds["search_id"])
    row_folds = train["search_id"].map(fold_map).to_numpy(dtype=np.int32)
    n_folds = int(folds["fold"].nunique())
    oof = np.full(len(train), np.nan, dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64) if test is not None else None
    fold_scores, gains = [], []

    for f in range(n_folds):
        va_mask = row_folds == f
        df_tr, df_va = train.loc[~va_mask], train.loc[va_mask]
        model = fit_lgbm(df_tr, df_va, feats, params=params, cats=cats)
        preds = model.predict(df_va[list(feats)], num_iteration=model.best_iteration_)
        oof[va_mask] = preds
        f_score = ndcg_at_10(df_va[["search_id", "item_id", "target"]].assign(score=preds))
        fold_scores.append({"fold": f, "ndcg@10": f_score, "best_iter": int(model.best_iteration_)})
        gains.append(model.booster_.feature_importance("gain"))
        if verbose:
            print(f"  Fold {f}: NDCG@10 = {f_score:.6f} (iter={model.best_iteration_})")
        if test is not None:
            test_preds += model.predict(test[list(feats)], num_iteration=model.best_iteration_) / n_folds

    eval_cols = [c for c in ("search_id", "item_id", "target", "day", "user_history_present") if c in train.columns]
    metrics = eval_ranking(train[eval_cols].assign(score=oof))
    imp = pd.DataFrame({"feature": list(feats), "mean_gain": np.mean(gains, axis=0)}).sort_values("mean_gain", ascending=False)
    return {"oof": oof, "test": test_preds, "metrics": metrics, "folds": fold_scores, "importance": imp.reset_index(drop=True)}


def validate_submission(sub, candidates):
    preds = sub.copy() if isinstance(sub, pd.DataFrame) else pd.read_csv(
        sub, dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False, float_precision="round_trip"
    )
    keys = candidates[["search_id", "item_id"]].copy() if isinstance(candidates, pd.DataFrame) else pd.read_csv(
        candidates, usecols=["search_id", "item_id"], dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False
    )
    if list(preds.columns).count("score") != 1 or set(preds.columns) != {"search_id", "item_id", "score"} or len(preds.columns) != 3:
        raise ValueError("Expected exactly 3 columns: search_id, item_id, score")
    for frame in (keys, preds):
        if frame.empty or frame[["search_id", "item_id"]].isna().any().any() or frame[["search_id", "item_id"]].eq("").any().any():
            raise ValueError("Empty or missing search_id/item_id")
        if frame.duplicated(["search_id", "item_id"]).any():
            raise ValueError("Duplicate (search_id, item_id) pairs")
    num = pd.to_numeric(preds["score"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(num).all():
        raise ValueError("Scores must be finite numbers")
    if len(preds) != len(keys):
        raise ValueError("Submission row count differs from candidates")
    merged = keys.merge(preds[["search_id", "item_id"]].assign(score=num), on=["search_id", "item_id"], how="left", sort=False, validate="one_to_one")
    if merged["score"].isna().any():
        raise ValueError("Submission keys do not match candidates")
    return merged


def save_and_pack_submission(test_keys, scores, csv_path, txt_path=None, candidates_path=None):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame(
        {"search_id": test_keys["search_id"].astype("string"), "item_id": test_keys["item_id"].astype("string"), "score": np.asarray(scores, dtype=np.float64)}
    )
    aligned = validate_submission(sub_df, test_keys)
    aligned.to_csv(csv_path, index=False)
    info = {"csv_path": str(csv_path), "n_rows": len(aligned)}
    if txt_path is not None:
        txt_path = Path(txt_path)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        if txt_path.exists():
            txt_path.unlink()
        cand = Path(candidates_path) if candidates_path is not None else (DATA_DIR / "test.csv.gz")
        proc = subprocess.run([sys.executable, str(PACK_SCRIPT), str(csv_path), "--candidates", str(cand), "--output", str(txt_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout)
        lines = txt_path.read_text(encoding="ascii").strip().splitlines()
        info.update({"txt_path": str(txt_path), "txt_bytes": txt_path.stat().st_size, "fingerprint": lines[1], "stdout": proc.stdout.strip()})
    return info
