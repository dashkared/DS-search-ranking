"""Фичи для ранжирования: статистики внутри выдачи, OOF-кодирование категорий и текстовый IR."""

from collections import Counter
import math
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import HIDDEN_MARKER, make_folds

_TOK_RE = re.compile(r"[a-zа-я0-9]+")
_ALNUM_SPLIT_RE = re.compile(r"[a-z]+|\d+")
_NUM_RE = re.compile(r"^\d+$")
_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6"}
_CYR_TRANS = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
})
# окончания от длинных к коротким: иначе "ями" отрежется как "и"
_RU_SUF = (
    "иями", "ями", "ами", "иям", "иях", "ого", "его", "ому", "ему", "ыми", "ими",
    "ая", "яя", "ое", "ее", "ые", "ие", "ый", "ий", "ой", "ей", "ом", "ем",
    "ам", "ям", "ах", "ях", "ов", "ев", "ию", "ью", "ия", "ья", "ии",
    "ы", "и", "а", "я", "о", "е", "у", "ю",
)
# аксессуары и услуги: ищут телефон, а в выдаче чехол или аренда
_TRAP_RE = re.compile(
    r"^(?:чехол|чехл|коробк|пуст|аренд|прокат|ремонт|услуг|пистон|клипс|накладк|"
    r"стекл|пленк|муляж|макет|запчаст|разбор|документ|инструкц|кабел|зарядк|"
    r"ремешок|ремешк|бампер|держател|кронштейн|брелок|наклейк)"
)


def _top2_gap(vals, grp_codes, n_groups):
    """разница значения со вторым лучшим в группе; если лучших несколько, второй это они же"""
    v = np.asarray(vals, dtype=np.float64)
    fin = np.isfinite(v)
    safe = np.where(fin, v, -np.inf)

    best = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(best, grp_codes, safe)
    is_best = fin & (safe == best[grp_codes])
    n_best = np.bincount(grp_codes, weights=is_best.astype(np.int32), minlength=n_groups)

    second = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(second, grp_codes, np.where(fin & ~is_best, safe, -np.inf))
    # если максимум повторился, то «второй» это он же
    second = np.where((n_best > 1) | ~np.isfinite(second), best, second)

    gap = np.where(fin & np.isfinite(second[grp_codes]), v - second[grp_codes], np.nan)
    return gap.astype(np.float32)


def _add_slate_stats(out, s, prefix, grp_codes, n_groups, asc=False, add_top2=False, add_share=False):
    """место признака внутри выдачи: ранг, z-score, разницы от среднего и медианы"""
    g = s.groupby(grp_codes, sort=False)
    mean = g.transform("mean").to_numpy(dtype=np.float64)
    med = g.transform("median").to_numpy(dtype=np.float64)
    std = g.transform("std").fillna(0.0).to_numpy(dtype=np.float64)
    vals = s.to_numpy(dtype=np.float64)
    valid = np.isfinite(vals)

    ranks = g.rank(method="average", ascending=asc, na_option="keep").to_numpy(dtype=np.float64)
    cnt = g.transform("count").to_numpy(dtype=np.float64)
    # в выдаче из одного объявления ранга нет, ставим середину
    pct_rank = np.where(valid & (cnt > 1), (ranks - 1.0) / np.maximum(cnt - 1.0, 1.0), np.nan)
    pct_rank = np.where(valid & (cnt <= 1), 0.5, pct_rank)
    z_raw = np.zeros_like(vals, dtype=np.float64)
    np.divide(vals - mean, std, out=z_raw, where=valid & (std > 1e-6))

    out[f"{prefix}_rank"] = ranks.astype(np.float32)
    out[f"{prefix}_pct_rank"] = pct_rank.astype(np.float32)
    out[f"{prefix}_diff_mean"] = np.where(valid, vals - mean, np.nan).astype(np.float32)
    out[f"{prefix}_diff_median"] = np.where(valid, vals - med, np.nan).astype(np.float32)
    out[f"{prefix}_zscore"] = np.where(valid, z_raw, np.nan).astype(np.float32)

    if not asc:
        mx = g.transform("max").to_numpy(dtype=np.float64)
        out[f"{prefix}_diff_max"] = np.where(valid, vals - mx, np.nan).astype(np.float32)
    else:
        mn = g.transform("min").to_numpy(dtype=np.float64)
        out[f"{prefix}_diff_min"] = np.where(valid, vals - mn, np.nan).astype(np.float32)

    if add_top2:
        out[f"{prefix}_gap_top2"] = _top2_gap(vals, grp_codes, n_groups)
    if add_share:
        pos = np.where(valid & (vals > 0), vals, 0.0)
        denom = np.bincount(grp_codes, weights=pos, minlength=n_groups)[grp_codes]
        share = np.zeros_like(pos, dtype=np.float64)
        np.divide(pos, denom, out=share, where=denom > 1e-12)
        out[f"{prefix}_share_of_sum"] = share.astype(np.float32)


def add_tabular_slate_features(df):
    """табличные фичи: сам признак, его место в выдаче и производные от истории пользователя"""
    grp_codes, _ = pd.factorize(df["search_id"], sort=False)
    grp_codes = grp_codes.astype(np.int64)
    n_groups = int(grp_codes.max()) + 1 if len(grp_codes) else 0
    slate_size = np.bincount(grp_codes, minlength=n_groups).astype(np.float64)[grp_codes] if n_groups else np.empty(0)
    out = {}

    pctr = df["pctr"].to_numpy(dtype=np.float64)
    p_clip = np.clip(pctr, 1e-6, 1.0 - 1e-6)
    logit_pctr = np.log(p_clip / (1.0 - p_clip))
    out["logit_pctr"] = logit_pctr.astype(np.float32)
    out["pctr_sq"] = (pctr * pctr).astype(np.float32)
    out["pctr_sqrt"] = np.sqrt(np.clip(pctr, 0.0, None)).astype(np.float32)

    price = df["price"].to_numpy(dtype=np.int64)
    has_price = price > 0
    log1p_p = np.log1p(np.clip(price, 0, None).astype(np.float64))
    log1p_p_pos = np.where(has_price, log1p_p, np.nan)  # нулевая цена в статистику цен не идёт
    out["price_is_zero"] = (price == 0).astype(np.float32)
    out["log1p_price"] = log1p_p.astype(np.float32)
    out["price_mod_100"] = (has_price & (price % 100 == 0)).astype(np.float32)
    out["price_mod_500"] = (has_price & (price % 500 == 0)).astype(np.float32)
    out["price_mod_1000"] = (has_price & (price % 1000 == 0)).astype(np.float32)

    age = np.clip(df["item_age_days"].to_numpy(dtype=np.float64), 0.0, None)
    log1p_age = np.log1p(age)
    out["log1p_item_age_days"] = log1p_age.astype(np.float32)
    for lim in (1.0, 3.0, 7.0, 30.0):
        out[f"age_lt_{int(lim)}d"] = (age < lim).astype(np.float32)
    out["pctr_x_log1p_age"] = (pctr * log1p_age).astype(np.float32)

    user_known = df["user_known"].to_numpy(dtype=np.float64)
    user_views = np.nan_to_num(df["user_views_7d"].to_numpy(dtype=np.float64), nan=0.0)
    item_views = np.nan_to_num(df["user_item_views_7d"].to_numpy(dtype=np.float64), nan=0.0)
    logcat_views_raw = df["user_logcat_views_7d"].to_numpy(dtype=np.float64)
    logcat_views = np.nan_to_num(logcat_views_raw, nan=0.0)
    item_hours = df["user_item_hours_since_view"].to_numpy(dtype=np.float64)
    logcat_hours = df["user_logcat_hours_since_view"].to_numpy(dtype=np.float64)
    logcat_share = df["user_logcat_view_share_7d"].to_numpy(dtype=np.float64)
    logcat_med_price = df["user_logcat_median_view_price_7d"].to_numpy(dtype=np.float64)
    price_vs_med = df["price_vs_user_logcat_median_7d"].to_numpy(dtype=np.float64)

    out["is_user_missing"] = np.isnan(user_known).astype(np.float32)
    out["is_missing_query"] = (df["query"] == "").to_numpy(dtype=np.float32)
    out["is_missing_title"] = (df["title"] == "").to_numpy(dtype=np.float32)
    out["has_hidden_query"] = df["query"].str.contains(HIDDEN_MARKER, regex=False).to_numpy(dtype=np.float32)
    out["has_hidden_title"] = df["title"].str.contains(HIDDEN_MARKER, regex=False).to_numpy(dtype=np.float32)
    out["has_item_view"] = (item_views > 0).astype(np.float32)
    out["has_logcat_view"] = np.isfinite(logcat_hours).astype(np.float32)
    out["log1p_user_views_7d"] = np.log1p(np.clip(user_views, 0.0, None)).astype(np.float32)
    out["log1p_user_item_views_7d"] = np.log1p(np.clip(item_views, 0.0, None)).astype(np.float32)
    out["log1p_user_logcat_views_7d"] = np.log1p(np.clip(logcat_views, 0.0, None)).astype(np.float32)
    out["user_item_view_share"] = (item_views / (user_views + 1.0)).astype(np.float32)
    out["user_item_logcat_view_ratio"] = (item_views / (logcat_views + 1.0)).astype(np.float32)
    item_hours_clipped = np.clip(item_hours, 0.0, None)
    for tau in (6, 24, 72):
        out[f"item_recency_exp_tau{tau}"] = np.where(
            np.isfinite(item_hours), np.exp(-item_hours_clipped / tau), 0.0
        ).astype(np.float32)
    out["abs_price_vs_logcat_median"] = np.abs(price_vs_med).astype(np.float32)
    logcat_price_ok = np.isfinite(logcat_med_price) & (logcat_med_price >= 0)
    out["log1p_user_logcat_median_price"] = np.where(
        logcat_price_ok, np.log1p(np.clip(logcat_med_price, 0.0, None)), np.nan
    ).astype(np.float32)

    out["slate_size"] = slate_size.astype(np.float32)
    pctr_s = pd.Series(pctr, index=df.index)
    price_pos_s = pd.Series(log1p_p_pos, index=df.index)
    _add_slate_stats(out, pctr_s, "slate_pctr", grp_codes, n_groups, asc=False, add_top2=True, add_share=True)
    _add_slate_stats(out, pd.Series(logit_pctr, index=df.index), "slate_logit_pctr", grp_codes, n_groups, asc=False, add_top2=True)
    _add_slate_stats(out, price_pos_s, "slate_pos_log1p_price", grp_codes, n_groups, asc=True)
    _add_slate_stats(out, pd.Series(log1p_age, index=df.index), "slate_log1p_age", grp_codes, n_groups, asc=True)
    _add_slate_stats(out, pd.Series(item_views, index=df.index), "slate_item_views", grp_codes, n_groups, asc=False, add_share=True)
    _add_slate_stats(out, pd.Series(price_vs_med, index=df.index), "slate_price_vs_logcat_med", grp_codes, n_groups, asc=True)

    pctr_g = pctr_s.groupby(grp_codes, sort=False)
    out["search_mean_pctr"] = pctr_g.transform("mean").to_numpy(dtype=np.float32)
    out["search_std_pctr"] = pctr_g.transform("std").fillna(0.0).to_numpy(dtype=np.float32)
    out["search_max_pctr"] = pctr_g.transform("max").to_numpy(dtype=np.float32)
    out["search_iqr_pctr"] = (pctr_g.transform("quantile", 0.75) - pctr_g.transform("quantile", 0.25)).to_numpy(dtype=np.float32)

    price_pos_g = price_pos_s.groupby(grp_codes, sort=False)
    out["search_pos_price_median"] = price_pos_g.transform("median").to_numpy(dtype=np.float32)
    out["search_pos_price_std"] = price_pos_g.transform("std").fillna(0.0).to_numpy(dtype=np.float32)
    zero_price_frac = np.bincount(grp_codes, weights=(price == 0), minlength=n_groups)[grp_codes] / np.maximum(slate_size, 1.0)
    out["search_zero_price_frac"] = zero_price_frac.astype(np.float32)
    any_item_view = np.bincount(grp_codes, weights=(item_views > 0), minlength=n_groups)[grp_codes] > 0
    out["search_has_any_item_view"] = any_item_view.astype(np.float32)

    # подкатегория внутри выдачи: одинаковые просмотры логката и медианная цена
    logcat_mi = pd.MultiIndex.from_arrays([
        grp_codes, np.nan_to_num(logcat_views_raw, nan=-1.0), np.nan_to_num(logcat_med_price, nan=-1.0),
    ])
    logcat_codes, _ = pd.factorize(logcat_mi, sort=False)
    n_logcats = int(logcat_codes.max()) + 1 if len(logcat_codes) else 0
    logcat_cnt = np.bincount(logcat_codes, minlength=n_logcats)[logcat_codes].astype(np.float64)
    out["logcat_count_in_search"] = logcat_cnt.astype(np.float32)
    out["logcat_share_in_search"] = (logcat_cnt / np.maximum(slate_size, 1.0)).astype(np.float32)
    logcat_cnt_max = pd.Series(logcat_cnt).groupby(grp_codes, sort=False).transform("max").to_numpy()
    out["is_dominant_logcat_in_search"] = (logcat_cnt == logcat_cnt_max).astype(np.float32)
    logcat_price_med = price_pos_s.groupby(logcat_codes, sort=False).transform("median").to_numpy(dtype=np.float64)
    out["price_diff_from_logcat_in_search"] = np.where(
        np.isfinite(log1p_p_pos) & np.isfinite(logcat_price_med), log1p_p_pos - logcat_price_med, np.nan
    ).astype(np.float32)
    out["pctr_diff_from_logcat_in_search"] = (
        pctr - pctr_s.groupby(logcat_codes, sort=False).transform("mean").to_numpy()
    ).astype(np.float32)

    logcat_hours_s = pd.Series(logcat_hours, index=df.index)
    logcat_hours_min = logcat_hours_s.groupby(grp_codes, sort=False).transform("min").to_numpy(dtype=np.float64)
    hours_ok = np.isfinite(logcat_hours) & np.isfinite(logcat_hours_min)
    # разница с минимумом в выдаче не меняется, если всем прибавить одно и то же время
    out["logcat_hours_diff_from_min_in_search"] = np.where(
        hours_ok, logcat_hours - logcat_hours_min, np.nan
    ).astype(np.float32)
    out["logcat_hours_ratio_to_min_in_search"] = np.where(
        hours_ok, logcat_hours / (logcat_hours_min + 1.0), np.nan
    ).astype(np.float32)
    logcat_views_max = pd.Series(logcat_views_raw, index=df.index).groupby(grp_codes, sort=False).transform("max").to_numpy(dtype=np.float64)
    out["logcat_views_diff_from_max_in_search"] = np.where(
        np.isfinite(logcat_views_raw) & np.isfinite(logcat_views_max), logcat_views_raw - logcat_views_max, np.nan
    ).astype(np.float32)
    logcat_share_max = pd.Series(logcat_share, index=df.index).groupby(grp_codes, sort=False).transform("max").to_numpy(dtype=np.float64)
    out["logcat_share_diff_from_max_in_search"] = np.where(
        np.isfinite(logcat_share) & np.isfinite(logcat_share_max), logcat_share - logcat_share_max, np.nan
    ).astype(np.float32)

    # дубли заголовков в выдаче, пустые заголовки не считаем
    t_norm = df["title"].astype(str).str.strip().str.lower()
    dup_codes, _ = pd.factorize(pd.MultiIndex.from_arrays([grp_codes, t_norm]), sort=False)
    t_freq = np.where(t_norm != "", np.bincount(dup_codes)[dup_codes].astype(np.float64), 1.0)
    out["title_freq_in_search"] = t_freq.astype(np.float32)
    out["is_dup_title_in_search"] = (t_freq > 1).astype(np.float32)
    dup_pctr_g = pctr_s.groupby(dup_codes, sort=False)
    out["dup_title_pctr_rank"] = dup_pctr_g.rank(method="average", ascending=False).to_numpy(dtype=np.float32)
    out["dup_title_pctr_diff_max"] = (pctr - dup_pctr_g.transform("max").to_numpy()).astype(np.float32)
    dup_price_g = price_pos_s.groupby(dup_codes, sort=False)
    out["dup_title_price_rank"] = dup_price_g.rank(method="average", ascending=True, na_option="keep").to_numpy(dtype=np.float32)
    out["dup_title_price_diff_min"] = np.where(
        np.isfinite(log1p_p_pos), log1p_p_pos - dup_price_g.transform("min").to_numpy(), np.nan
    ).astype(np.float32)

    return pd.DataFrame(out, index=df.index)


def _norm_query(s):
    """приводим запрос к одному виду: нижний регистр, ё как е"""
    return s.astype(str).str.lower().str.replace("ё", "е", regex=False).str.strip()


def fit_oof_encoder(df_tr):
    """сглаженные статистики по категории, городу, паре категория+город, запросу и товару"""
    n_rows = float(len(df_tr))
    y_click = (df_tr["target"] > 0).to_numpy(dtype=np.float64)
    y_cont = (df_tr["target"] == 3).to_numpy(dtype=np.float64)
    pctr = df_tr["pctr"].to_numpy(dtype=np.float64)
    price = df_tr["price"].to_numpy(dtype=np.int64)
    log1p_p = np.where(price > 0, np.log1p(np.clip(price, 0, None).astype(np.float64)), np.nan)

    p_click, p_cont, p_pctr = float(y_click.mean()), float(y_cont.mean()), float(pctr.mean())
    valid_p = pd.Series(log1p_p).dropna()
    g_med = float(valid_p.median()) if not valid_p.empty else 0.0
    g_iqr = max(float(valid_p.quantile(0.75) - valid_p.quantile(0.25)), 0.25) if not valid_p.empty else 0.25

    w = pd.DataFrame({
        "cat": df_tr["category"].to_numpy(dtype=np.int32),
        "loc": df_tr["location_id"].to_numpy(dtype=np.int32),
        "q": _norm_query(df_tr["query"]),
        "item": df_tr["item_id"].astype(str),
        "click": y_click,
        "cont": y_cont,
        "pctr": pctr,
        "lp": log1p_p,
    })

    cg = w.groupby("cat", sort=False)
    cat_df = cg.agg(n=("click", "size"), sc=("click", "sum"), sk=("cont", "sum"), sp=("pctr", "sum"), pn=("lp", "count"), pm=("lp", "median"))
    cat_iqr_raw = (cg["lp"].quantile(0.75) - cg["lp"].quantile(0.25)).fillna(g_iqr)
    cat_df["oof_cat_click_rate"] = (cat_df["sc"] + 20.0 * p_click) / (cat_df["n"] + 20.0)
    cat_df["oof_cat_contact_rate"] = (cat_df["sk"] + 20.0 * p_cont) / (cat_df["n"] + 20.0)
    cat_df["oof_cat_pctr_calib"] = cat_df["oof_cat_click_rate"] - (cat_df["sp"] + 20.0 * p_pctr) / (cat_df["n"] + 20.0)
    # медиану и разброс цены тянем к общим: у редких категорий своих данных почти нет
    n_prices = cat_df["pn"]
    cat_df["oof_cat_price_med"] = np.where(
        n_prices > 0, (cat_df["pm"].fillna(g_med) * n_prices + 5.0 * g_med) / (n_prices + 5.0), g_med
    )
    cat_df["oof_cat_price_iqr"] = np.maximum((cat_iqr_raw * n_prices + 5.0 * g_iqr) / (n_prices + 5.0), 0.25)

    loc_df = w.groupby("loc", sort=False).agg(n=("click", "size"), sc=("click", "sum"), sk=("cont", "sum"))
    loc_df["oof_loc_click_rate"] = (loc_df["sc"] + 20.0 * p_click) / (loc_df["n"] + 20.0)
    loc_df["oof_loc_contact_rate"] = (loc_df["sk"] + 20.0 * p_cont) / (loc_df["n"] + 20.0)

    cl_df = w.groupby(["cat", "loc"], sort=False).agg(n=("click", "size"), sc=("click", "sum"), sk=("cont", "sum"), pn=("lp", "count"), pm=("lp", "median"))
    cat_of_cl = cl_df.index.get_level_values(0)
    cl_c_click = cat_of_cl.map(cat_df["oof_cat_click_rate"]).to_numpy()
    cl_c_cont = cat_of_cl.map(cat_df["oof_cat_contact_rate"]).to_numpy()
    cl_c_pmed = cat_of_cl.map(cat_df["oof_cat_price_med"]).to_numpy()
    cl_df["oof_cat_loc_click_rate"] = (cl_df["sc"] + 25.0 * cl_c_click) / (cl_df["n"] + 25.0)
    cl_df["oof_cat_loc_contact_rate"] = (cl_df["sk"] + 25.0 * cl_c_cont) / (cl_df["n"] + 25.0)
    n_prices = cl_df["pn"]
    cl_df["oof_cat_loc_price_med"] = np.where(
        n_prices > 0, (cl_df["pm"].fillna(0.0) * n_prices + 15.0 * cl_c_pmed) / (n_prices + 15.0), cl_c_pmed
    )

    qg = w.groupby("q", sort=False)
    q_df = qg.agg(n=("click", "size"), sc=("click", "sum"), sk=("cont", "sum"), sp=("pctr", "sum"), pn=("lp", "count"), pm=("lp", "median"), dc=("cat", "first"))
    q_c_pmed = q_df["dc"].map(cat_df["oof_cat_price_med"]).fillna(g_med).to_numpy()
    q_c_iqr = q_df["dc"].map(cat_df["oof_cat_price_iqr"]).fillna(g_iqr).to_numpy()
    q_iqr_raw = (qg["lp"].quantile(0.75) - qg["lp"].quantile(0.25)).fillna(0.0)
    q_df["oof_query_click_rate"] = (q_df["sc"] + 50.0 * p_click) / (q_df["n"] + 50.0)
    q_df["oof_query_contact_rate"] = (q_df["sk"] + 100.0 * p_cont) / (q_df["n"] + 100.0)
    q_df["oof_query_pctr_calib"] = q_df["oof_query_click_rate"] - (q_df["sp"] + 50.0 * p_pctr) / (q_df["n"] + 50.0)
    q_df["oof_query_rel_freq"] = np.log1p(q_df["n"] / n_rows * 10000.0)
    n_prices = q_df["pn"]
    q_df["oof_query_price_med"] = np.where(
        n_prices > 0, (q_df["pm"].fillna(0.0) * n_prices + 10.0 * q_c_pmed) / (n_prices + 10.0), q_c_pmed
    )
    q_price_iqr = np.where(n_prices > 0, (q_iqr_raw * n_prices + 10.0 * q_c_iqr) / (n_prices + 10.0), q_c_iqr)
    q_df["oof_query_price_iqr"] = np.maximum(q_price_iqr, 0.25)

    it_df = w.groupby("item", sort=False).agg(n=("click", "size"), sc=("click", "sum"), sk=("cont", "sum"), dc=("cat", "first"))
    it_c_click = it_df["dc"].map(cat_df["oof_cat_click_rate"]).fillna(p_click).to_numpy()
    it_c_cont = it_df["dc"].map(cat_df["oof_cat_contact_rate"]).fillna(p_cont).to_numpy()
    it_df["oof_item_click_rate"] = (it_df["sc"] + 30.0 * it_c_click) / (it_df["n"] + 30.0)
    it_df["oof_item_contact_rate"] = (it_df["sk"] + 60.0 * it_c_cont) / (it_df["n"] + 60.0)
    it_df["oof_item_rel_freq"] = np.log1p(it_df["n"] / n_rows * 100000.0)

    return {
        "priors": {"click": p_click, "cont": p_cont, "pctr": p_pctr, "pmed": g_med, "piqr": g_iqr},
        "cat": cat_df[["oof_cat_click_rate", "oof_cat_contact_rate", "oof_cat_pctr_calib", "oof_cat_price_med", "oof_cat_price_iqr"]],
        "loc": loc_df[["oof_loc_click_rate", "oof_loc_contact_rate"]],
        "cl": cl_df[["oof_cat_loc_click_rate", "oof_cat_loc_contact_rate", "oof_cat_loc_price_med"]],
        "q": q_df[["oof_query_click_rate", "oof_query_contact_rate", "oof_query_pctr_calib", "oof_query_rel_freq", "oof_query_price_med", "oof_query_price_iqr"]],
        "it": it_df[["oof_item_click_rate", "oof_item_contact_rate", "oof_item_rel_freq"]],
    }


def transform_oof_encoder(enc, df):
    pr = enc["priors"]
    cats, locs, q_norm, items = df["category"], df["location_id"], _norm_query(df["query"]), df["item_id"].astype(str)
    out = {}
    for col, dflt in (
        ("oof_cat_click_rate", pr["click"]), ("oof_cat_contact_rate", pr["cont"]),
        ("oof_cat_pctr_calib", pr["click"] - pr["pctr"]), ("oof_cat_price_med", pr["pmed"]), ("oof_cat_price_iqr", pr["piqr"]),
    ):
        out[col] = cats.map(enc["cat"][col]).fillna(dflt).to_numpy(dtype=np.float32)

    out["oof_loc_click_rate"] = locs.map(enc["loc"]["oof_loc_click_rate"]).fillna(pr["click"]).to_numpy(dtype=np.float32)
    out["oof_loc_contact_rate"] = locs.map(enc["loc"]["oof_loc_contact_rate"]).fillna(pr["cont"]).to_numpy(dtype=np.float32)

    # если для пары категория+город данных мало, остаётся значение категории
    cl_keys = pd.MultiIndex.from_arrays([cats.to_numpy(dtype=np.int32), locs.to_numpy(dtype=np.int32)])
    for col, fb in (("oof_cat_loc_click_rate", "oof_cat_click_rate"), ("oof_cat_loc_contact_rate", "oof_cat_contact_rate"), ("oof_cat_loc_price_med", "oof_cat_price_med")):
        m = cl_keys.map(enc["cl"][col]).to_numpy(dtype=np.float64)
        out[col] = np.where(np.isfinite(m), m, out[fb]).astype(np.float32)

    for col, dflt in (("oof_query_click_rate", pr["click"]), ("oof_query_contact_rate", pr["cont"]), ("oof_query_pctr_calib", pr["click"] - pr["pctr"]), ("oof_query_rel_freq", 0.0)):
        out[col] = q_norm.map(enc["q"][col]).fillna(dflt).to_numpy(dtype=np.float32)
    q_med = q_norm.map(enc["q"]["oof_query_price_med"]).to_numpy(dtype=np.float64)
    q_iqr = q_norm.map(enc["q"]["oof_query_price_iqr"]).to_numpy(dtype=np.float64)
    out["oof_query_price_med"] = np.where(np.isfinite(q_med), q_med, out["oof_cat_price_med"]).astype(np.float32)
    out["oof_query_price_iqr"] = np.where(np.isfinite(q_iqr), q_iqr, out["oof_cat_price_iqr"]).astype(np.float32)

    item_click = items.map(enc["it"]["oof_item_click_rate"]).to_numpy(dtype=np.float64)
    item_cont = items.map(enc["it"]["oof_item_contact_rate"]).to_numpy(dtype=np.float64)
    out["oof_item_click_rate"] = np.where(np.isfinite(item_click), item_click, out["oof_cat_click_rate"]).astype(np.float32)
    out["oof_item_contact_rate"] = np.where(np.isfinite(item_cont), item_cont, out["oof_cat_contact_rate"]).astype(np.float32)
    out["oof_item_rel_freq"] = items.map(enc["it"]["oof_item_rel_freq"]).fillna(0.0).to_numpy(dtype=np.float32)

    price = df["price"].to_numpy(dtype=np.int64)
    pos = price > 0
    lp = np.where(pos, np.log1p(np.clip(price, 0, None).astype(np.float64)), np.nan)
    out["oof_cat_price_diff"] = np.where(pos, lp - out["oof_cat_price_med"], np.nan).astype(np.float32)
    out["oof_cat_price_iqr_z"] = np.where(pos, (lp - out["oof_cat_price_med"]) / np.maximum(out["oof_cat_price_iqr"], 0.25), np.nan).astype(np.float32)
    out["oof_cat_loc_price_diff"] = np.where(pos, lp - out["oof_cat_loc_price_med"], np.nan).astype(np.float32)
    out["oof_query_price_diff"] = np.where(pos, lp - out["oof_query_price_med"], np.nan).astype(np.float32)
    out["oof_query_price_iqr_z"] = np.where(pos, (lp - out["oof_query_price_med"]) / np.maximum(out["oof_query_price_iqr"], 0.25), np.nan).astype(np.float32)
    pctr = df["pctr"].to_numpy(dtype=np.float64)
    out["pctr_minus_oof_cat_click"] = (pctr - out["oof_cat_click_rate"]).astype(np.float32)
    out["pctr_minus_oof_query_click"] = (pctr - out["oof_query_click_rate"]).astype(np.float32)
    return pd.DataFrame(out, index=df.index)


def add_oof_stats(train, folds, test=None):
    """OOF-статистики: для каждого фолда энкодер учится на остальных фолдах.

    Так статистики по категории и запросу не видят ответы того же фолда,
    и модель не переобучается на них.
    """
    fold_map = pd.Series(folds["fold"].to_numpy(), index=folds["search_id"])
    row_folds = train["search_id"].map(fold_map).to_numpy(dtype=np.int32)
    n_splits = int(folds["fold"].nunique())
    oof_parts, te_acc = [], None
    for f in range(n_splits):
        va_mask = row_folds == f
        enc = fit_oof_encoder(train.loc[~va_mask])
        oof_parts.append(transform_oof_encoder(enc, train.loc[va_mask]))
        if test is not None:
            # для теста усредняем кодировщики всех фолдов
            te_f = transform_oof_encoder(enc, test).astype(np.float64)
            te_acc = te_f / n_splits if te_acc is None else te_acc + te_f / n_splits
    oof_df = pd.concat(oof_parts, axis=0).reindex(train.index).astype(np.float32)
    return oof_df, (te_acc.astype(np.float32) if te_acc is not None else None)


def add_temporal_oof_stats(df_tr, df_va, n_inner=4, seed=42):
    """OOF для train по внутренним фолдам, для val кодировщик на всём train"""
    inner_folds = make_folds(df_tr, n_splits=n_inner, seed=seed, save_path=False)
    tr_oof, _ = add_oof_stats(df_tr, inner_folds, test=None)
    return tr_oof, transform_oof_encoder(fit_oof_encoder(df_tr), df_va)


def clean_text(text):
    """убираем [скрыто], нижний регистр и только буквы с цифрами"""
    if not text:
        return ""
    return " ".join(_TOK_RE.findall(str(text).replace(HIDDEN_MARKER, " ").lower().replace("ё", "е")))


def ru_stem(tok):
    if len(tok) < 4 or not ("а" <= tok[0] <= "я"):
        return tok
    for suf in _RU_SUF:
        if tok.endswith(suf) and (len(tok) - len(suf)) >= 3:
            return tok[:-len(suf)]
    return tok


def to_translit(text):
    """кириллица в латиницу: так 'бмв' и 'bmw' становятся одним токеном"""
    s = text.lower().replace("ё", "е").translate(_CYR_TRANS)
    return (s.replace("ph", "f").replace("ee", "i").replace("oo", "u").replace("qu", "kv")
            .replace("w", "v").replace("y", "i").replace("q", "k").replace("x", "ks"))


def _parse_text(cleaned):
    """разбор токенов: (сырые, стемы, множества тех и тех, числа, артикулы, число ловушек)"""
    raw = tuple(cleaned.split())
    stems, nums, alnums, traps = [], set(), set(), 0
    for tok in raw:
        st = ru_stem(tok)
        stems.append(to_translit(st))
        if _TRAP_RE.match(tok) or _TRAP_RE.match(st):
            traps += 1
        if _NUM_RE.match(tok):
            nums.add(tok)
        elif tok in _ROMAN:
            nums.add(_ROMAN[tok])
        elif any(c.isdigit() for c in tok):
            alnums.add(to_translit(tok))
            for p in _ALNUM_SPLIT_RE.findall(tok):
                if _NUM_RE.match(p):
                    nums.add(p)
                else:
                    stems.append(to_translit(p))
    stems = tuple(stems)
    return raw, stems, frozenset(raw), frozenset(stems), frozenset(nums), frozenset(alnums), traps


def _bm25_in_slate(q_toks, docs, k1=1.2, b=0.75):
    """BM25 по заголовкам одной выдачи.

    Считаем внутри выдачи, а не по всему корпусу: так редкий бренд из запроса
    весит больше, чем общие слова вроде «купить». docs — пары (счётчики токенов, длина).
    """
    n_docs = len(docs)
    if n_docs == 0 or not q_toks:
        return np.zeros(n_docs, dtype=np.float32)
    q_u = set(q_toks)
    df = {tok: 0 for tok in q_u}
    tot_len = 0
    for tf_c, dl in docs:
        tot_len += dl
        if dl:
            for tok in q_u:
                if tok in tf_c:
                    df[tok] += 1
    avgdl = tot_len / float(n_docs)
    if avgdl <= 0.0:
        return np.zeros(n_docs, dtype=np.float32)
    idf = {tok: math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5)) for tok in q_u}
    scores = np.zeros(n_docs, dtype=np.float32)
    for i, (tf_c, dl) in enumerate(docs):
        if dl == 0:
            continue
        norm = k1 * (1.0 - b + b * dl / avgdl)
        scores[i] = sum(idf[tok] * (tf * (k1 + 1.0)) / (tf + norm) for tok in q_u if (tf := tf_c.get(tok, 0)) > 0)
    return scores


def fit_text_ir(df_tr, word_min_df=3, char_min_df=5, max_char_feat=120_000, max_fit_titles=350_000):
    """TF-IDF (слова 1-2 и char 3-5) и IDF для BM25, всё по обучающей части"""
    u_titles = [clean_text(t) for t in pd.unique(df_tr["title"].astype(str))]
    u_queries = [clean_text(q) for q in pd.unique(df_tr["query"].astype(str))]
    ne_titles = [t for t in u_titles if t]
    n_docs = max(len(ne_titles), 1)

    df_cnt, tot_len = Counter(), 0
    for t in ne_titles:
        toks = [to_translit(ru_stem(w)) for w in t.split()]
        tot_len += len(toks)
        df_cnt.update(set(toks))

    # векторайзеры на всех заголовках не обучить, берём каждый step-й
    if len(ne_titles) > max_fit_titles:
        step = max(1, len(ne_titles) // max_fit_titles)
        fit_titles = ne_titles[::step][:max_fit_titles]
    else:
        fit_titles = ne_titles
    corpus = fit_titles + [q for q in u_queries if q] or ["empty"]

    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min(word_min_df, len(corpus)), sublinear_tf=True, token_pattern=r"[a-zа-я0-9]+", dtype=np.float32)
    word_vec.fit(corpus)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min(char_min_df, len(corpus)), max_features=max_char_feat, sublinear_tf=True, dtype=np.float32)
    char_vec.fit([to_translit(t) for t in corpus])

    return {
        "idf": {tok: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5)) for tok, c in df_cnt.items()},
        "def_idf": math.log(1.0 + (n_docs + 0.5) / 0.5),
        "avgdl": max(tot_len / float(n_docs), 1.0),
        "word_vec": word_vec,
        "char_vec": char_vec,
    }


def _pair_cosine(vec, uq, ut, qc, tc, chunk=250_000):
    """косинус TF-IDF для пар запрос-заголовок, кусками чтобы не забить память"""
    qm, tm = vec.transform(uq), vec.transform(ut)
    out = np.zeros(len(qc), dtype=np.float32)
    for lo in range(0, len(qc), chunk):
        hi = min(lo + chunk, len(qc))
        out[lo:hi] = np.asarray(qm[qc[lo:hi]].multiply(tm[tc[lo:hi]]).sum(axis=1), dtype=np.float32).ravel()
    return out


def transform_text_ir(ir_state, df):
    n = len(df)
    q_codes, uq_raw = pd.factorize(df["query"].astype(str), sort=False)
    t_codes, ut_raw = pd.factorize(df["title"].astype(str), sort=False)
    q_codes, t_codes = q_codes.astype(np.int32), t_codes.astype(np.int32)
    uq_clean = [clean_text(s) for s in uq_raw]
    ut_clean = [clean_text(s) for s in ut_raw]
    uq_p = [_parse_text(s) for s in uq_clean]
    ut_p = [_parse_text(s) for s in ut_clean]

    word_cos = _pair_cosine(ir_state["word_vec"], uq_clean, ut_clean, q_codes, t_codes)
    char_cos = _pair_cosine(ir_state["char_vec"], [to_translit(s) for s in uq_clean], [to_translit(s) for s in ut_clean], q_codes, t_codes)

    pair_keys = (q_codes.astype(np.int64) << 32) | t_codes.astype(np.int64)
    pair_codes, uniq_pairs = pd.factorize(pair_keys, sort=False)
    n_pairs = len(uniq_pairs)

    # считаем один раз на уникальную пару запрос-заголовок, потом раскидываем по строкам
    arrays = {k: np.zeros(n_pairs, dtype=np.float32) for k in (
        "jac_r", "dice_r", "qc_r", "tc_r", "jac_s", "dice_s", "qc_s", "tc_s",
        "ft_in_q", "fq_in_t", "sub", "eq", "ord", "nm", "nr", "nall", "nconf", "alnum", "gbm25",
    )}
    arrays["fq_pos"] = np.ones(n_pairs, dtype=np.float32)

    t_raw_cnt = [(dict(Counter(p[0])), len(p[0])) for p in ut_p]
    t_stem_cnt = [(dict(Counter(p[1])), len(p[1])) for p in ut_p]
    g_idf, def_idf, g_avgdl = ir_state["idf"], ir_state["def_idf"], ir_state["avgdl"]

    for idx, packed in enumerate(uniq_pairs):
        qi, ti = int(packed >> 32), int(packed & 0xFFFFFFFF)
        q_r, q_s, qr_set, qs_set, q_num, q_al, _ = uq_p[qi]
        t_r, t_s, tr_set, ts_set, t_num, t_al, _ = ut_p[ti]
        if not q_r or not t_r:
            continue
        if uq_clean[qi] == ut_clean[ti]:
            arrays["eq"][idx] = 1.0
        if uq_clean[qi] in ut_clean[ti]:
            arrays["sub"][idx] = 1.0

        inter_raw, inter_stem = len(qr_set & tr_set), len(qs_set & ts_set)
        arrays["jac_r"][idx] = inter_raw / len(qr_set | tr_set)
        arrays["dice_r"][idx] = 2.0 * inter_raw / (len(qr_set) + len(tr_set))
        arrays["qc_r"][idx] = inter_raw / len(qr_set)
        arrays["tc_r"][idx] = inter_raw / len(tr_set)
        arrays["jac_s"][idx] = inter_stem / len(qs_set | ts_set)
        arrays["dice_s"][idx] = 2.0 * inter_stem / (len(qs_set) + len(ts_set))
        arrays["qc_s"][idx] = inter_stem / len(qs_set)
        arrays["tc_s"][idx] = inter_stem / len(ts_set)

        if t_s[0] in qs_set:
            arrays["ft_in_q"][idx] = 1.0
        if q_s[0] in ts_set:
            arrays["fq_in_t"][idx] = 1.0
            arrays["fq_pos"][idx] = t_s.index(q_s[0]) / float(len(t_s))

        # все слова запроса идут в заголовке в том же порядке
        ptr, in_order = 0, True
        for qt in q_s:
            while ptr < len(t_s) and t_s[ptr] != qt:
                ptr += 1
            if ptr == len(t_s):
                in_order = False
                break
            ptr += 1
        if in_order:
            arrays["ord"][idx] = 1.0

        if q_num:
            n_match = len(q_num & t_num)
            arrays["nm"][idx] = n_match
            arrays["nr"][idx] = n_match / len(q_num)
            if q_num <= t_num:
                arrays["nall"][idx] = 1.0
            # одна модель написана, а в заголовке другая: 5 против 4, II против I
            if t_num and (q_num - t_num) and (t_num - q_num):
                arrays["nconf"][idx] = 1.0
        if q_al and t_al:
            arrays["alnum"][idx] = len(q_al & t_al)

        tf_c, dl = t_stem_cnt[ti]
        norm = 1.2 * (0.25 + 0.75 * dl / g_avgdl)
        arrays["gbm25"][idx] = sum(g_idf.get(tok, def_idf) * (tf * 2.2) / (tf + norm) for tok in qs_set if (tf := tf_c.get(tok, 0)) > 0)

    # BM25 внутри выдачи. строки одной выдачи могут идти не подряд в df,
    # поэтому сначала сортируем индексы по search_id, mergesort сохраняет порядок внутри выдачи
    slate_bm25_raw = np.zeros(n, dtype=np.float32)
    slate_bm25_stem = np.zeros(n, dtype=np.float32)
    grp_codes, _ = pd.factorize(df["search_id"], sort=False)
    grp_codes = grp_codes.astype(np.int64)
    n_groups = int(grp_codes.max()) + 1 if n else 0
    order = np.argsort(grp_codes, kind="mergesort")
    sorted_grp = grp_codes[order]
    splits = np.flatnonzero(sorted_grp[1:] != sorted_grp[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [n]))
    for st, en in zip(starts, ends):
        rows = order[st:en]
        q_idx = int(q_codes[rows[0]])
        slate_bm25_raw[rows] = _bm25_in_slate(uq_p[q_idx][0], [t_raw_cnt[int(ti)] for ti in t_codes[rows]])
        slate_bm25_stem[rows] = _bm25_in_slate(uq_p[q_idx][1], [t_stem_cnt[int(ti)] for ti in t_codes[rows]])

    ql_w = np.array([len(p[0]) for p in uq_p], dtype=np.float32)[q_codes]
    tl_w = np.array([len(p[0]) for p in ut_p], dtype=np.float32)[t_codes]
    ql_c = np.array([len(s) for s in uq_clean], dtype=np.float32)[q_codes]
    tl_c = np.array([len(s) for s in ut_clean], dtype=np.float32)[t_codes]
    q_trap = np.array([1.0 if p[6] > 0 else 0.0 for p in uq_p], dtype=np.float32)[q_codes]
    t_trap_cnt = np.array([float(p[6]) for p in ut_p], dtype=np.float32)[t_codes]
    t_trap = (t_trap_cnt > 0).astype(np.float32)

    out = {
        "ir_query_len_chars": ql_c, "ir_title_len_chars": tl_c,
        "ir_query_len_words": ql_w, "ir_title_len_words": tl_w,
        "ir_len_ratio_words": (tl_w / np.maximum(ql_w, 1.0)).astype(np.float32),
        "ir_len_ratio_chars": (tl_c / np.maximum(ql_c, 1.0)).astype(np.float32),
        "ir_tfidf_word_cos": word_cos, "ir_tfidf_char_cos": char_cos,
        "ir_jaccard_raw": arrays["jac_r"][pair_codes], "ir_dice_raw": arrays["dice_r"][pair_codes],
        "ir_query_contain_raw": arrays["qc_r"][pair_codes], "ir_title_contain_raw": arrays["tc_r"][pair_codes],
        "ir_jaccard_stem": arrays["jac_s"][pair_codes], "ir_dice_stem": arrays["dice_s"][pair_codes],
        "ir_query_contain_stem": arrays["qc_s"][pair_codes], "ir_title_contain_stem": arrays["tc_s"][pair_codes],
        "ir_first_title_word_in_query": arrays["ft_in_q"][pair_codes],
        "ir_first_query_word_in_title": arrays["fq_in_t"][pair_codes],
        "ir_first_query_word_pos": arrays["fq_pos"][pair_codes],
        "ir_exact_substr_q_in_t": arrays["sub"][pair_codes],
        "ir_exact_title_eq_query": arrays["eq"][pair_codes],
        "ir_all_q_tokens_in_order": arrays["ord"][pair_codes],
        "ir_q_has_num": np.array([1.0 if p[4] else 0.0 for p in uq_p], dtype=np.float32)[q_codes],
        "ir_t_has_num": np.array([1.0 if p[4] else 0.0 for p in ut_p], dtype=np.float32)[t_codes],
        "ir_num_match_cnt": arrays["nm"][pair_codes], "ir_num_match_ratio": arrays["nr"][pair_codes],
        "ir_num_all_matched": arrays["nall"][pair_codes], "ir_num_conflict": arrays["nconf"][pair_codes],
        "ir_alnum_code_match": arrays["alnum"][pair_codes],
        "ir_query_has_trap": q_trap, "ir_title_has_trap": t_trap, "ir_title_trap_cnt": t_trap_cnt,
        "ir_trap_mismatch": ((t_trap > 0) & (q_trap == 0)).astype(np.float32),
        "ir_global_bm25": arrays["gbm25"][pair_codes],
        "ir_slate_bm25_raw": slate_bm25_raw,
        "ir_slate_bm25_stem": slate_bm25_stem,
    }
    # к самым полезным текстовым скорам добавляем место внутри выдачи
    for col in ("ir_slate_bm25_stem", "ir_slate_bm25_raw", "ir_global_bm25", "ir_tfidf_word_cos", "ir_tfidf_char_cos", "ir_query_contain_stem"):
        _add_slate_stats(out, pd.Series(out[col], index=df.index), f"slate_{col}", grp_codes, n_groups, asc=False)
    return pd.DataFrame(out, index=df.index)


def add_text_ir_features(df_fit, df_eval=None, **fit_kw):
    """TF-IDF и текстовый IR: обучаем на df_fit, считаем на df_fit и на df_eval, если он есть"""
    st = fit_text_ir(df_fit, **fit_kw)
    return transform_text_ir(st, df_fit), (transform_text_ir(st, df_eval) if df_eval is not None else None)
