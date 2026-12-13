import gzip
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pack_submission
from src.features import (
    add_oof_stats,
    add_tabular_slate_features,
    add_temporal_oof_stats,
    clean_text,
    fit_text_ir,
    to_translit,
    transform_text_ir,
)
from src.utils import (
    eval_ranking,
    fit_lgbm,
    make_folds,
    ndcg_at_10,
    ndcg_per_search,
    read_raw_csv,
    save_and_pack_submission,
    temporal_mask,
    validate_submission,
)


def _synth_df(n_searches=25, seed=42):
    rng = np.random.default_rng(seed)
    queries = ["брюки idol", "ps 5", "дверные карты", "солярис 1", "iphone 15"]
    titles = [
        "Idol брюки женские", "Брюки клёш Zara", "Sony playstation 5 slim", "Sony PS 4 pro",
        "Пистон дверной карты для BMW", "Дверные карты BMW E46", "Hyundai Solaris I фара",
        "Hyundai Solaris II бампер", "Чехол на iPhone 15 [скрыто]", "",
    ]
    rows = []
    for s in range(n_searches):
        q = queries[s % len(queries)] if s > 0 else ""
        for i in range(6):
            t_str = titles[(s + 1) % len(titles)] if i == 2 else titles[(s + i) % len(titles)]
            price = 0 if i == 0 else int((i + 1) * 1000)
            u_nan = np.nan if (s == 0 and i == 0) else 1.0
            lc_v, lc_h, lc_m = (10.0, 12.0, 2000.0) if i < 4 else (25.0, 42.0, 5000.0)
            tgt = 3 if (i == 1 and s % 4 == 0) else (1 if i == 3 and s % 2 == 0 else 0)
            rows.append({
                "search_id": f"s_{s:03d}", "item_id": f"it_{s:03d}_{i:02d}",
                "day": np.int32(s % 5), "pctr": np.float32([0.2, 0.2, 0.3, 0.1, 0.25, 0.15][i]),
                "price": np.int64(price), "item_age_days": np.float32(1.0 + i * 4.5),
                "category": np.int32(10 + s % 3), "location_id": np.int32(651110 + (s % 2) * 100),
                "query": q, "title": t_str, "user_known": np.float32(u_nan), "user_history_present": np.float32(u_nan),
                "user_views_7d": np.float32(np.nan if np.isnan(u_nan) else 100.0),
                "user_item_views_7d": np.float32(np.nan if np.isnan(u_nan) else (2.0 if i == 1 else 0.0)),
                "user_logcat_views_7d": np.float32(np.nan if np.isnan(u_nan) else lc_v),
                "user_item_hours_since_view": np.float32(5.0 if i == 1 else np.nan),
                "user_logcat_view_share_7d": np.float32(0.1 if i < 4 else 0.25),
                "user_logcat_hours_since_view": np.float32(lc_h),
                "user_logcat_median_view_price_7d": np.float32(lc_m),
                "price_vs_user_logcat_median_7d": np.float32(0.0 if price == 0 else np.log(price / lc_m)),
                "target": np.int32(tgt),
            })
    df = pd.DataFrame(rows)
    for c in ("search_id", "item_id", "query", "title"):
        df[c] = df[c].astype("string")
    return df


class TestMetricsAndSplits(unittest.TestCase):
    def test_ndcg_zero_search_tie_break_and_linear_gains(self):
        df = pd.DataFrame({
            "search_id": ["s0", "s0", "s1", "s1", "s1"],
            "item_id": ["i1", "i2", "item_b", "item_a", "item_c"],
            "target": [0, 0, 0, 1, 0],
            "score": [0.9, 0.1, 0.5, 0.5, 0.5],
        })
        res = eval_ranking(df)
        self.assertEqual(res["n_pos_searches"], 1)
        self.assertAlmostEqual(res["ndcg@10"], 1.0, places=12)

        # Lexicographic item_id tie-break: item_a first, item_b second, item_c third
        df_lose = df[df["search_id"] == "s1"].assign(target=[0, 0, 1])
        self.assertAlmostEqual(ndcg_at_10(df_lose), 0.5, places=12)

        # Linear 0/1/3 gain vs exponential 2^y-1
        df_lin = pd.DataFrame({
            "search_id": ["s1", "s1", "s1"], "item_id": ["a", "b", "c"],
            "target": [1, 3, 0], "score": [0.9, 0.8, 0.1],
        })
        expected = (1.0 + 3.0 / math.log2(3)) / (3.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_10(df_lin), expected, places=12)

        # Match pack_submission ordering on shuffled ties
        rng = np.random.default_rng(7)
        rand_df = pd.DataFrame({
            "search_id": np.repeat([f"s_{i:02d}" for i in range(12)], 12),
            "item_id": [f"it_{rng.integers(100, 999)}_{j:02d}" for j in range(144)],
            "target": rng.choice([0, 0, 1, 3], size=144),
            "score": rng.choice([0.1, 0.2, 0.3], size=144),
        })
        shuffled = rand_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
        self.assertAlmostEqual(ndcg_at_10(rand_df), ndcg_at_10(shuffled), places=12)
        ps = ndcg_per_search(shuffled)
        packed = shuffled.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
        for r in ps.itertuples(index=False):
            top = packed[packed["search_id"] == r.search_id].head(10)
            exp_dcg = sum(t / math.log2(k + 1) for k, t in enumerate(top["target"], 1))
            self.assertAlmostEqual(r.dcg, exp_dcg, places=12)

        with self.assertRaises(ValueError):
            ndcg_at_10(df.assign(score=[np.nan, 0.1, 0.2, 0.3, 0.4]))

    def test_folds_zero_overlap_and_temporal(self):
        df = _synth_df(n_searches=60)
        try:
            import pyarrow  # noqa: F401
            with tempfile.TemporaryDirectory() as tmp:
                fp = Path(tmp) / "folds.parquet"
                folds = make_folds(df, n_splits=5, seed=42, save_path=fp)
                self.assertTrue(fp.exists() and fp.with_suffix(".csv").exists())
        except ImportError:
            folds = make_folds(df, n_splits=5, seed=42, save_path=False)
        fmap = df["search_id"].map(pd.Series(folds["fold"].to_numpy(), index=folds["search_id"]))
        for f in range(5):
            tr_s = set(df.loc[fmap != f, "search_id"])
            va_s = set(df.loc[fmap == f, "search_id"])
            self.assertEqual(len(tr_s & va_s), 0)

        tr_m, va_m = temporal_mask(df)
        self.assertEqual(set(df.loc[tr_m, "day"].unique()), {0, 1, 2})
        self.assertEqual(set(df.loc[va_m, "day"].unique()), {4})
        self.assertFalse((df["day"] == 3).to_numpy().__and__(tr_m | va_m).any())
        self.assertEqual(len(set(df.loc[tr_m, "search_id"]) & set(df.loc[va_m, "search_id"])), 0)


class TestFeaturesAndSubmission(unittest.TestCase):
    def test_price_zero_isolation_drift_and_permutation(self):
        df = _synth_df(n_searches=12)
        df.loc[0:5, "price"] = np.int64([0, 0, 0, 0, 1000, 5000])
        feats = add_tabular_slate_features(df)
        expected_med = 0.5 * (float(np.log1p(1000)) + float(np.log1p(5000)))
        self.assertAlmostEqual(float(feats.loc[0, "search_pos_price_median"]), expected_med, places=4)
        self.assertAlmostEqual(float(feats.loc[0, "search_zero_price_frac"]), 4.0 / 6.0, places=5)
        self.assertTrue(np.isnan(feats.loc[0, "slate_pos_log1p_price_diff_median"]))

        # +96h uniform shift cancels out inside search
        df_shift = df.copy()
        df_shift["user_logcat_hours_since_view"] = df_shift["user_logcat_hours_since_view"] + np.float32(96.0)
        np.testing.assert_allclose(
            feats["logcat_hours_diff_from_min_in_search"].to_numpy(),
            add_tabular_slate_features(df_shift)["logcat_hours_diff_from_min_in_search"].to_numpy(),
            atol=1e-5, equal_nan=True,
        )

        # Permutation invariance
        feats_perm = add_tabular_slate_features(df.sample(frac=1.0, random_state=77)).reindex(df.index)
        for col in feats.columns:
            np.testing.assert_allclose(feats[col], feats_perm[col], rtol=1e-5, atol=1e-5, equal_nan=True)

    def test_oof_leak_freedom(self):
        df = _synth_df(n_searches=25)
        folds = make_folds(df, n_splits=5, seed=42, save_path=False)
        oof_a, _ = add_oof_stats(df, folds)

        f0_sids = set(folds.loc[folds["fold"] == 0, "search_id"])
        f0_mask = df["search_id"].isin(f0_sids).to_numpy()
        df_bad = df.copy()
        df_bad.loc[f0_mask, "target"] = np.int32(3)
        oof_b, _ = add_oof_stats(df_bad, folds)

        for col in oof_a.columns:
            np.testing.assert_allclose(oof_a.loc[f0_mask, col], oof_b.loc[f0_mask, col], atol=0.0, equal_nan=True)

        tr_m, va_m = temporal_mask(df)
        tr_t, va_t = add_temporal_oof_stats(df.loc[tr_m], df.loc[va_m], n_inner=3)
        self.assertEqual(len(tr_t), tr_m.sum())
        self.assertEqual(len(va_t), va_m.sum())

    def test_ir_bm25_translit_conflicts_and_traps(self):
        self.assertEqual(clean_text("Ёлка [скрыто] BMW!"), "елка bmw")
        self.assertEqual(to_translit("бмв"), to_translit("bmw"))
        self.assertEqual(to_translit("рибок"), to_translit("reebok"))

        df = pd.DataFrame({
            "search_id": ["s1"] * 4 + ["s2", "s2", "s3", "s3", "s4", "s4", "s5"],
            "item_id": [f"i{k}" for k in range(11)],
            "query": ["брюки idol"] * 4 + ["ps 5", "ps 5", "солярис 1", "солярис 1", "дверные карты", "дверные карты", ""],
            "title": [
                "Брюки женские классика", "Брюки клёш Zara", "Брюки зимние", "Idol брюки оригинал",
                "Sony Playstation 5 slim", "Sony PS 4 pro",
                "Hyundai Solaris I фара", "Hyundai Solaris II бампер",
                "Пистон дверной карты BMW", "Дверные карты BMW E46", "[скрыто]",
            ],
        })
        ir = fit_text_ir(df, word_min_df=1, char_min_df=1)
        f = transform_text_ir(ir, df)
        self.assertTrue(np.isfinite(f.to_numpy()).all())
        self.assertEqual(int(np.argmax(f.loc[0:3, "ir_slate_bm25_stem"].to_numpy())), 3)
        self.assertEqual(float(f.loc[4, "ir_num_all_matched"]), 1.0)
        self.assertEqual(float(f.loc[5, "ir_num_conflict"]), 1.0)
        self.assertEqual(float(f.loc[6, "ir_num_all_matched"]), 1.0)
        self.assertEqual(float(f.loc[7, "ir_num_conflict"]), 1.0)
        self.assertEqual(float(f.loc[8, "ir_first_title_word_in_query"]), 0.0)
        self.assertEqual(float(f.loc[8, "ir_trap_mismatch"]), 1.0)
        self.assertEqual(float(f.loc[9, "ir_trap_mismatch"]), 0.0)

        f_perm = transform_text_ir(ir, df.sample(frac=1.0, random_state=17)).reindex(df.index)
        for col in f.columns:
            np.testing.assert_allclose(f[col], f_perm[col], rtol=1e-5, atol=1e-5, equal_nan=True)

    def test_csv_edge_cases_lgbm_and_submission(self):
        csv_text = (
            "search_id,item_id,day,pctr,price,item_age_days,category,location_id,query,title,"
            "user_known,user_history_present,user_views_7d,user_item_views_7d,user_logcat_views_7d,"
            "user_item_hours_since_view,user_logcat_view_share_7d,user_logcat_hours_since_view,"
            "user_logcat_median_view_price_7d,price_vs_user_logcat_median_7d,target\n"
            "s1,i1,0,0.25,3000000000,12.5,10,651110,NA,,1,1,10,0,5,,0.5,4.0,1000,-0.2,1\n"
            "s1,i2,0,0.10,0,1.0,10,651110,,[скрыто] товар,,,,,,,,,,,0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            gz = Path(tmp) / "tiny.csv.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as fh:
                fh.write(csv_text)
            df_raw = read_raw_csv(gz, is_train=True)
            self.assertEqual(str(df_raw["price"].dtype), "int64")
            self.assertEqual(int(df_raw.loc[0, "price"]), 3_000_000_000)
            self.assertEqual(df_raw.loc[0, "query"], "NA")
            self.assertEqual(df_raw.loc[1, "query"], "")
            self.assertTrue(np.isnan(df_raw.loc[1, "user_known"]))

            cands = pd.DataFrame({"search_id": pd.Series(["s1", "s1", "s2", "s2"], dtype="string"), "item_id": pd.Series(["a", "b", "c", "d"], dtype="string")})
            bad = pd.DataFrame({"search_id": ["s1", "s1", "s2", "s2"], "item_id": ["a", "b", "c", "d"], "score": [0.1, np.nan, 0.3, 0.4]})
            with self.assertRaises(ValueError):
                validate_submission(bad, cands)
            cand_csv = Path(tmp) / "cand.csv"
            cands.to_csv(cand_csv, index=False)
            info = save_and_pack_submission(cands, np.array([0.1, 0.2, 0.9, 0.4]), Path(tmp) / "s.csv", Path(tmp) / "s.txt", cand_csv)
            self.assertTrue((Path(tmp) / "s.txt").read_text(encoding="ascii").startswith(pack_submission.HEADER + "\n"))
            self.assertGreater(info["txt_bytes"], 0)

        # Quick LightGBM fit check on shuffled rows (run in Python 3.14; conda base avoids dual lightgbm+torch libomp)
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            df = _synth_df(n_searches=30).sample(frac=1.0, random_state=5).reset_index(drop=True)
            m = fit_lgbm(df.iloc[:120], df.iloc[120:], ["pctr", "price", "category"], params={"n_estimators": 15, "num_leaves": 7, "min_child_samples": 5, "n_jobs": 1}, early_stop=5)
            self.assertEqual(len(m.predict(df.iloc[120:][["pctr", "price", "category"]])), len(df) - 120)


class TestNeuralModels(unittest.TestCase):
    def test_lsa_features_finite_and_permutation_invariant(self):
        from src.neural import compute_lsa_features
        df = _synth_df(n_searches=12)
        lsa_a, _ = compute_lsa_features(df, df.iloc[:18].copy(), n_comp=8, max_fit_titles=50)
        for k, v in lsa_a.items():
            self.assertEqual(len(v), len(df))
            self.assertTrue(np.isfinite(v).all(), f"Non-finite in {k}")

        perm_df = df.sample(frac=1.0, random_state=55)
        lsa_b, _ = compute_lsa_features(perm_df, df.iloc[:18].copy(), n_comp=8, max_fit_titles=50)
        inv_pos = pd.Series(np.arange(len(perm_df)), index=perm_df.index).reindex(df.index).to_numpy()
        for k in lsa_a:
            np.testing.assert_allclose(lsa_a[k], lsa_b[k][inv_pos], rtol=1e-4, atol=1e-4)

    def test_setrank_permutation_invariance_and_neural_forward(self):
        try:
            import torch
            from src.neural import ContrastiveBiEncoder, CrossInteractionRanker, SetRankTransformer, _pack_bag_batch
        except ImportError:
            self.skipTest("PyTorch not installed in this Python interpreter")

        torch.manual_seed(42)
        model = SetRankTransformer(in_dim=16, d_model=32, nhead=4, n_layers=2, dropout=0.0).eval()
        x = torch.randn(2, 6, 16)
        pad = torch.tensor([[False, False, False, False, True, True], [False, False, False, True, True, True]])
        perm = torch.tensor([2, 0, 3, 1, 4, 5])
        with torch.no_grad():
            y1 = model(x, pad)
            y2 = model(x[:, perm, :], pad[:, perm])
        torch.testing.assert_close(y1[:, perm][:, :4], y2[:, :4], atol=1e-5, rtol=1e-5)

        bi = ContrastiveBiEncoder(n_buckets=128, emb_dim=16).eval()
        qi, qo = _pack_bag_batch([[1, 2, 3], [4, 5]], torch.device("cpu"))
        with torch.no_grad():
            qe = bi.encode_q(qi, qo)
        self.assertEqual(tuple(qe.shape), (2, 16))
        self.assertTrue(torch.isfinite(qe).all())

        cr = CrossInteractionRanker(n_buckets=128, emb_dim=16, n_cats=32).eval()
        with torch.no_grad():
            cs = cr(torch.tensor([[1, 2, 0], [3, 0, 0]]), torch.tensor([[1, 3, 4], [2, 0, 0]]), torch.tensor([5, 10]))
        self.assertEqual(tuple(cs.shape), (2,))
        self.assertTrue(torch.isfinite(cs).all())


if __name__ == "__main__":
    unittest.main()
