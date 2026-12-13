import argparse
import math
import os
from pathlib import Path
import re
import zlib

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Python 3.14 env has GBDTs + pyarrow, conda base has torch MPS
    torch = None
    nn = None
    F = None

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
_TOK_RE = re.compile(r"[a-zа-я0-9]+")
_CYR_TRANS = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
})


def _clean(s):
    if not s:
        return ""
    return " ".join(_TOK_RE.findall(str(s).replace("[скрыто]", " ").lower().replace("ё", "е")))


def _translit(s):
    return s.translate(_CYR_TRANS)


def _det_hash(tok, mod):
    return (zlib.crc32(tok.encode("utf-8")) % (mod - 1)) + 1  # reserve 0 for padding


def _text_to_ids(text, n_buckets=65536, max_len=32, include_char=True):
    c = _clean(text)
    if not c:
        return [0]
    ids = []
    for w in c.split():
        ids.append(_det_hash("w:" + w, n_buckets))
        tr = _translit(w)
        if tr != w:
            ids.append(_det_hash("t:" + tr, n_buckets))
        if include_char and len(tr) >= 3:
            pad = f"<{tr}>"
            for k in range(len(pad) - 2):
                ids.append(_det_hash("c:" + pad[k : k + 3], n_buckets))
    return ids[:max_len] if ids else [0]


def _word_ids(text, n_buckets=65536, max_len=16):
    c = _clean(text)
    if not c:
        return [0]
    ids = []
    for w in c.split()[:max_len]:
        ids.append(_det_hash("w:" + w, n_buckets))
        tr = _translit(w)
        if tr != w and len(ids) < max_len:
            ids.append(_det_hash("t:" + tr, n_buckets))
    return ids[:max_len] if ids else [0]


def _slate_rel(vals, grp_codes, n_groups, prefix):
    v = np.asarray(vals, dtype=np.float64)
    s = pd.Series(v)
    g = s.groupby(grp_codes, sort=False)
    mean = g.transform("mean").to_numpy(dtype=np.float64)
    std = g.transform("std").fillna(0.0).to_numpy(dtype=np.float64)
    mx = g.transform("max").to_numpy(dtype=np.float64)
    ranks = g.rank(method="average", ascending=False).to_numpy(dtype=np.float64)
    z = np.zeros_like(v)
    np.divide(v - mean, std, out=z, where=std > 1e-6)
    return {
        prefix: v.astype(np.float32),
        f"{prefix}_rank": ranks.astype(np.float32),
        f"{prefix}_zscore": z.astype(np.float32),
        f"{prefix}_diff_max": (v - mx).astype(np.float32),
    }


def _slate_cos_and_centroid(q_emb, t_emb, q_codes, t_codes, grp_codes, n_groups):
    cos = np.sum(q_emb[q_codes] * t_emb[t_codes], axis=1).astype(np.float32)
    d = t_emb.shape[1]
    sums = np.zeros((n_groups, d), dtype=np.float64)
    t_rows = t_emb[t_codes].astype(np.float64)
    for j in range(d):
        sums[:, j] = np.bincount(grp_codes, weights=t_rows[:, j], minlength=n_groups)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    centroids = np.divide(sums, norms, out=np.zeros_like(sums), where=norms > 1e-8).astype(np.float32)
    cent_cos = np.sum(t_emb[t_codes] * centroids[grp_codes], axis=1).astype(np.float32)
    return cos, cent_cos


def get_device():
    if torch is None:
        raise RuntimeError("PyTorch is required for neural models (run via /opt/miniconda3/bin/python).")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_lsa_features(train_df, test_df, n_comp=64, max_fit_titles=300_000):
    print("Fitting 64-d LSA (TruncatedSVD) on word+char TF-IDF...")
    uq_tr = sorted({_clean(s) for s in pd.unique(train_df["query"].astype(str))} - {""})
    ut_tr = sorted({_clean(s) for s in pd.unique(train_df["title"].astype(str))} - {""})
    step = max(1, len(ut_tr) // max_fit_titles)
    fit_raw = [*ut_tr[::step][:max_fit_titles], *uq_tr] or ["empty"]
    fit_docs = [_translit(s) for s in fit_raw]
    min_df_c = 5 if len(fit_docs) >= 100 else 1
    min_df_w = 3 if len(fit_raw) >= 100 else 1
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df_c, max_features=120_000, sublinear_tf=True, dtype=np.float32)
    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df_w, max_features=80_000, sublinear_tf=True, token_pattern=r"[a-zа-я0-9]+", dtype=np.float32)
    X_char = vec.fit_transform(fit_docs)
    X_word = w_vec.fit_transform(fit_raw)

    from scipy.sparse import hstack
    X_fit = hstack([X_word, X_char])
    eff_comp = max(1, min(n_comp, X_fit.shape[0] - 1, X_fit.shape[1] - 1))
    svd = TruncatedSVD(n_components=eff_comp, random_state=42)
    svd.fit(X_fit)

    def _encode_df(df):
        qc, uq = pd.factorize(df["query"].astype(str), sort=False)
        tc, ut = pd.factorize(df["title"].astype(str), sort=False)
        uq_c = [_clean(s) for s in uq]
        ut_c = [_clean(s) for s in ut]

        def _proj(texts):
            m = hstack([w_vec.transform(texts), vec.transform([_translit(s) for s in texts])])
            emb = svd.transform(m).astype(np.float32)
            nrm = np.linalg.norm(emb, axis=1, keepdims=True)
            return np.divide(emb, nrm, out=np.zeros_like(emb), where=nrm > 1e-8)

        q_emb = _proj(uq_c)
        t_emb = _proj(ut_c)
        gc, _ = pd.factorize(df["search_id"], sort=False)
        gc = gc.astype(np.int64)
        ng = int(gc.max()) + 1 if len(gc) else 0
        cos, cent_cos = _slate_cos_and_centroid(q_emb, t_emb, qc, tc, gc, ng)
        out = {}
        out.update(_slate_rel(cos, gc, ng, "nn_lsa_cos"))
        out.update(_slate_rel(cent_cos, gc, ng, "nn_lsa_centroid_cos"))
        return out

    return _encode_df(train_df), _encode_df(test_df)


if nn is not None:
    class ContrastiveBiEncoder(nn.Module):
        def __init__(self, n_buckets=65536, emb_dim=128):
            super().__init__()
            self.emb = nn.EmbeddingBag(n_buckets, emb_dim, mode="mean", padding_idx=0)
            self.q_proj = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, 192), nn.GELU(), nn.Linear(192, emb_dim))
            self.t_proj = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, 192), nn.GELU(), nn.Linear(192, emb_dim))
            self.logit_scale = nn.Parameter(torch.tensor(math.log(15.0)))

        def encode_q(self, q_ids, q_off):
            h = self.emb(q_ids, q_off)
            return F.normalize(h + self.q_proj(h), dim=-1)

        def encode_t(self, t_ids, t_off):
            h = self.emb(t_ids, t_off)
            return F.normalize(h + self.t_proj(h), dim=-1)

    class CrossInteractionRanker(nn.Module):
        """Token-level cross-attention text ranker over (query, title, category)."""

        def __init__(self, n_buckets=65536, emb_dim=64, n_cats=128):
            super().__init__()
            self.tok_emb = nn.Embedding(n_buckets, emb_dim, padding_idx=0)
            self.cat_emb = nn.Embedding(n_cats, 16)
            self.q_norm = nn.LayerNorm(emb_dim)
            self.t_norm = nn.LayerNorm(emb_dim)
            # q_pool (64) + t_pool (64) + q_cross_t (64) + abs_diff (64) + prod (64) + sim_stats (3) + cat (16) = 339
            self.head = nn.Sequential(
                nn.Linear(emb_dim * 5 + 3 + 16, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

        def forward(self, q_ids, t_ids, cat_ids):
            qe = self.q_norm(self.tok_emb(q_ids))  # [B, Lq, D]
            te = self.t_norm(self.tok_emb(t_ids))  # [B, Lt, D]
            qm = (q_ids != 0).unsqueeze(-1)
            tm = (t_ids != 0).unsqueeze(-1)

            q_normed = F.normalize(qe, dim=-1)
            t_normed = F.normalize(te, dim=-1)
            sim = torch.bmm(q_normed, t_normed.transpose(1, 2))  # [B, Lq, Lt]
            sim_masked = sim.masked_fill(~tm.transpose(1, 2), -1e4)
            attn = F.softmax(sim_masked * 8.0, dim=-1)
            q_ctx = torch.bmm(attn, te)

            q_len = qm.sum(dim=1).clamp(min=1)
            t_len = tm.sum(dim=1).clamp(min=1)
            q_pool = (qe * qm).sum(dim=1) / q_len
            t_pool = (te * tm).sum(dim=1) / t_len
            cross_pool = (q_ctx * qm).sum(dim=1) / q_len

            max_sim_per_q = sim_masked.max(dim=-1).values.masked_fill(~qm.squeeze(-1), 0.0)
            mean_max_sim = max_sim_per_q.sum(dim=1, keepdim=True) / q_len
            min_max_sim = sim_masked.max(dim=-1).values.masked_fill(~qm.squeeze(-1), 1.0).min(dim=1, keepdim=True).values
            pool_cos = F.cosine_similarity(q_pool, t_pool, dim=-1).unsqueeze(-1)

            feat = torch.cat([
                q_pool, t_pool, cross_pool,
                torch.abs(q_pool - cross_pool), q_pool * cross_pool,
                mean_max_sim, min_max_sim, pool_cos,
                self.cat_emb(cat_ids.clamp(0, 127)),
            ], dim=-1)
            return self.head(feat).squeeze(-1)

    class SetRankTransformer(nn.Module):
        """Permutation-invariant slate transformer (zero positional encodings)."""

        def __init__(self, in_dim, d_model=128, nhead=4, n_layers=2, dropout=0.15):
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
            self.out_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

        def forward(self, x, pad_mask):
            h0 = self.in_proj(x)
            h = self.encoder(h0, src_key_padding_mask=pad_mask)
            return self.out_head(h0 + h).squeeze(-1)


def _pack_bag_batch(id_lists, device):
    flat, offs = [], []
    cur = 0
    for seq in id_lists:
        offs.append(cur)
        flat.extend(seq)
        cur += len(seq)
    return torch.tensor(flat, dtype=torch.long, device=device), torch.tensor(offs, dtype=torch.long, device=device)


def compute_biencoder_features(train_df, test_df, epochs=4, batch_size=512, emb_dim=128, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    print(f"Training InfoNCE Bi-Encoder on {device} (unsupervised retrieval pairs)...")

    # Sample top-3 pctr items per search across train+test (zero target used!)
    both_q = pd.concat([train_df[["search_id", "query", "title", "pctr"]], test_df[["search_id", "query", "title", "pctr"]]], ignore_index=True)
    top_pairs = both_q.sort_values(["search_id", "pctr"], ascending=[True, False]).groupby("search_id", sort=False).head(3)
    top_pairs = top_pairs[(top_pairs["query"] != "") & (top_pairs["title"] != "")]

    uq_tr_str = pd.unique(top_pairs["query"].astype(str))
    ut_tr_str = pd.unique(top_pairs["title"].astype(str))
    q_map = {s: _text_to_ids(s, max_len=24) for s in uq_tr_str}
    t_map = {s: _text_to_ids(s, max_len=40) for s in ut_tr_str}

    # Deduplicate (query, title) pairs per training epoch to strengthen in-batch InfoNCE negatives
    pairs_df = top_pairs[["query", "title"]].drop_duplicates().reset_index(drop=True)
    q_train_seqs = [q_map[s] for s in pairs_df["query"].astype(str)]
    t_train_seqs = [t_map[s] for s in pairs_df["title"].astype(str)]

    model = ContrastiveBiEncoder(emb_dim=emb_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n_pairs = len(q_train_seqs)

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n_pairs)
        tot_loss, steps = 0.0, 0
        for st in range(0, n_pairs, batch_size):
            idx = perm[st : st + batch_size]
            if len(idx) < 8:
                continue
            qi, qo = _pack_bag_batch([q_train_seqs[i] for i in idx], device)
            ti, to = _pack_bag_batch([t_train_seqs[i] for i in idx], device)
            qe = model.encode_q(qi, qo)
            te = model.encode_t(ti, to)
            scale = model.logit_scale.exp().clamp(max=50.0)
            logits = scale * (qe @ te.T)
            labels = torch.arange(len(idx), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        print(f"  BiEncoder epoch {ep + 1}/{epochs}: InfoNCE loss = {tot_loss / max(steps, 1):.4f}")

    model.eval()

    def _encode_unique(strings, is_query):
        out = np.zeros((len(strings), emb_dim), dtype=np.float32)
        seqs = [_text_to_ids(s, max_len=24 if is_query else 40) for s in strings]
        with torch.no_grad():
            for st in range(0, len(seqs), 2048):
                ids, off = _pack_bag_batch(seqs[st : st + 2048], device)
                emb = model.encode_q(ids, off) if is_query else model.encode_t(ids, off)
                out[st : st + 2048] = emb.cpu().numpy()
        return out

    def _score_df(df):
        qc, uq = pd.factorize(df["query"].astype(str), sort=False)
        tc, ut = pd.factorize(df["title"].astype(str), sort=False)
        q_emb = _encode_unique(uq, True)
        t_emb = _encode_unique(ut, False)
        gc, _ = pd.factorize(df["search_id"], sort=False)
        gc = gc.astype(np.int64)
        ng = int(gc.max()) + 1 if len(gc) else 0
        cos, cent_cos = _slate_cos_and_centroid(q_emb, t_emb, qc, tc, gc, ng)
        scale_val = float(model.logit_scale.exp().clamp(max=50.0).item())
        out = {}
        out.update(_slate_rel(cos, gc, ng, "nn_bienc_cos"))
        out["nn_bienc_dot"] = (cos * scale_val).astype(np.float32)
        out.update(_slate_rel(cent_cos, gc, ng, "nn_bienc_centroid_cos"))
        return out

    return _score_df(train_df), _score_df(test_df), model


def _listwise_pairwise_loss(logits, targets, pad_mask):
    # ListNet with linear target weights 0/1/3
    masked_logits = logits.masked_fill(pad_mask, -1e9)
    log_p = F.log_softmax(masked_logits, dim=1)
    t_sum = targets.sum(dim=1, keepdim=True).clamp(min=1e-6)
    list_loss = -(targets / t_sum * log_p).sum(dim=1).mean()

    # Graded pairwise logistic loss inside each search
    diff_t = (targets.unsqueeze(2) - targets.unsqueeze(1)).clamp(min=0.0)
    valid_pairs = (~pad_mask.unsqueeze(2)) & (~pad_mask.unsqueeze(1)) & (diff_t > 0)
    diff_s = logits.unsqueeze(2) - logits.unsqueeze(1)
    pair_loss = (F.softplus(-diff_s) * diff_t * valid_pairs).sum() / valid_pairs.sum().clamp(min=1.0)
    return 0.6 * list_loss + 0.4 * pair_loss


def _train_cross_one_split(tr_df, va_df, eval_dfs, epochs=5, batch_searches=96, lr=3e-3, seed=42):
    torch.manual_seed(seed)
    device = get_device()
    model = CrossInteractionRanker().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Filter training to positive searches
    pos_mask = tr_df.groupby("search_id", sort=False)["target"].transform("max").to_numpy() > 0
    pos_tr = tr_df.loc[pos_mask]

    # Pre-tokenize unique queries and titles once for speed
    qc_tr, uq_tr = pd.factorize(pos_tr["query"].astype(str), sort=False)
    tc_tr, ut_tr = pd.factorize(pos_tr["title"].astype(str), sort=False)
    uq_ids = [_word_ids(s, max_len=12) for s in uq_tr]
    ut_ids = [_word_ids(s, max_len=24) for s in ut_tr]

    def _pad_seqs(seqs, width):
        arr = np.zeros((len(seqs), width), dtype=np.int64)
        for i, s in enumerate(seqs):
            arr[i, : len(s)] = s[:width]
        return arr

    q_mat = _pad_seqs(uq_ids, 12)
    t_mat = _pad_seqs(ut_ids, 24)
    cats_tr = pos_tr["category"].to_numpy(dtype=np.int64)
    tgts_tr = pos_tr["target"].to_numpy(dtype=np.float32)

    gc_tr, _ = pd.factorize(pos_tr["search_id"], sort=False)
    order = np.argsort(gc_tr, kind="mergesort")
    sg = gc_tr[order]
    splits = np.flatnonzero(sg[1:] != sg[:-1]) + 1
    slices = [order[st:en] for st, en in zip(np.concatenate(([0], splits)), np.concatenate((splits, [len(order)])))]

    for ep in range(epochs):
        model.train()
        np.random.shuffle(slices)
        tot_loss, nb = 0.0, 0
        for b_st in range(0, len(slices), batch_searches):
            batch_sl = slices[b_st : b_st + batch_searches]
            max_len = max(len(x) for x in batch_sl)
            bsz = len(batch_sl)
            flat_idx = np.concatenate(batch_sl)
            q_b = torch.tensor(q_mat[qc_tr[flat_idx]], dtype=torch.long, device=device)
            t_b = torch.tensor(t_mat[tc_tr[flat_idx]], dtype=torch.long, device=device)
            c_b = torch.tensor(cats_tr[flat_idx], dtype=torch.long, device=device)
            scores_flat = model(q_b, t_b, c_b)

            # Vectorized scatter of flat scores into padded [B, max_len] tensor
            y_b = np.zeros((bsz, max_len), dtype=np.float32)
            pad_np = np.ones((bsz, max_len), dtype=bool)
            for r, sl in enumerate(batch_sl):
                ln = len(sl)
                y_b[r, :ln] = tgts_tr[sl]
                pad_np[r, :ln] = False

            pad = torch.tensor(pad_np, dtype=torch.bool, device=device)
            tgts = torch.tensor(y_b, dtype=torch.float32, device=device)
            logits = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
            logits[~pad] = scores_flat

            loss = _listwise_pairwise_loss(logits, tgts, pad)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            nb += 1

    model.eval()

    def _predict_df(df):
        # Deduplicate (query, title, category) for fast MPS inference
        q_s = df["query"].astype(str)
        t_s = df["title"].astype(str)
        c_s = df["category"].to_numpy(dtype=np.int64)
        uniq_df = pd.DataFrame({"q": q_s, "t": t_s, "c": c_s})
        p_codes, uniq_idx = pd.factorize(pd.MultiIndex.from_frame(uniq_df), sort=False)
        uq_strs = [x[0] for x in uniq_idx]
        ut_strs = [x[1] for x in uniq_idx]
        uc_arr = np.array([x[2] for x in uniq_idx], dtype=np.int64)
        qm = _pad_seqs([_word_ids(s, max_len=12) for s in uq_strs], 12)
        tm = _pad_seqs([_word_ids(s, max_len=24) for s in ut_strs], 24)
        u_scores = np.zeros(len(uniq_idx), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(uniq_idx), 4096):
                en = min(st + 4096, len(uniq_idx))
                sc = model(
                    torch.tensor(qm[st:en], dtype=torch.long, device=device),
                    torch.tensor(tm[st:en], dtype=torch.long, device=device),
                    torch.tensor(uc_arr[st:en], dtype=torch.long, device=device),
                )
                u_scores[st:en] = sc.cpu().numpy()
        return u_scores[p_codes]

    return [_predict_df(edf) for edf in eval_dfs]


def run_oof_cross_ranker(train_df, folds_df, test_df, temporal_tr_mask=None, temporal_va_mask=None, epochs=5):
    print("Training OOF Cross-Interaction Neural Text Ranker on MPS...")
    fmap = train_df["search_id"].map(pd.Series(folds_df["fold"].to_numpy(), index=folds_df["search_id"])).to_numpy()
    oof = np.zeros(len(train_df), dtype=np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float32)
    n_folds = int(folds_df["fold"].nunique())

    for f in range(n_folds):
        va_m = fmap == f
        va_p, te_p = _train_cross_one_split(train_df.loc[~va_m], train_df.loc[va_m], [train_df.loc[va_m], test_df], epochs=epochs, seed=42 + f)
        oof[va_m] = va_p
        test_preds += te_p / n_folds
        print(f"  CrossText fold {f} done (std={va_p.std():.3f})")

    temp_tr_oof, temp_va_preds = None, None
    if temporal_tr_mask is not None and temporal_va_mask is not None:
        tr_sub = train_df.loc[temporal_tr_mask].reset_index(drop=True)
        # Inner 3-fold OOF on days 0..2 so temporal train cross_score has zero day-4 or in-sample leakage
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=3)
        temp_tr_oof = np.zeros(len(tr_sub), dtype=np.float32)
        for k_fold, (it_idx, iv_idx) in enumerate(gkf.split(tr_sub, groups=tr_sub["search_id"])):
            (iv_p,) = _train_cross_one_split(tr_sub.iloc[it_idx], tr_sub.iloc[iv_idx], [tr_sub.iloc[iv_idx]], epochs=max(epochs - 1, 3), seed=200 + k_fold)
            temp_tr_oof[iv_idx] = iv_p
        (temp_va_preds,) = _train_cross_one_split(tr_sub, train_df.loc[temporal_va_mask], [train_df.loc[temporal_va_mask]], epochs=epochs, seed=101)
        print(f"  CrossText temporal done (tr_oof std={temp_tr_oof.std():.3f}, val std={temp_va_preds.std():.3f})")

    return oof, test_preds, temp_tr_oof, temp_va_preds


def _fit_standardizer(X):
    mean = np.nanmean(X, axis=0, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.nanstd(X, axis=0, keepdims=True)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def _apply_standardizer(X, mean, std, clip=8.0):
    z = (X - mean) / std
    z = np.nan_to_num(z, nan=0.0, posinf=clip, neginf=-clip)
    return np.clip(z, -clip, clip).astype(np.float32)


def _train_setrank_split(X_tr, y_tr, sids_tr, X_eval_list, sids_eval_list, epochs=10, batch_searches=64, lr=1.5e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    mean, std = _fit_standardizer(X_tr)
    X_tr_s = _apply_standardizer(X_tr, mean, std)

    # Filter to positive searches for training
    s_df = pd.DataFrame({"sid": sids_tr, "y": y_tr})
    pos_mask = s_df.groupby("sid", sort=False)["y"].transform("max").to_numpy() > 0
    X_pos = X_tr_s[pos_mask]
    y_pos = y_tr[pos_mask].astype(np.float32)
    gc, _ = pd.factorize(sids_tr[pos_mask], sort=False)
    order = np.argsort(gc, kind="mergesort")
    sg = gc[order]
    splits = np.flatnonzero(sg[1:] != sg[:-1]) + 1
    slices = [order[st:en] for st, en in zip(np.concatenate(([0], splits)), np.concatenate((splits, [len(order)])))]

    model = SetRankTransformer(in_dim=X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(epochs):
        model.train()
        np.random.shuffle(slices)
        tot_loss, nb = 0.0, 0
        for b_st in range(0, len(slices), batch_searches):
            batch_sl = slices[b_st : b_st + batch_searches]
            max_len = max(len(x) for x in batch_sl)
            bsz = len(batch_sl)
            x_b = np.zeros((bsz, max_len, X_tr.shape[1]), dtype=np.float32)
            y_b = np.zeros((bsz, max_len), dtype=np.float32)
            pad = np.ones((bsz, max_len), dtype=bool)
            for r, sl in enumerate(batch_sl):
                ln = len(sl)
                x_b[r, :ln] = X_pos[sl]
                y_b[r, :ln] = y_pos[sl]
                pad[r, :ln] = False

            logits = model(torch.tensor(x_b, device=device), torch.tensor(pad, device=device))
            loss = _listwise_pairwise_loss(logits, torch.tensor(y_b, device=device), torch.tensor(pad, device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()

    model.eval()
    preds_out = []
    with torch.no_grad():
        for X_ev, sids_ev in zip(X_eval_list, sids_eval_list):
            X_ev_s = _apply_standardizer(X_ev, mean, std)
            gc_ev, _ = pd.factorize(sids_ev, sort=False)
            ord_ev = np.argsort(gc_ev, kind="mergesort")
            sg_ev = gc_ev[ord_ev]
            sp_ev = np.flatnonzero(sg_ev[1:] != sg_ev[:-1]) + 1
            ev_slices = [ord_ev[st:en] for st, en in zip(np.concatenate(([0], sp_ev)), np.concatenate((sp_ev, [len(ord_ev)])))]
            out_scores = np.zeros(len(X_ev), dtype=np.float32)
            for b_st in range(0, len(ev_slices), 128):
                batch_sl = ev_slices[b_st : b_st + 128]
                max_len = max(len(x) for x in batch_sl)
                x_b = np.zeros((len(batch_sl), max_len, X_ev.shape[1]), dtype=np.float32)
                pad = np.ones((len(batch_sl), max_len), dtype=bool)
                for r, sl in enumerate(batch_sl):
                    x_b[r, : len(sl)] = X_ev_s[sl]
                    pad[r, : len(sl)] = False
                sc = model(torch.tensor(x_b, device=device), torch.tensor(pad, device=device)).cpu().numpy()
                for r, sl in enumerate(batch_sl):
                    out_scores[sl] = sc[r, : len(sl)]
            preds_out.append(out_scores)
    return preds_out


def run_setrank_cv(X_tr, y_tr, sids_tr, fold_arr, X_te, sids_te, temp_tr_mask=None, temp_va_mask=None, epochs=10):
    print(f"Training SetRank Slate-Transformer on {get_device()} (dim={X_tr.shape[1]})...")
    n_folds = int(fold_arr.max()) + 1
    oof = np.zeros(len(X_tr), dtype=np.float32)
    test_preds = np.zeros(len(X_te), dtype=np.float32)

    for f in range(n_folds):
        va_m = fold_arr == f
        va_p, te_p = _train_setrank_split(
            X_tr[~va_m], y_tr[~va_m], sids_tr[~va_m],
            [X_tr[va_m], X_te], [sids_tr[va_m], sids_te],
            epochs=epochs, seed=42 + f,
        )
        oof[va_m] = va_p
        test_preds += te_p / n_folds
        print(f"  SetRank fold {f} done")

    temp_preds = None
    if temp_tr_mask is not None and temp_va_mask is not None:
        (temp_preds,) = _train_setrank_split(
            X_tr[temp_tr_mask], y_tr[temp_tr_mask], sids_tr[temp_tr_mask],
            [X_tr[temp_va_mask]], [sids_tr[temp_va_mask]],
            epochs=epochs, seed=101,
        )
        print("  SetRank temporal day 4 done")

    return oof, test_preds, temp_preds


# Optional online helpers for HF Bi-Encoder & DeepSeek API judge (graceful offline fallback)
def compute_hf_biencoder_features(queries, titles, model_name="sergeyzh/rubert-tiny-turbo", batch_size=256):
    try:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
        mdl = AutoModel.from_pretrained(model_name).to(get_device()).eval()
        # Minimal placeholder return if user runs online
        return None
    except Exception as err:
        print(f"HF Bi-Encoder skipped (offline or unavailable): {err}")
        return None


def run_deepseek_judge_sample(pairs, model="deepseek-chat", max_items=10):
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("PROXYAPI_API_KEY")
    if not api_key:
        print("DeepSeek judge skipped: no API key set.")
        return []
    try:
        from openai import OpenAI
        base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
        client = OpenAI(api_key=api_key, base_url=base_url)
        out = []
        for q, t in list(pairs)[:max_items]:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": f"Rate relevance 0/1/3 for query='{q}' title='{t}'. Output integer only."}],
                max_tokens=4,
            )
            out.append(resp.choices[0].message.content.strip())
        return out
    except Exception as err:
        print(f"DeepSeek judge skipped (offline or API error): {err}")
        return []


def _add_cross_rel(df, raw_scores, prefix):
    gc, _ = pd.factorize(df["search_id"], sort=False)
    gc = gc.astype(np.int64)
    ng = int(gc.max()) + 1 if len(gc) else 0
    return _slate_rel(raw_scores, gc, ng, prefix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["nlp_features", "setrank", "setrank_temporal", "all"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--setrank-epochs", type=int, default=10)
    args = parser.parse_args()

    if args.step in ("nlp_features", "all"):
        str_cols = ["search_id", "item_id", "query", "title"]
        tr = pd.read_csv(DATA_DIR / "train.csv.gz", usecols=[*str_cols, "day", "pctr", "category", "target"], dtype={c: "string" for c in str_cols}, keep_default_na=False)
        te = pd.read_csv(DATA_DIR / "test.csv.gz", usecols=[*str_cols, "day", "pctr", "category"], dtype={c: "string" for c in str_cols}, keep_default_na=False)
        folds = pd.read_csv(CACHE_DIR / "folds.csv", dtype={"search_id": "string"})

        lsa_tr, lsa_te = compute_lsa_features(tr, te)
        bi_tr, bi_te, _ = compute_biencoder_features(tr, te, epochs=4)

        days = tr["day"].to_numpy()
        t_tr_m, t_va_m = np.isin(days, (0, 1, 2)), (days == 4)
        oof_cross, te_cross, tmp_tr_cross, tmp_va_cross = run_oof_cross_ranker(tr, folds, te, t_tr_m, t_va_m, epochs=args.epochs)
        cr_tr = _add_cross_rel(tr, oof_cross, "nn_cross_score")
        cr_te = _add_cross_rel(te, te_cross, "nn_cross_score")
        cr_tmp_tr = _add_cross_rel(tr.loc[t_tr_m], tmp_tr_cross, "nn_cross_score")
        cr_tmp_va = _add_cross_rel(tr.loc[t_va_m], tmp_va_cross, "nn_cross_score")

        tr_dict = {**lsa_tr, **bi_tr, **cr_tr}
        te_dict = {**lsa_te, **bi_te, **cr_te}
        np.savez(CACHE_DIR / "feat_neural_train.npz", **tr_dict)
        np.savez(CACHE_DIR / "feat_neural_test.npz", **te_dict)
        np.savez(CACHE_DIR / "feat_neural_temp_tr.npz", **cr_tmp_tr)
        np.savez(CACHE_DIR / "feat_neural_temp_va.npz", **cr_tmp_va)
        np.save(CACHE_DIR / "oof_cross_nn.npy", oof_cross.astype(np.float32))
        np.save(CACHE_DIR / "test_cross_nn.npy", te_cross.astype(np.float32))
        np.save(CACHE_DIR / "temporal_cross_nn.npy", tmp_va_cross.astype(np.float32))
        print(f"Saved neural NLP features: {len(tr_dict)} columns -> feat_neural_{{train,test}}.npz")

    if args.step in ("setrank", "all"):
        meta = np.load(CACHE_DIR / "setrank_meta.npz", allow_pickle=False)
        X_tr = np.load(CACHE_DIR / "setrank_X_train.npy", mmap_mode="r")
        X_te = np.load(CACHE_DIR / "setrank_X_test.npy", mmap_mode="r")
        oof_sr, te_sr, _ = run_setrank_cv(
            X_tr, meta["y_train"], meta["sids_train"], meta["folds_train"],
            X_te, meta["sids_test"],
            epochs=args.setrank_epochs,
        )
        np.save(CACHE_DIR / "oof_setrank.npy", oof_sr.astype(np.float32))
        np.save(CACHE_DIR / "test_setrank.npy", te_sr.astype(np.float32))
        print("Saved cache/oof_setrank.npy and cache/test_setrank.npy")

    if args.step == "setrank_temporal":
        meta = np.load(CACHE_DIR / "setrank_temp_meta.npz", allow_pickle=False)
        X_tr_t = np.load(CACHE_DIR / "setrank_X_temp_tr.npy", mmap_mode="r")
        X_va_t = np.load(CACHE_DIR / "setrank_X_temp_va.npy", mmap_mode="r")
        (tmp_sr,) = _train_setrank_split(
            X_tr_t, meta["y_tr"], meta["sids_tr"],
            [X_va_t], [meta["sids_va"]],
            epochs=args.setrank_epochs, seed=101,
        )
        np.save(CACHE_DIR / "temporal_setrank.npy", tmp_sr.astype(np.float32))
        print("Saved cache/temporal_setrank.npy")


if __name__ == "__main__":
    main()
