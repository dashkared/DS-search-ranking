import argparse
import math
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # в основном окружении torch нет, тогда нейросетевые шаги просто не запустятся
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


def _clean_text(s):
    if not s:
        return ""
    return " ".join(_TOK_RE.findall(str(s).replace("[скрыто]", " ").lower().replace("ё", "е")))


def _translit(s):
    return s.translate(_CYR_TRANS)


def _bucket(tok, n_buckets):
    # 0 оставляем под паддинг
    return (zlib.crc32(tok.encode("utf-8")) % (n_buckets - 1)) + 1


def _text_to_ids(text, n_buckets=65536, max_len=32):
    clean = _clean_text(text)
    if not clean:
        return [0]
    ids = []
    for word in clean.split():
        ids.append(_bucket("w:" + word, n_buckets))
        latin = _translit(word)
        if latin != word:
            ids.append(_bucket("t:" + latin, n_buckets))
        if len(latin) >= 3:
            # по три символа слова, как в char-ngram tf-idf
            padded = f"<{latin}>"
            for k in range(len(padded) - 2):
                ids.append(_bucket("c:" + padded[k:k + 3], n_buckets))
    return ids[:max_len] if ids else [0]


def _word_ids(text, n_buckets=65536, max_len=16):
    clean = _clean_text(text)
    if not clean:
        return [0]
    ids = []
    for word in clean.split()[:max_len]:
        ids.append(_bucket("w:" + word, n_buckets))
        latin = _translit(word)
        if latin != word and len(ids) < max_len:
            ids.append(_bucket("t:" + latin, n_buckets))
    return ids[:max_len] if ids else [0]


def _slate_relative(vals, grp_codes, prefix):
    """Значение относительно своего слайда: сам скор, ранг, z-score, разница с максимумом."""
    v = np.asarray(vals, dtype=np.float64)
    grouped = pd.Series(v).groupby(grp_codes, sort=False)
    mean = grouped.transform("mean").to_numpy(dtype=np.float64)
    std = grouped.transform("std").fillna(0.0).to_numpy(dtype=np.float64)
    max_val = grouped.transform("max").to_numpy(dtype=np.float64)
    ranks = grouped.rank(method="average", ascending=False).to_numpy(dtype=np.float64)
    z = np.zeros_like(v)
    np.divide(v - mean, std, out=z, where=std > 1e-6)
    return {
        prefix: v.astype(np.float32),
        f"{prefix}_rank": ranks.astype(np.float32),
        f"{prefix}_zscore": z.astype(np.float32),
        f"{prefix}_diff_max": (v - max_val).astype(np.float32),
    }


def _slate_cos_and_centroid(q_emb, t_emb, q_codes, t_codes, grp_codes, n_groups):
    cos = np.sum(q_emb[q_codes] * t_emb[t_codes], axis=1).astype(np.float32)
    emb_dim = t_emb.shape[1]
    t_rows = t_emb[t_codes].astype(np.float64)
    # суммы по слайдам набираем по одной колонке: иначе на большой матрице не хватит памяти
    sums = np.zeros((n_groups, emb_dim), dtype=np.float64)
    for j in range(emb_dim):
        sums[:, j] = np.bincount(grp_codes, weights=t_rows[:, j], minlength=n_groups)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    centroids = np.divide(sums, norms, out=np.zeros_like(sums), where=norms > 1e-8).astype(np.float32)
    cent_cos = np.sum(t_emb[t_codes] * centroids[grp_codes], axis=1).astype(np.float32)
    return cos, cent_cos


def get_device():
    """Считаем на GPU, если он есть, иначе на CPU."""
    if torch is None:
        raise RuntimeError("для нейросетевых шагов нужен PyTorch, см. README про отдельное окружение")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_lsa_features(train_df, test_df, n_comp=64, max_fit_titles=300_000):
    print(f"Fitting {n_comp}-d LSA (TruncatedSVD) on word+char TF-IDF...")
    train_queries = sorted({_clean_text(s) for s in pd.unique(train_df["query"].astype(str))} - {""})
    train_titles = sorted({_clean_text(s) for s in pd.unique(train_df["title"].astype(str))} - {""})
    # тайтлов очень много, поэтому в fit берём их равномерно по списку, а не все подряд
    step = max(1, len(train_titles) // max_fit_titles)
    fit_texts = [*train_titles[::step][:max_fit_titles], *train_queries] or ["empty"]
    fit_latin = [_translit(s) for s in fit_texts]
    min_df_char = 5 if len(fit_latin) >= 100 else 1
    min_df_word = 3 if len(fit_texts) >= 100 else 1

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df_char,
                               max_features=120_000, sublinear_tf=True, dtype=np.float32)
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df_word, max_features=80_000,
                               sublinear_tf=True, token_pattern=r"[a-zа-я0-9]+", dtype=np.float32)
    X_char = char_vec.fit_transform(fit_latin)
    X_word = word_vec.fit_transform(fit_texts)

    X_fit = hstack([X_word, X_char])
    eff_comp = max(1, min(n_comp, X_fit.shape[0] - 1, X_fit.shape[1] - 1))
    svd = TruncatedSVD(n_components=eff_comp, random_state=42)
    svd.fit(X_fit)

    def _encode(df):
        q_codes, q_uniq = pd.factorize(df["query"].astype(str), sort=False)
        t_codes, t_uniq = pd.factorize(df["title"].astype(str), sort=False)
        q_clean = [_clean_text(s) for s in q_uniq]
        t_clean = [_clean_text(s) for s in t_uniq]

        def _project(texts):
            matrix = hstack([word_vec.transform(texts), char_vec.transform([_translit(s) for s in texts])])
            emb = svd.transform(matrix).astype(np.float32)
            norm = np.linalg.norm(emb, axis=1, keepdims=True)
            return np.divide(emb, norm, out=np.zeros_like(emb), where=norm > 1e-8)

        q_emb = _project(q_clean)
        t_emb = _project(t_clean)
        group_codes, _ = pd.factorize(df["search_id"], sort=False)
        group_codes = group_codes.astype(np.int64)
        n_groups = int(group_codes.max()) + 1 if len(group_codes) else 0
        cos, cent_cos = _slate_cos_and_centroid(q_emb, t_emb, q_codes, t_codes, group_codes, n_groups)
        feats = _slate_relative(cos, group_codes, "nn_lsa_cos")
        feats.update(_slate_relative(cent_cos, group_codes, "nn_lsa_centroid_cos"))
        return feats

    return _encode(train_df), _encode(test_df)


if nn is not None:
    class ContrastiveBiEncoder(nn.Module):
        def __init__(self, n_buckets=65536, emb_dim=128):
            super().__init__()
            self.emb = nn.EmbeddingBag(n_buckets, emb_dim, mode="mean", padding_idx=0)
            self.q_proj = nn.Sequential(
                nn.LayerNorm(emb_dim), nn.Linear(emb_dim, 192), nn.GELU(), nn.Linear(192, emb_dim)
            )
            self.t_proj = nn.Sequential(
                nn.LayerNorm(emb_dim), nn.Linear(emb_dim, 192), nn.GELU(), nn.Linear(192, emb_dim)
            )
            self.logit_scale = nn.Parameter(torch.tensor(math.log(15.0)))

        def encode_q(self, q_ids, q_off):
            h = self.emb(q_ids, q_off)
            return F.normalize(h + self.q_proj(h), dim=-1)

        def encode_t(self, t_ids, t_off):
            h = self.emb(t_ids, t_off)
            return F.normalize(h + self.t_proj(h), dim=-1)

    class CrossInteractionRanker(nn.Module):
        """Скор пары запрос-товар: query смотрит на title через attention, дальше небольшой MLP."""

        def __init__(self, n_buckets=65536, emb_dim=64, n_cats=128):
            super().__init__()
            self.tok_emb = nn.Embedding(n_buckets, emb_dim, padding_idx=0)
            self.cat_emb = nn.Embedding(n_cats, 16)
            self.q_norm = nn.LayerNorm(emb_dim)
            self.t_norm = nn.LayerNorm(emb_dim)
            # пулы q и t, attended q, разница, произведение (5*64) + 3 статистики сходства + 16 категория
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

            # самые похожие слова запроса на товар и наоборот
            max_sim_per_q = sim_masked.max(dim=-1).values.masked_fill(~qm.squeeze(-1), 0.0)
            mean_max_sim = max_sim_per_q.sum(dim=1, keepdim=True) / q_len
            min_max_sim = sim_masked.max(dim=-1).values.masked_fill(~qm.squeeze(-1), 1.0)
            min_max_sim = min_max_sim.min(dim=1, keepdim=True).values
            pool_cos = F.cosine_similarity(q_pool, t_pool, dim=-1).unsqueeze(-1)

            feat = torch.cat([
                q_pool,
                t_pool,
                cross_pool,
                torch.abs(q_pool - cross_pool),
                q_pool * cross_pool,
                mean_max_sim,
                min_max_sim,
                pool_cos,
                self.cat_emb(cat_ids.clamp(0, 127)),
            ], dim=-1)
            return self.head(feat).squeeze(-1)

    class SetRankTransformer(nn.Module):
        """Трансформер по всему слайду без позиционных кодировок: важен только состав."""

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
    """Плоский список id и смещения последовательностей для EmbeddingBag."""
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

    # берём топ-3 по pctr на каждый поиск из train+test, target не смотрим
    both = pd.concat(
        [train_df[["search_id", "query", "title", "pctr"]], test_df[["search_id", "query", "title", "pctr"]]],
        ignore_index=True,
    )
    top_pairs = both.sort_values(["search_id", "pctr"], ascending=[True, False]).groupby("search_id", sort=False).head(3)
    top_pairs = top_pairs[(top_pairs["query"] != "") & (top_pairs["title"] != "")]

    uniq_queries = pd.unique(top_pairs["query"].astype(str))
    uniq_titles = pd.unique(top_pairs["title"].astype(str))
    q_id_map = {s: _text_to_ids(s, max_len=24) for s in uniq_queries}
    t_id_map = {s: _text_to_ids(s, max_len=40) for s in uniq_titles}

    # одинаковые пары убираем, чтобы в батче было больше разных негативов
    pairs_df = top_pairs[["query", "title"]].drop_duplicates().reset_index(drop=True)
    q_train_seqs = [q_id_map[s] for s in pairs_df["query"].astype(str)]
    t_train_seqs = [t_id_map[s] for s in pairs_df["title"].astype(str)]

    model = ContrastiveBiEncoder(emb_dim=emb_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n_pairs = len(q_train_seqs)

    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(n_pairs)
        total_loss, n_steps = 0.0, 0
        for start in range(0, n_pairs, batch_size):
            batch_idx = perm[start:start + batch_size]
            if len(batch_idx) < 8:
                continue
            q_ids_b, q_offs_b = _pack_bag_batch([q_train_seqs[i] for i in batch_idx], device)
            t_ids_b, t_offs_b = _pack_bag_batch([t_train_seqs[i] for i in batch_idx], device)
            q_emb = model.encode_q(q_ids_b, q_offs_b)
            t_emb = model.encode_t(t_ids_b, t_offs_b)
            scale = model.logit_scale.exp().clamp(max=50.0)
            logits = scale * (q_emb @ t_emb.T)
            labels = torch.arange(len(batch_idx), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        print(f"  BiEncoder epoch {epoch + 1}/{epochs}: InfoNCE loss = {total_loss / max(n_steps, 1):.4f}")

    model.eval()

    def _embed_unique(texts, is_query):
        out = np.zeros((len(texts), emb_dim), dtype=np.float32)
        seqs = [_text_to_ids(s, max_len=24 if is_query else 40) for s in texts]
        with torch.no_grad():
            for start in range(0, len(seqs), 2048):
                ids, offs = _pack_bag_batch(seqs[start:start + 2048], device)
                emb = model.encode_q(ids, offs) if is_query else model.encode_t(ids, offs)
                out[start:start + 2048] = emb.cpu().numpy()
        return out

    def _score_df(df):
        q_codes, q_uniq = pd.factorize(df["query"].astype(str), sort=False)
        t_codes, t_uniq = pd.factorize(df["title"].astype(str), sort=False)
        q_emb = _embed_unique(q_uniq, True)
        t_emb = _embed_unique(t_uniq, False)
        group_codes, _ = pd.factorize(df["search_id"], sort=False)
        group_codes = group_codes.astype(np.int64)
        n_groups = int(group_codes.max()) + 1 if len(group_codes) else 0
        cos, cent_cos = _slate_cos_and_centroid(q_emb, t_emb, q_codes, t_codes, group_codes, n_groups)
        scale = float(model.logit_scale.exp().clamp(max=50.0).item())
        feats = _slate_relative(cos, group_codes, "nn_bienc_cos")
        feats["nn_bienc_dot"] = (cos * scale).astype(np.float32)
        feats.update(_slate_relative(cent_cos, group_codes, "nn_bienc_centroid_cos"))
        return feats

    return _score_df(train_df), _score_df(test_df), model


def _listwise_pairwise_loss(logits, targets, pad_mask):
    # listwise-часть: ListNet с весами 0/1/3
    masked_logits = logits.masked_fill(pad_mask, -1e9)
    log_p = F.log_softmax(masked_logits, dim=1)
    t_sum = targets.sum(dim=1, keepdim=True).clamp(min=1e-6)
    list_loss = -(targets / t_sum * log_p).sum(dim=1).mean()

    # попарный logistic loss внутри поиска, разница в target — вес пары
    diff_t = (targets.unsqueeze(2) - targets.unsqueeze(1)).clamp(min=0.0)
    valid_pairs = (~pad_mask.unsqueeze(2)) & (~pad_mask.unsqueeze(1)) & (diff_t > 0)
    diff_s = logits.unsqueeze(2) - logits.unsqueeze(1)
    pair_loss = (F.softplus(-diff_s) * diff_t * valid_pairs).sum() / valid_pairs.sum().clamp(min=1.0)
    return 0.6 * list_loss + 0.4 * pair_loss


def _train_cross_one_split(train_df, eval_dfs, epochs=5, batch_searches=96, lr=3e-3, seed=42):
    torch.manual_seed(seed)
    device = get_device()
    model = CrossInteractionRanker().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def _pad_seqs(seqs, width):
        arr = np.zeros((len(seqs), width), dtype=np.int64)
        for i, s in enumerate(seqs):
            arr[i, : len(s)] = s[:width]
        return arr

    # учимся только на поисках, где есть хоть один релевантный документ
    pos_mask = train_df.groupby("search_id", sort=False)["target"].transform("max").to_numpy() > 0
    pos_df = train_df.loc[pos_mask]

    # тексты размечаем один раз, дальше берём по индексам
    q_codes, q_uniq = pd.factorize(pos_df["query"].astype(str), sort=False)
    t_codes, t_uniq = pd.factorize(pos_df["title"].astype(str), sort=False)
    q_mat = _pad_seqs([_word_ids(s, max_len=12) for s in q_uniq], 12)
    t_mat = _pad_seqs([_word_ids(s, max_len=24) for s in t_uniq], 24)
    cats = pos_df["category"].to_numpy(dtype=np.int64)
    targets = pos_df["target"].to_numpy(dtype=np.float32)

    group_codes, _ = pd.factorize(pos_df["search_id"], sort=False)
    order = np.argsort(group_codes, kind="mergesort")
    sorted_codes = group_codes[order]
    cuts = np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1
    search_slices = list(np.split(order, cuts))

    for epoch in range(epochs):
        model.train()
        np.random.shuffle(search_slices)
        total_loss, n_batches = 0.0, 0
        for start in range(0, len(search_slices), batch_searches):
            batch = search_slices[start:start + batch_searches]
            max_len = max(len(sl) for sl in batch)
            bsz = len(batch)
            flat_idx = np.concatenate(batch)

            scores_flat = model(
                torch.tensor(q_mat[q_codes[flat_idx]], dtype=torch.long, device=device),
                torch.tensor(t_mat[t_codes[flat_idx]], dtype=torch.long, device=device),
                torch.tensor(cats[flat_idx], dtype=torch.long, device=device),
            )

            # раскладываем плоские скоры обратно в [B, max_len] с паддингом
            target_pad = np.zeros((bsz, max_len), dtype=np.float32)
            pad_np = np.ones((bsz, max_len), dtype=bool)
            for row, sl in enumerate(batch):
                ln = len(sl)
                target_pad[row, :ln] = targets[sl]
                pad_np[row, :ln] = False

            pad = torch.tensor(pad_np, dtype=torch.bool, device=device)
            logits = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
            logits[~pad] = scores_flat

            loss = _listwise_pairwise_loss(logits, torch.tensor(target_pad, dtype=torch.float32, device=device), pad)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1

    model.eval()

    def _predict(df):
        # одинаковые тройки (query, title, category) считаем один раз, иначе один и тот же текст
        # прогоняется через модель по нескольку раз
        triples = pd.MultiIndex.from_arrays([
            df["query"].astype(str),
            df["title"].astype(str),
            df["category"].to_numpy(dtype=np.int64),
        ])
        codes, uniq = pd.factorize(triples, sort=False)
        q_mat_u = _pad_seqs([_word_ids(item[0], max_len=12) for item in uniq], 12)
        t_mat_u = _pad_seqs([_word_ids(item[1], max_len=24) for item in uniq], 24)
        cats_u = np.array([item[2] for item in uniq], dtype=np.int64)
        scores = np.zeros(len(uniq), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(uniq), 4096):
                end = min(start + 4096, len(uniq))
                preds = model(
                    torch.tensor(q_mat_u[start:end], dtype=torch.long, device=device),
                    torch.tensor(t_mat_u[start:end], dtype=torch.long, device=device),
                    torch.tensor(cats_u[start:end], dtype=torch.long, device=device),
                )
                scores[start:end] = preds.cpu().numpy()
        return scores[codes]

    return [_predict(edf) for edf in eval_dfs]


def run_oof_cross_ranker(train_df, folds_df, test_df, temporal_tr_mask=None, temporal_va_mask=None, epochs=5):
    print("Training OOF Cross-Interaction Neural Text Ranker...")
    fold_of_row = train_df["search_id"].map(
        pd.Series(folds_df["fold"].to_numpy(), index=folds_df["search_id"])
    ).to_numpy()
    oof = np.zeros(len(train_df), dtype=np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float32)
    n_folds = int(folds_df["fold"].nunique())

    for f in range(n_folds):
        va_mask = fold_of_row == f
        va_p, te_p = _train_cross_one_split(
            train_df.loc[~va_mask], [train_df.loc[va_mask], test_df],
            epochs=epochs, seed=42 + f,
        )
        oof[va_mask] = va_p
        test_preds += te_p / n_folds
        print(f"  CrossText fold {f} done (std={va_p.std():.3f})")

    temp_tr_oof, temp_va_preds = None, None
    if temporal_tr_mask is not None and temporal_va_mask is not None:
        temp_train = train_df.loc[temporal_tr_mask].reset_index(drop=True)
        # внутренний 3-fold OOF по дням 0..2, чтобы в temporal-фичах не было утечки с дня 4
        temp_tr_oof = np.zeros(len(temp_train), dtype=np.float32)
        gkf = GroupKFold(n_splits=3)
        for k, (it_idx, iv_idx) in enumerate(gkf.split(temp_train, groups=temp_train["search_id"])):
            (iv_p,) = _train_cross_one_split(
                temp_train.iloc[it_idx], [temp_train.iloc[iv_idx]],
                epochs=max(epochs - 1, 3), seed=200 + k,
            )
            temp_tr_oof[iv_idx] = iv_p
        (temp_va_preds,) = _train_cross_one_split(
            temp_train, [train_df.loc[temporal_va_mask]],
            epochs=epochs, seed=101,
        )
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

    # как и в кросс-ранкере, учимся только на поисках с релевантными документами
    sids_series = pd.DataFrame({"sid": sids_tr, "y": y_tr})
    pos_mask = sids_series.groupby("sid", sort=False)["y"].transform("max").to_numpy() > 0
    X_pos = X_tr_s[pos_mask]
    y_pos = y_tr[pos_mask].astype(np.float32)
    group_codes, _ = pd.factorize(sids_tr[pos_mask], sort=False)
    order = np.argsort(group_codes, kind="mergesort")
    sorted_codes = group_codes[order]
    cuts = np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1
    search_slices = list(np.split(order, cuts))

    model = SetRankTransformer(in_dim=X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        np.random.shuffle(search_slices)
        total_loss, n_batches = 0.0, 0
        for start in range(0, len(search_slices), batch_searches):
            batch = search_slices[start:start + batch_searches]
            max_len = max(len(sl) for sl in batch)
            bsz = len(batch)
            x_b = np.zeros((bsz, max_len, X_tr.shape[1]), dtype=np.float32)
            y_b = np.zeros((bsz, max_len), dtype=np.float32)
            pad_np = np.ones((bsz, max_len), dtype=bool)
            for row, sl in enumerate(batch):
                ln = len(sl)
                x_b[row, :ln] = X_pos[sl]
                y_b[row, :ln] = y_pos[sl]
                pad_np[row, :ln] = False

            pad = torch.tensor(pad_np, device=device)
            logits = model(torch.tensor(x_b, device=device), pad)
            loss = _listwise_pairwise_loss(logits, torch.tensor(y_b, device=device), pad)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        sched.step()

    model.eval()
    preds_out = []
    with torch.no_grad():
        for X_eval, sids_eval in zip(X_eval_list, sids_eval_list):
            X_eval_s = _apply_standardizer(X_eval, mean, std)
            eval_codes, _ = pd.factorize(sids_eval, sort=False)
            eval_order = np.argsort(eval_codes, kind="mergesort")
            eval_sorted = eval_codes[eval_order]
            cuts = np.flatnonzero(eval_sorted[1:] != eval_sorted[:-1]) + 1
            eval_slices = list(np.split(eval_order, cuts))
            scores = np.zeros(len(X_eval), dtype=np.float32)
            for start in range(0, len(eval_slices), 128):
                batch = eval_slices[start:start + 128]
                max_len = max(len(sl) for sl in batch)
                x_b = np.zeros((len(batch), max_len, X_eval.shape[1]), dtype=np.float32)
                pad_np = np.ones((len(batch), max_len), dtype=bool)
                for row, sl in enumerate(batch):
                    x_b[row, :len(sl)] = X_eval_s[sl]
                    pad_np[row, :len(sl)] = False
                preds = model(
                    torch.tensor(x_b, device=device),
                    torch.tensor(pad_np, device=device),
                ).cpu().numpy()
                for row, sl in enumerate(batch):
                    scores[sl] = preds[row, :len(sl)]
            preds_out.append(scores)
    return preds_out


def run_setrank_cv(X_tr, y_tr, sids_tr, fold_arr, X_te, sids_te, temp_tr_mask=None, temp_va_mask=None, epochs=10):
    print(f"Training SetRank Slate-Transformer on {get_device()} (dim={X_tr.shape[1]})...")
    n_folds = int(fold_arr.max()) + 1
    oof = np.zeros(len(X_tr), dtype=np.float32)
    test_preds = np.zeros(len(X_te), dtype=np.float32)

    for f in range(n_folds):
        va_mask = fold_arr == f
        va_p, te_p = _train_setrank_split(
            X_tr[~va_mask], y_tr[~va_mask], sids_tr[~va_mask],
            [X_tr[va_mask], X_te], [sids_tr[va_mask], sids_te],
            epochs=epochs, seed=42 + f,
        )
        oof[va_mask] = va_p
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


def _cross_rel_feats(df, raw_scores, prefix):
    group_codes, _ = pd.factorize(df["search_id"], sort=False)
    return _slate_relative(raw_scores, group_codes.astype(np.int64), prefix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["nlp_features", "setrank", "setrank_temporal", "all"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--setrank-epochs", type=int, default=10)
    args = parser.parse_args()

    if args.step in ("nlp_features", "all"):
        str_cols = ["search_id", "item_id", "query", "title"]
        train_df = pd.read_csv(DATA_DIR / "train.csv.gz", usecols=[*str_cols, "day", "pctr", "category", "target"],
                               dtype={c: "string" for c in str_cols}, keep_default_na=False)
        test_df = pd.read_csv(DATA_DIR / "test.csv.gz", usecols=[*str_cols, "day", "pctr", "category"],
                              dtype={c: "string" for c in str_cols}, keep_default_na=False)
        folds_df = pd.read_csv(CACHE_DIR / "folds.csv", dtype={"search_id": "string"})

        lsa_train, lsa_test = compute_lsa_features(train_df, test_df)
        bienc_train, bienc_test, _ = compute_biencoder_features(train_df, test_df, epochs=4)

        days = train_df["day"].to_numpy()
        temp_tr_mask = np.isin(days, (0, 1, 2))
        temp_va_mask = days == 4
        cross_oof, cross_test, cross_tmp_tr, cross_tmp_va = run_oof_cross_ranker(
            train_df, folds_df, test_df, temp_tr_mask, temp_va_mask, epochs=args.epochs
        )
        cross_train = _cross_rel_feats(train_df, cross_oof, "nn_cross_score")
        cross_test_feats = _cross_rel_feats(test_df, cross_test, "nn_cross_score")
        cross_tmp_tr_feats = _cross_rel_feats(train_df.loc[temp_tr_mask], cross_tmp_tr, "nn_cross_score")
        cross_tmp_va_feats = _cross_rel_feats(train_df.loc[temp_va_mask], cross_tmp_va, "nn_cross_score")

        train_feats = {**lsa_train, **bienc_train, **cross_train}
        test_feats = {**lsa_test, **bienc_test, **cross_test_feats}
        np.savez(CACHE_DIR / "feat_neural_train.npz", **train_feats)
        np.savez(CACHE_DIR / "feat_neural_test.npz", **test_feats)
        np.savez(CACHE_DIR / "feat_neural_temp_tr.npz", **cross_tmp_tr_feats)
        np.savez(CACHE_DIR / "feat_neural_temp_va.npz", **cross_tmp_va_feats)
        np.save(CACHE_DIR / "oof_cross_nn.npy", cross_oof.astype(np.float32))
        np.save(CACHE_DIR / "test_cross_nn.npy", cross_test.astype(np.float32))
        np.save(CACHE_DIR / "temporal_cross_nn.npy", cross_tmp_va.astype(np.float32))
        print(f"Saved neural NLP features: {len(train_feats)} columns -> feat_neural_{{train,test}}.npz")

    if args.step in ("setrank", "all"):
        meta = np.load(CACHE_DIR / "setrank_meta.npz", allow_pickle=False)
        X_train = np.load(CACHE_DIR / "setrank_X_train.npy", mmap_mode="r")
        X_test = np.load(CACHE_DIR / "setrank_X_test.npy", mmap_mode="r")
        oof_setrank, test_setrank, _ = run_setrank_cv(
            X_train, meta["y_train"], meta["sids_train"], meta["folds_train"],
            X_test, meta["sids_test"],
            epochs=args.setrank_epochs,
        )
        np.save(CACHE_DIR / "oof_setrank.npy", oof_setrank.astype(np.float32))
        np.save(CACHE_DIR / "test_setrank.npy", test_setrank.astype(np.float32))
        print("Saved cache/oof_setrank.npy and cache/test_setrank.npy")

    if args.step == "setrank_temporal":
        meta = np.load(CACHE_DIR / "setrank_temp_meta.npz", allow_pickle=False)
        X_tr_t = np.load(CACHE_DIR / "setrank_X_temp_tr.npy", mmap_mode="r")
        X_va_t = np.load(CACHE_DIR / "setrank_X_temp_va.npy", mmap_mode="r")
        (temp_setrank,) = _train_setrank_split(
            X_tr_t, meta["y_tr"], meta["sids_tr"],
            [X_va_t], [meta["sids_va"]],
            epochs=args.setrank_epochs, seed=101,
        )
        np.save(CACHE_DIR / "temporal_setrank.npy", temp_setrank.astype(np.float32))
        print("Saved cache/temporal_setrank.npy")


if __name__ == "__main__":
    main()
