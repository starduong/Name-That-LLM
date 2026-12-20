"""Hàm phân tích cho notebook 02_eda (phần A–H). Notebook chỉ gọi hàm và vẽ hình.

Quy ước: EDA chỉ dùng phần DEV của official + pool, KHÔNG nhìn Test-Official.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import ks_2samp, spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import MDS
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize

from src.features.stylometry import FUNCTION_WORDS, split_sentences, stylometric_features
from src.labels import FAMILY_MAP, FAMILY_MODELS, LABELS


# ============================================================== A. Tổng quan
def counts_model_source(off: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    d = pd.concat([off.assign(source="official"), pool])
    return d.groupby(["model", "source"]).size().unstack(fill_value=0).reindex(LABELS)


def prompt_stats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("source").agg(n_rows=("uid", "size"), n_prompts=("prompt_id", "nunique"))
    per = df.groupby(["source", "prompt_id"]).size().groupby("source")
    g["rows_per_prompt_mean"] = per.mean()
    g["rows_per_prompt_median"] = per.median()
    g["models_per_prompt_mean"] = df.groupby(["source", "prompt_id"]).model.nunique().groupby("source").mean()
    return g


# ============================================================== B. Độ lệch giữa các nguồn
def adversarial_validation(a_text, b_text, seed: int = 42) -> dict:
    """Phân biệt a (official) với b (pool) bằng char TF-IDF + LR. AUC ~0.5 = giống nhau."""
    X_text = list(a_text) + list(b_text)
    y = np.r_[np.ones(len(a_text)), np.zeros(len(b_text))]
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=200_000
    )
    X = vec.fit_transform(X_text)
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        clf = LogisticRegression(C=4, max_iter=1000, class_weight="balanced").fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    clf = LogisticRegression(C=4, max_iter=1000, class_weight="balanced").fit(X, y)
    names = vec.get_feature_names_out()
    order = np.argsort(clf.coef_[0])
    return {
        "auc": roc_auc_score(y, oof),
        "oof": oof,
        "y": y,
        "top_official": [names[i] for i in order[::-1][:25]],
        "top_pool": [names[i] for i in order[:25]],
    }


def ks_by_model(style_a: pd.DataFrame, style_b: pd.DataFrame, labels_a, labels_b, features: list[str]) -> pd.DataFrame:
    rows = []
    la, lb = np.asarray(labels_a), np.asarray(labels_b)
    for m in LABELS:
        A, B = style_a[la == m], style_b[lb == m]
        if len(A) < 5 or len(B) < 5:
            continue
        for f in features:
            s, p = ks_2samp(A[f], B[f])
            rows.append({"model": m, "feature": f, "ks": s, "p": p})
    return pd.DataFrame(rows)


def reading_samples(df: pd.DataFrame, n: int = 5, seed: int = 42) -> pd.DataFrame:
    return df.groupby(["model", "source"], group_keys=False).apply(
        lambda g: g.sample(min(n, len(g)), random_state=seed)
    )[["model", "source", "uid", "text"]]


# ============================================================== C. Dấu vân tay văn phong
def style_by_model(style: pd.DataFrame, labels) -> pd.DataFrame:
    return style.groupby(np.asarray(labels)).mean().reindex(LABELS)


def zscore_cols(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean()) / df.std().replace(0, 1)


def mutual_info_table(style: pd.DataFrame, labels, seed: int = 42) -> pd.DataFrame:
    """MI của từng đặc trưng với: nhãn, hãng, và nhãn trong nội bộ hãng (trung bình có trọng số)."""
    y = np.asarray(labels)
    fam = np.array([FAMILY_MAP[m] for m in y])
    X = style.to_numpy()
    mi_label = mutual_info_classif(X, y, random_state=seed)
    mi_fam = mutual_info_classif(X, fam, random_state=seed)
    within = np.zeros(X.shape[1])
    total = 0
    for f, ms in FAMILY_MODELS.items():
        if len(ms) < 2:
            continue
        m = fam == f
        within += mutual_info_classif(X[m], y[m], random_state=seed) * m.sum()
        total += m.sum()
    t = pd.DataFrame(
        {"mi_label": mi_label, "mi_family": mi_fam, "mi_within_family": within / total}, index=style.columns
    )
    t["separates"] = np.where(t.mi_within_family > t.mi_family * 0.5, "anh em", "hãng")
    return t.sort_values("mi_label", ascending=False)


# ============================================================== D. Từ vựng đặc trưng
TOKEN = r"(?u)\b\w[\w']*\b|[^\w\s]"


def log_odds_dirichlet(
    texts, labels, prompt_ids, min_prompts: int = 10, ngram=(1, 2), alpha0: float = 1000.0, top: int = 20
) -> pd.DataFrame:
    """Weighted log-odds với prior Dirichlet (Monroe et al., 2008): mỗi mô hình vs 17 mô hình còn lại.
    Chỉ giữ từ/cụm xuất hiện ở >= min_prompts prompt (loại từ do chủ đề)."""
    cv = CountVectorizer(token_pattern=TOKEN, lowercase=True, ngram_range=ngram, min_df=5)
    X = cv.fit_transform(texts).tocsr()
    vocab = cv.get_feature_names_out()
    # số prompt chứa term
    P = pd.get_dummies(pd.Series(prompt_ids)).to_numpy(dtype=np.float32).T  # (n_prompt, n_doc)
    present = (X > 0).astype(np.float32)
    n_prompts = np.asarray(((P @ present) > 0).sum(0)).ravel()
    keep = n_prompts >= min_prompts
    X = X[:, keep]
    vocab = vocab[keep]
    y = np.asarray(labels)
    tot = np.asarray(X.sum(0)).ravel().astype(float)
    alpha = alpha0 * tot / tot.sum()
    a0 = alpha.sum()
    rows = []
    for m in LABELS:
        mi = y == m
        yi = np.asarray(X[mi].sum(0)).ravel().astype(float)
        yj = tot - yi
        ni, nj = yi.sum(), yj.sum()
        d = np.log((yi + alpha) / (ni + a0 - yi - alpha)) - np.log((yj + alpha) / (nj + a0 - yj - alpha))
        z = d / np.sqrt(1.0 / (yi + alpha) + 1.0 / (yj + alpha))
        for j in np.argsort(-z)[:top]:
            rows.append({"model": m, "term": vocab[j], "z": z[j], "count": int(yi[j])})
    return pd.DataFrame(rows)


def function_word_rates(texts, labels) -> pd.DataFrame:
    cv = CountVectorizer(vocabulary=sorted(set(FUNCTION_WORDS)), lowercase=True, token_pattern=r"(?u)\b\w+\b")
    X = cv.transform(texts).toarray().astype(float)
    nw = np.array([max(len(t.split()), 1) for t in texts])
    rates = pd.DataFrame(X / nw[:, None] * 1000, columns=cv.get_feature_names_out())
    return rates.groupby(np.asarray(labels)).mean().reindex(LABELS)


def function_word_split_half(df: pd.DataFrame, n_rep: int = 20, seed: int = 42) -> pd.DataFrame:
    """Sau khi trừ trung bình hãng, chênh lệch hư từ giữa các mô hình cùng hãng có ổn định
    khi chia đôi tập prompt không? Trả về tương quan giữa hai nửa theo từng hãng."""
    rng = np.random.default_rng(seed)
    prompts = df.prompt_id.unique()
    out = []
    for r in range(n_rep):
        half = set(rng.choice(prompts, len(prompts) // 2, replace=False))
        m = df.prompt_id.isin(half).to_numpy()
        A = function_word_rates(df.text[m].tolist(), df.model[m])
        B = function_word_rates(df.text[~m].tolist(), df.model[~m])
        for f, ms in FAMILY_MODELS.items():
            if len(ms) < 2:
                continue
            a = A.loc[ms] - A.loc[ms].mean()
            b = B.loc[ms] - B.loc[ms].mean()
            out.append({"rep": r, "family": f, "spearman": spearmanr(a.to_numpy().ravel(), b.to_numpy().ravel())[0]})
    return pd.DataFrame(out).groupby("family").spearman.agg(["mean", "std"])


SIGNATURE_PATTERNS = {
    "It's not X — it's Y": r"\b(?:it|this|that)['’]?s not\b[^.]{0,60}?(?:—|;|,)\s*(?:it|this|that)['’]?s\b",
    "not just ... but": r"\bnot (?:just|only|merely)\b[^.]{0,60}\bbut\b",
    "Here's": r"\b[Hh]ere['’]s\b",
    "Imagine": r"^(?:Imagine|Picture)\b",
    "Ultimately/In short (cuối)": r"(?:Ultimately|In short|In the end|In essence)[^.]*[.!?]\s*$",
    "delve": r"\bdelv(?:e|es|ing)\b",
    "tapestry": r"\btapestr(?:y|ies)\b",
    "testament to": r"\btestament to\b",
    "a reminder that": r"\breminder that\b",
    "quiet/quietly": r"\bquiet(?:ly)?\b",
    "Think of": r"\bThink of\b",
    "colon list": r":\s+[a-z][^.]{0,40},",
}


def signature_phrases(texts, labels) -> pd.DataFrame:
    s = pd.Series(list(texts))
    y = np.asarray(labels)
    out = {}
    for name, pat in SIGNATURE_PATTERNS.items():
        hit = s.str.contains(pat, regex=True, flags=re.M).to_numpy()
        out[name] = pd.Series(hit).groupby(y).mean() * 100
    return pd.DataFrame(out).reindex(LABELS)


# ============================================================== E. Vị trí trong đoạn
def thirds(text: str) -> tuple[str, str, str]:
    s = split_sentences(text)
    n = len(s)
    if n < 3:
        w = text.split()
        k = max(len(w) // 3, 1)
        return " ".join(w[:k]), " ".join(w[k : 2 * k]), " ".join(w[2 * k :])
    a, b = n // 3, 2 * n // 3
    return " ".join(s[:a]), " ".join(s[a:b]), " ".join(s[b:])


def style_by_position(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    parts = [thirds(t) for t in df.text]
    rows = []
    for i, pos in enumerate(["đầu", "giữa", "cuối"]):
        st = stylometric_features([p[i] for p in parts])[features]
        st["model"] = df.model.to_numpy()
        st["position"] = pos
        rows.append(st)
    return pd.concat(rows).groupby(["position", "model"]).mean()


def cv_char_lr(texts, labels, groups, seed: int = 42, C: float = 10.0) -> tuple[float, np.ndarray]:
    from sklearn.metrics import balanced_accuracy_score

    texts, y, g = np.asarray(texts, dtype=object), np.asarray(labels), np.asarray(groups)
    pred = np.empty(len(y), dtype=object)
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(texts, y, g):
        vec = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=2, max_features=300_000
        )
        clf = LogisticRegression(C=C, max_iter=300, class_weight="balanced")
        clf.fit(vec.fit_transform(texts[tr]), y[tr])
        pred[va] = clf.predict(vec.transform(texts[va]))
    return balanced_accuracy_score(y, pred), pred


def position_classifiers(df: pd.DataFrame) -> pd.DataFrame:
    first = [split_sentences(t)[0] for t in df.text]
    last = [split_sentences(t)[-1] for t in df.text]
    rows = []
    for name, tx in (("câu đầu", first), ("câu cuối", last), ("toàn đoạn", df.text.tolist())):
        ba, _ = cv_char_lr(tx, df.model, df.prompt_id)
        rows.append({"input": name, "balanced_acc": ba, "mean_words": np.mean([len(t.split()) for t in tx])})
    return pd.DataFrame(rows)


# ============================================================== F. Bản đồ quan hệ giữa các mô hình
def centroid_distance(X, labels, metric: str = "cosine") -> pd.DataFrame:
    y = np.asarray(labels)
    C = np.vstack([np.asarray(X[y == m].mean(0)).ravel() for m in LABELS])
    D = squareform(pdist(C, metric=metric))
    return pd.DataFrame(D, index=LABELS, columns=LABELS)


def char_tfidf_matrix(texts):
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=200_000
    )
    return normalize(vec.fit_transform(texts))


def mantel(D1: pd.DataFrame, D2: pd.DataFrame, n_perm: int = 999, seed: int = 42) -> dict:
    a = squareform(D1.to_numpy(), checks=False)
    b = squareform(D2.to_numpy(), checks=False)
    r = spearmanr(a, b)[0]
    rng = np.random.default_rng(seed)
    n = D1.shape[0]
    cnt = 0
    M2 = D2.to_numpy()
    for _ in range(n_perm):
        p = rng.permutation(n)
        if spearmanr(a, squareform(M2[p][:, p], checks=False))[0] >= r:
            cnt += 1
    return {"spearman_r": r, "p_value": (cnt + 1) / (n_perm + 1)}


def mds_2d(D: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    try:
        mds = MDS(n_components=2, metric="precomputed", random_state=seed, n_init=4)  # sklearn >= 1.8
        xy = mds.fit_transform(D.to_numpy())
    except (TypeError, ValueError):
        mds = MDS(n_components=2, dissimilarity="precomputed", random_state=seed, n_init=4)
        xy = mds.fit_transform(D.to_numpy())
    return pd.DataFrame(xy, index=D.index, columns=["x", "y"]).assign(family=[FAMILY_MAP[m] for m in D.index])


def linkage_matrix(D: pd.DataFrame):
    return linkage(squareform(D.to_numpy(), checks=False), method="average")


EXPECTED_HARD_CLUSTERS = [
    {"glm-5.3", "glm-5.3-flash", "claude-fable-5"},
    {"gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"},
    {"gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "kimi-k3"},
]


# ============================================================== G. Độ khó nội tại
def learning_curve(df: pd.DataFrame, sizes=(20, 50, 100, 150), seed: int = 42) -> pd.DataFrame:
    """BA (CV theo prompt) khi giới hạn số đoạn train mỗi lớp (chỉ official dev)."""
    from sklearn.metrics import balanced_accuracy_score

    rows = []
    y = df.model.to_numpy()
    for n in sizes:
        preds = np.empty(len(df), dtype=object)
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, df.prompt_id):
            trd = df.iloc[tr]
            trd = trd.groupby("model", group_keys=False).apply(
                lambda g, n=n: g.sample(min(n, len(g)), random_state=seed)
            )
            vec = TfidfVectorizer(
                analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=2, max_features=300_000
            )
            clf = LogisticRegression(C=10, max_iter=300, class_weight="balanced")
            clf.fit(vec.fit_transform(trd.text), trd.model)
            preds[va] = clf.predict(vec.transform(df.text.iloc[va]))
        actual = int(min(n, df.groupby("model").size().min() * 0.8))
        rows.append({"n_per_class": n, "n_per_class_actual": actual, "balanced_acc": balanced_accuracy_score(y, preds)})
    return pd.DataFrame(rows)


LENGTH_BINS = [40, 80, 120, 180, 251]


def ba_by_length(df: pd.DataFrame, pred) -> pd.DataFrame:
    from sklearn.metrics import balanced_accuracy_score

    b = pd.cut(df.n_words, LENGTH_BINS, right=False)
    rows = []
    for k, idx in df.groupby(b, observed=True).groups.items():
        m = df.index.get_indexer(idx)
        rows.append(
            {
                "length_bin": str(k),
                "n": len(m),
                "balanced_acc": balanced_accuracy_score(df.model.iloc[m], np.asarray(pred)[m]),
            }
        )
    return pd.DataFrame(rows)
