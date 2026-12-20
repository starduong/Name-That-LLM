"""Bước 6: gán prompt_id.

- official: id nhóm prompt gốc.
- Có prompt gốc: prompt_id = hash(prompt_text đã chuẩn hoá).
- Không có prompt: gom cụm theo NỘI DUNG. Đơn vị gom là nhóm gốc của nguồn (native_group),
  biểu diễn bằng centroid TF-IDF từ nội dung (bỏ stop word). Agglomerative clustering
  (average linkage, cosine distance, ngưỡng ~0.6–0.7) được chạy trong từng thành phần liên
  thông của đồ thị láng giềng (để mở rộng được tới hàng chục nghìn đơn vị).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, completeness_score, homogeneity_score
from sklearn.preprocessing import normalize

from src.data.dedup import md5, norm_for_hash


def content_vectorizer(max_features: int = 100_000) -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        lowercase=True,
        min_df=3,
        max_df=0.3,
        max_features=max_features,
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        dtype=np.float32,
    )


def prompt_hash(prompt_text: str) -> str:
    return "pt_" + md5(norm_for_hash(prompt_text))[:12]


def group_centroids(X: sp.csr_matrix, groups: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    codes, uniq = pd.factorize(groups)
    G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    C = normalize(G @ X)
    return C.tocsr(), np.asarray(uniq)


class UnitProjector:
    """TF-IDF nội dung -> TruncatedSVD (256 chiều) -> chuẩn hoá L2.

    Cosine trên không gian SVD xấp xỉ cosine TF-IDF nhưng cho phép nhân ma trận dày bằng BLAS
    (đa luồng): nhanh hơn nhiều so với tích hai ma trận thưa cho ~165k đơn vị."""

    def __init__(self, vec: TfidfVectorizer, X_fit: sp.csr_matrix, dim: int = 256, seed: int = 42):
        from sklearn.decomposition import TruncatedSVD

        self.vec = vec
        self.svd = TruncatedSVD(n_components=dim, random_state=seed, algorithm="randomized", n_iter=4).fit(X_fit)

    def transform_matrix(self, X: sp.csr_matrix) -> np.ndarray:
        return normalize(self.svd.transform(X)).astype(np.float32)

    def transform_text(self, texts) -> np.ndarray:
        return self.transform_matrix(self.vec.transform(texts))


def cluster_units(
    E: np.ndarray, threshold: float, chunk: int = 1000, max_comp: int = 4000, top_k: int = 30, seed: int = 42
) -> np.ndarray:
    """Agglomerative (average linkage, cosine distance <= threshold) cho các hàng của E (dày, đã chuẩn hoá L2).

    1) đồ thị top-k láng giềng có cosine >= 1 - threshold; 2) thành phần liên thông; 3) agglomerative
    trong từng thành phần (thành phần quá lớn được chia trước bằng k-means)."""
    n = E.shape[0]
    sim_min = 1.0 - threshold
    rows, cols = [], []
    k = min(top_k, n - 1)
    for s in range(0, n, chunk):
        S = E[s : s + chunk] @ E.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -1  # bỏ chính nó
        if k <= 0:
            continue
        nn = np.argpartition(-S, k - 1, axis=1)[:, :k]
        sv = np.take_along_axis(S, nn, axis=1)
        r, j = np.nonzero(sv >= sim_min)
        rows.append(r + s)
        cols.append(nn[r, j])
    r = np.concatenate(rows) if rows else np.array([], int)
    c = np.concatenate(cols) if cols else np.array([], int)
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, comp = connected_components(A, directed=False)

    labels = np.full(n, -1, dtype=np.int64)
    next_id = 0
    for cid in np.unique(comp):
        members = np.flatnonzero(comp == cid)
        if len(members) == 1:
            labels[members] = next_id
            next_id += 1
            continue
        parts = [members]
        if len(members) > max_comp:  # thành phần quá lớn (chuỗi nối) -> chia trước bằng k-means
            kk = int(np.ceil(len(members) / (max_comp / 2)))
            km = MiniBatchKMeans(n_clusters=kk, random_state=seed, n_init=3, batch_size=4096)
            sub = km.fit_predict(E[members])
            parts = [members[sub == j] for j in range(kk) if (sub == j).any()]
        for m in parts:
            if len(m) == 1:
                labels[m] = next_id
                next_id += 1
                continue
            D = 1.0 - E[m] @ E[m].T
            np.clip(D, 0, 2, out=D)
            np.fill_diagonal(D, 0)
            ag = AgglomerativeClustering(
                n_clusters=None, metric="precomputed", linkage="average", distance_threshold=threshold
            )
            lab = ag.fit_predict(D.astype(np.float64))
            labels[m] = lab + next_id
            next_id += lab.max() + 1
    return labels


def tune_threshold(
    df_with_prompt: pd.DataFrame, proj: UnitProjector, thresholds: list[float], n_sample: int, seed: int = 42
) -> pd.DataFrame:
    """Kiểm tra ngưỡng trên nguồn có prompt thật: mỗi đoạn là 1 đơn vị, so cụm với prompt hash."""
    g = df_with_prompt.groupby("prompt_id")
    # lấy theo nhóm để mỗi prompt có nhiều đoạn
    pids = df_with_prompt["prompt_id"].drop_duplicates().sample(frac=1.0, random_state=seed)
    sizes = g.size().reindex(pids).fillna(0).cumsum()
    chosen = sizes[sizes <= n_sample].index
    sub = df_with_prompt[df_with_prompt.prompt_id.isin(chosen)]
    E = proj.transform_text(sub["text"])
    out = []
    for t in thresholds:
        lab = cluster_units(E, t)
        out.append(
            {
                "threshold": t,
                "n_rows": len(sub),
                "n_true_prompts": sub.prompt_id.nunique(),
                "n_clusters": len(np.unique(lab)),
                "ari": adjusted_rand_score(sub.prompt_id, lab),
                "homogeneity": homogeneity_score(sub.prompt_id, lab),
                "completeness": completeness_score(sub.prompt_id, lab),
            }
        )
    return pd.DataFrame(out)


def assign_prompt_ids(df: pd.DataFrame, cfg: dict, seed: int = 42) -> dict:
    """Gán df['prompt_id'] cho mọi dòng keep. Trả về thông tin (bảng tinh chỉnh ngưỡng...)."""
    keep = df["keep"].to_numpy()
    df["prompt_id"] = None
    off = keep & (df.source == "official").to_numpy()
    df.loc[off, "prompt_id"] = df.loc[off, "native_group"]
    has_pt = keep & ~off & df["prompt_text"].notna().to_numpy()
    df.loc[has_pt, "prompt_id"] = df.loc[has_pt, "prompt_text"].map(prompt_hash)

    vec = content_vectorizer()
    fit_idx = np.flatnonzero(keep)
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(fit_idx, size=min(150_000, len(fit_idx)), replace=False)
    X_fit = vec.fit_transform(df["text"].iloc[fit_idx])
    proj = UnitProjector(vec, X_fit, dim=cfg.get("svd_dim", 256), seed=seed)

    tune = tune_threshold(df[has_pt], proj, cfg["tune_thresholds"], cfg["tune_sample"], seed)
    best = float(tune.sort_values("ari", ascending=False).iloc[0]["threshold"])
    threshold = best if cfg.get("auto_tune", True) else cfg["distance_threshold"]

    no_pt = keep & ~off & ~has_pt
    # Nhóm gốc quá lớn (vd. id nhóm giữ chỗ) không phải một prompt thật -> tách thành từng dòng.
    sizes = df.loc[no_pt, "native_group"].map(df.loc[no_pt, "native_group"].value_counts())
    too_big = sizes > cfg.get("max_unit_rows", 150)
    df.loc[sizes.index[too_big], "native_group"] = "row_" + df.loc[sizes.index[too_big], "uid"]
    sub = df[no_pt]
    X = vec.transform(sub["text"])
    C, units = group_centroids(X, sub["native_group"].to_numpy())
    lab = cluster_units(proj.transform_matrix(C), threshold)
    unit2cluster = dict(zip(units, [f"cl_{x:06d}" for x in lab]))
    df.loc[no_pt, "prompt_id"] = sub["native_group"].map(unit2cluster).to_numpy()
    return {
        "tune": tune,
        "threshold": threshold,
        "n_units": len(units),
        "n_clusters": len(np.unique(lab)),
        "vectorizer": vec,
    }


def link_to_official(df: pd.DataFrame, vec: TfidfVectorizer, chunk: int = 50_000) -> None:
    """Với mỗi đoạn ngoài: prompt official gần nhất về chủ đề (centroid nội dung) và độ giống."""
    off = df[(df.source == "official") & df.keep]
    Xo = vec.transform(off["text"])
    Co, opids = group_centroids(Xo, off["prompt_id"].to_numpy())
    idx = np.flatnonzero(df.keep.to_numpy() & (df.source != "official").to_numpy())
    link = np.empty(len(idx), dtype=object)
    sim = np.zeros(len(idx), dtype=np.float32)
    for s in range(0, len(idx), chunk):
        X = normalize(vec.transform(df["text"].iloc[idx[s : s + chunk]]))
        S = (X @ Co.T).toarray()
        j = S.argmax(1)
        link[s : s + chunk] = opids[j]
        sim[s : s + chunk] = S[np.arange(len(j)), j]
    df["off_link"] = None
    df["off_sim"] = np.nan
    df.iloc[idx, df.columns.get_loc("off_link")] = link
    df.iloc[idx, df.columns.get_loc("off_sim")] = sim
