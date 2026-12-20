"""Bước 5: khử trùng lặp 3 tầng — trùng chính xác, trùng sau chuẩn hoá, gần trùng (MinHash LSH).

MinHash được cài đặt vector hoá bằng numpy (băm shingle 5 từ bằng crc32, 64 hàm hoán vị
dạng (a*x+b) mod (2^31-1)), nhanh hơn nhiều so với tạo từng đối tượng datasketch.MinHash
cho ~500k đoạn. Ngưỡng LSH với 8 band x 8 hàng ≈ (1/8)^(1/8) ≈ 0.77, sau đó xác nhận
bằng Jaccard ước lượng >= 0.8.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

_MERSENNE = np.uint64((1 << 31) - 1)
_NONWORD = re.compile(r"\W+")


def norm_for_hash(s: str) -> str:
    """Chuẩn hoá CHỈ để so sánh trùng lặp; không bao giờ sửa cột text."""
    return _NONWORD.sub(" ", unicodedata.normalize("NFKC", s).lower()).strip()


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


class UnionFind:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, x: int) -> int:
        p = self.p
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb

    def roots(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))])


def _perm_params(num_perm: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, (1 << 31) - 1, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, (1 << 31) - 1, size=num_perm, dtype=np.uint64)
    return a, b


def _signatures_chunk(args) -> np.ndarray:
    texts, k, num_perm = args
    a, b = _perm_params(num_perm)
    out = np.empty((len(texts), num_perm), dtype=np.uint32)
    for i, t in enumerate(texts):
        w = norm_for_hash(t).split()
        if len(w) < k:
            sh = [" ".join(w)]
        else:
            sh = [" ".join(w[j : j + k]) for j in range(len(w) - k + 1)]
        x = np.fromiter((zlib.crc32(s.encode()) & 0x7FFFFFFF for s in set(sh)), dtype=np.uint64)
        out[i] = ((a[:, None] * x[None, :] + b[:, None]) % _MERSENNE).min(axis=1)
    return out


def minhash_signatures(texts: list[str], k: int = 5, num_perm: int = 64, n_jobs: int = 8) -> np.ndarray:
    chunks = [texts[i : i + 5000] for i in range(0, len(texts), 5000)]
    if n_jobs <= 1 or len(chunks) == 1:
        parts = [_signatures_chunk((c, k, num_perm)) for c in chunks]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            parts = list(ex.map(_signatures_chunk, [(c, k, num_perm) for c in chunks]))
    return np.vstack(parts)


def lsh_pairs(sig: np.ndarray, bands: int, jaccard: float, max_bucket_pairs: int = 50) -> list[tuple[int, int]]:
    """Cặp ứng viên từ LSH, đã xác nhận bằng Jaccard ước lượng."""
    _, p = sig.shape
    r = p // bands
    pairs = set()
    for bi in range(bands):
        band = np.ascontiguousarray(sig[:, bi * r : (bi + 1) * r])
        keys = pd.util.hash_pandas_object(pd.DataFrame(band), index=False).to_numpy()
        order = np.argsort(keys, kind="stable")
        ks = keys[order]
        bounds = np.flatnonzero(np.diff(ks)) + 1
        for grp in np.split(order, bounds):
            if len(grp) < 2:
                continue
            if len(grp) <= max_bucket_pairs:
                for i in range(len(grp)):
                    for j in range(i + 1, len(grp)):
                        pairs.add((int(grp[i]), int(grp[j])))
            else:  # bucket rất lớn: so với phần tử đầu (tránh bùng nổ O(n^2))
                for j in grp[1:]:
                    pairs.add((int(grp[0]), int(j)))
    if not pairs:
        return []
    arr = np.array(sorted(pairs))
    est = (sig[arr[:, 0]] == sig[arr[:, 1]]).mean(axis=1)
    return [tuple(x) for x in arr[est >= jaccard]]


SOURCE_PRIORITY = {"official": 0, "corpus": 1, "open_pool": 2, "instyle": 3}


def dedup(df: pd.DataFrame, cfg: dict, n_jobs: int = 8) -> dict:
    """Gán dup_cluster, đánh dấu keep/drop_reason cho các dòng đang keep. Sửa df tại chỗ.

    Quy tắc giữ: trong mỗi cụm, ưu tiên official, rồi nguồn có prompt gốc.
    Cụm có nhiều nhãn khác nhau -> loại cả cụm (label_conflict), trừ dòng official.
    """
    from src.data.clean import mark_drop

    idx = np.flatnonzero(df["keep"].to_numpy())
    sub = df.iloc[idx]
    texts = sub["text"].tolist()
    h_exact = np.array([md5(t) for t in texts])
    h_norm = np.array([md5(norm_for_hash(t)) for t in texts])
    df["h_exact"] = None
    df["h_norm"] = None
    df.iloc[idx, df.columns.get_loc("h_exact")] = h_exact
    df.iloc[idx, df.columns.get_loc("h_norm")] = h_norm

    uf = UnionFind(len(idx))
    stats = {}
    for name, h in (("exact", h_exact), ("norm", h_norm)):
        codes = pd.factorize(h)[0]
        first = {}
        n_links = 0
        for i, c in enumerate(codes):
            if c in first:
                uf.union(first[c], i)
                n_links += 1
            else:
                first[c] = i
        stats[f"links_{name}"] = n_links

    sig = minhash_signatures(texts, k=cfg["shingle_words"], num_perm=cfg["num_perm"], n_jobs=n_jobs)
    near = lsh_pairs(sig, cfg["bands"], cfg["jaccard"])
    for a, b in near:
        uf.union(a, b)
    stats["links_minhash"] = len(near)

    roots = uf.roots()
    df["dup_cluster"] = -1
    df.iloc[idx, df.columns.get_loc("dup_cluster")] = roots

    c = df.iloc[idx][["dup_cluster", "model", "source", "prompt_text"]].copy()
    c["row"] = idx
    sizes = c.groupby("dup_cluster")["row"].transform("size")
    multi = c[sizes > 1]
    n_lab = multi.groupby("dup_cluster")["model"].transform("nunique")
    has_off = multi.groupby("dup_cluster")["source"].transform(lambda s: (s == "official").any())

    # 1) Cụm mâu thuẫn nhãn
    conflict = multi[n_lab > 1]
    conflict_rows = conflict[conflict.source != "official"]["row"].to_numpy()
    mask = np.zeros(len(df), bool)
    mask[conflict_rows] = True
    stats["label_conflict_rows"] = mark_drop(df, mask, "label_conflict")
    stats["label_conflict_clusters"] = int(conflict["dup_cluster"].nunique())
    conflict_tbl = (
        conflict.groupby("dup_cluster")
        .agg(
            n=("row", "size"),
            models=("model", lambda s: ", ".join(sorted(set(s)))),
            sources=("source", lambda s: ", ".join(sorted(set(s)))),
        )
        .sort_values("n", ascending=False)
        .reset_index()
    )

    # 2) Cụm cùng nhãn: giữ 1 dòng tốt nhất (official -> có prompt -> theo nguồn)
    same = multi[(n_lab == 1)].copy()
    same["prio"] = same.source.map(SOURCE_PRIORITY).fillna(9) * 2 + same.prompt_text.isna().astype(int)
    same = same.sort_values(["dup_cluster", "prio", "row"])
    is_first = ~same.duplicated("dup_cluster")
    keep_official = same.source == "official"
    drop_rows = same[~is_first & ~keep_official]["row"].to_numpy()
    mask = np.zeros(len(df), bool)
    mask[drop_rows] = True
    stats["duplicate_rows"] = mark_drop(df, mask, "duplicate")
    stats["clusters_with_official"] = int(multi[has_off.astype(bool)]["dup_cluster"].nunique())
    return {"stats": stats, "conflicts": conflict_tbl}
