"""Bước 7: lọc rò rỉ so với dữ liệu chính thức (tập đánh giá)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.data.clean import mark_drop


def max_cos_official(df: pd.DataFrame, seed: int = 42, fit_sample: int = 120_000,
                     chunk: int = 20_000) -> np.ndarray:
    """TF-IDF (1,2)-gram; với mỗi dòng, cosine lớn nhất với một đoạn official.

    Vectorizer fit trên official + một mẫu dữ liệu ngoài (fit trên toàn bộ ~500k đoạn với
    bigram tốn quá nhiều RAM; IDF ước lượng từ mẫu 120k là đủ ổn định)."""
    off_mask = (df.source == "official").to_numpy()
    ext_idx = np.flatnonzero(~off_mask & df.keep.to_numpy())
    rng = np.random.default_rng(seed)
    samp = rng.choice(ext_idx, size=min(fit_sample, len(ext_idx)), replace=False)
    fit_text = pd.concat([df.text[off_mask], df.text.iloc[samp]])
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english",
                          max_features=500_000, dtype=np.float32).fit(fit_text)
    O = normalize(vec.transform(df.text[off_mask]))
    out = np.full(len(df), np.nan, dtype=np.float32)
    for s in range(0, len(ext_idx), chunk):
        ii = ext_idx[s:s + chunk]
        S = normalize(vec.transform(df.text.iloc[ii])) @ O.T
        out[ii] = S.max(axis=1).toarray().ravel()
    return out


def apply_leakage_filters(df: pd.DataFrame, cfg: dict, official_is_real: bool,
                          proxy_prompt_ids: set[str] | None = None) -> dict:
    stats = {}
    df["max_cos_official"] = max_cos_official(df)
    ext = (df.source != "official").to_numpy()
    stats["near_official"] = mark_drop(df, ext & (df.max_cos_official >= cfg["max_cos_official"]).to_numpy(),
                                       "near_official")
    # Prompt trùng/gần trùng prompt official.
    if official_is_real and "flag_near_train_prompt" in df:
        flag = df["flag_near_train_prompt"].fillna(False).astype(bool).to_numpy()
        stats["near_official_prompt"] = mark_drop(df, ext & flag, "near_official_prompt")
    if proxy_prompt_ids:
        # Với official_proxy: mọi đoạn ngoài có cùng prompt (hash nội dung prompt) với prompt proxy.
        stats["near_official_prompt"] = mark_drop(df, ext & df.prompt_id.isin(proxy_prompt_ids).to_numpy(),
                                                  "near_official_prompt")
    return stats
