"""Bước 2–4: chuẩn hoá nhãn, giữ nguyên văn bản (chỉ strip), lọc độ dài."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.labels import FAMILY_MAP, normalize_label


def word_count(s: pd.Series) -> pd.Series:
    return s.str.split().str.len().fillna(0).astype(int)


def mark_drop(df: pd.DataFrame, mask, reason: str) -> int:
    """Đánh dấu keep=False cho các dòng còn đang keep và thoả mask. Trả về số dòng bị loại."""
    m = np.asarray(mask) & df["keep"].to_numpy()
    df.loc[m, "keep"] = False
    df.loc[m, "drop_reason"] = reason
    return int(m.sum())


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    labels = df["model_raw"].map(normalize_label)
    df["model"] = labels
    df["family"] = labels.map(FAMILY_MAP)
    mark_drop(df, labels.isna(), "unknown_label")
    return df


def keep_text_raw(df: pd.DataFrame) -> pd.DataFrame:
    """KHÔNG lowercase, KHÔNG NFKC, KHÔNG đổi nháy/gạch. Chỉ strip() hai đầu."""
    df["text"] = df["text"].astype(str).str.strip()
    mark_drop(df, df["text"].str.len() == 0, "empty")
    df["n_words"] = word_count(df["text"])
    df["n_chars"] = df["text"].str.len()
    return df


def length_filter(df: pd.DataFrame, min_words: int, max_words: int) -> int:
    bad = (df["n_words"] < min_words) | (df["n_words"] > max_words)
    return mark_drop(df, bad, "length")
