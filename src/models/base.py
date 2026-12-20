"""Giao diện chung cho mọi mô hình."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import textops
from src.labels import LABEL2ID, LABELS, N_CLASSES

TRANSFORMS = {
    None: None,
    "lowercase": textops.lowercase,
    "nfkc_fold": textops.nfkc_fold,
    "nfkc_lower": textops.nfkc_lower,
    "ascii_punct": textops.ascii_punct,
    "strip_punct": textops.strip_punct,
    "shuffle_words": textops.shuffle_words(),
}


class SkipModel(Exception):
    """Mô hình không chạy được trong môi trường hiện tại (vd. cần GPU)."""


class BaseModel:
    name = "base"

    def __init__(self, text_transform: str | None = None, first_n_words: int | None = None, **params):
        self.params = params
        self.text_transform = text_transform
        self.first_n_words = first_n_words

    # ------------------------------------------------------------------ helpers
    def texts(self, df: pd.DataFrame) -> list[str]:
        t = df["text"].tolist()
        if self.first_n_words:
            t = textops.apply(t, textops.first_n_words(self.first_n_words))
        fn = TRANSFORMS[self.text_transform]
        return textops.apply(t, fn) if fn else t

    @staticmethod
    def y(df: pd.DataFrame) -> np.ndarray:
        return df["model"].map(LABEL2ID).to_numpy()

    @staticmethod
    def w(df: pd.DataFrame) -> np.ndarray:
        return df["weight"].to_numpy(dtype=float) if "weight" in df else np.ones(len(df))

    @staticmethod
    def full_proba(p: np.ndarray, classes: np.ndarray) -> np.ndarray:
        """Đưa xác suất của các lớp đã thấy về đúng 18 cột theo LABELS."""
        out = np.full((p.shape[0], N_CLASSES), 1e-9)
        out[:, classes] = p
        return out / out.sum(1, keepdims=True)

    # ------------------------------------------------------------------ API
    def fit(self, train_df: pd.DataFrame, valid_df: pd.DataFrame | None = None):
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:  # (n, 18), cột theo LABELS
        raise NotImplementedError

    def n_params(self) -> int:
        return 0

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: str | Path):
        return joblib.load(path)


def group_splits(df: pd.DataFrame, n_splits: int = 3, seed: int = 42) -> list:
    """Chia nội bộ THEO PROMPT (cho hiệu chỉnh xác suất). Chia ngẫu nhiên theo dòng sẽ khiến
    cùng một prompt nằm ở cả hai phía -> bộ hiệu chỉnh học sai (rò rỉ chủ đề ngược)."""
    from sklearn.model_selection import GroupKFold

    groups = df["prompt_id"].astype(str).to_numpy() if "prompt_id" in df else np.arange(len(df))
    try:
        gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    except TypeError:  # sklearn < 1.6: GroupKFold chưa có shuffle -> xáo nhóm thủ công
        rng = np.random.default_rng(seed)
        uniq = np.unique(groups)
        perm = dict(zip(uniq, rng.permutation(len(uniq))))
        groups = np.array([perm[g] for g in groups])
        gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(np.zeros(len(df)), groups=groups))


def softmax(z: np.ndarray, axis: int = 1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


__all__ = ["LABELS", "BaseModel", "SkipModel", "softmax"]
