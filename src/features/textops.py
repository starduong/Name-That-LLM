"""Biến đổi văn bản dùng cho ablation (E1, E5, E6, E7) và kiểm tra độ bền (6.4)."""
from __future__ import annotations

import re
import unicodedata
import zlib

import numpy as np

_PUNCT_FOLD = str.maketrans({"—": "-", "–": "-", "‘": "'", "’": "'", "“": '"',
                             "”": '"', "…": "..."})


def lowercase(t: str) -> str:
    return t.lower()


def nfkc_fold(t: str) -> str:
    """NFKC + đưa dấu câu kiểu chữ (em-dash, nháy cong, …) về ASCII."""
    return unicodedata.normalize("NFKC", t).translate(_PUNCT_FOLD)


def nfkc_lower(t: str) -> str:
    return nfkc_fold(t).lower()


def ascii_punct(t: str) -> str:
    """Kiểm tra độ bền: em-dash -> gạch nối, nháy cong -> nháy thẳng."""
    return t.translate(_PUNCT_FOLD)


_P = re.compile(r"[^\w\s]")


def strip_punct(t: str) -> str:
    return re.sub(r"\s+", " ", _P.sub(" ", t)).strip()


def first_n_words(n: int):
    def f(t: str) -> str:
        return " ".join(t.split()[:n])

    f.__name__ = f"first_{n}_words"
    return f


def shuffle_words(seed: int = 42):
    def f(t: str) -> str:
        w = t.split()
        rng = np.random.default_rng(zlib.crc32(t.encode()) ^ seed)
        rng.shuffle(w)
        return " ".join(w)

    return f


def apply(texts, fn):
    return [fn(t) for t in texts]
