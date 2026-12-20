"""Đặc trưng văn phong (EDA phần C, mô hình T1). Chuẩn hoá theo 100 từ hoặc 100 ký tự."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

FUNCTION_WORDS = (
    "a an the of in on at to for from by with about as into through over under between among "
    "and or but nor so yet because although though while whereas if unless whether "
    "which that this these those it its they them their there here what who whom whose where when how why "
    "is are was were be been being have has had do does did can could will would shall should may might must "
    "not no very more most much many such just also only even still often rather quite "
    "i we you he she me us my our your his her one each every some any all both either neither"
).split()

CONCLUSION_RE = r"^(?:Ultimately|In short|In the end|Overall|In essence|In sum|Ultimately,|Together|Taken together|In many ways|Above all|At its core|Thus|In conclusion)\b"

# (tên, regex, chuẩn hoá theo: 'w' = 100 từ, 'c' = 100 ký tự)
_COUNT_FEATURES = [
    ("em_dash", "—", "w"),
    ("em_dash_spaced", " — ", "w"),
    ("en_dash", "–", "w"),
    ("hyphen", r"(?<=\w)-(?=\w)", "w"),
    ("double_hyphen", r"--", "w"),
    ("curly_single", "[‘’]", "w"),
    ("curly_double", "[“”]", "w"),
    ("straight_single", "'", "w"),
    ("straight_double", '"', "w"),
    ("colon", ":", "w"),
    ("semicolon", ";", "w"),
    ("exclam", "!", "w"),
    ("question", r"\?", "w"),
    ("ellipsis_char", "…", "w"),
    ("three_dots", r"\.\.\.", "w"),
    ("paren", r"\(", "w"),
    ("comma", ",", "w"),
    ("md_bold", r"\*\*", "w"),
    ("md_heading", r"(?m)^#+\s", "w"),
    ("bullet", r"(?m)^\s*(?:[-*•]|\d+[.)])\s", "w"),
    ("newline", r"\n", "w"),
    ("digit", r"\d", "c"),
    ("non_ascii", r"[^\x00-\x7f]", "c"),
    ("upper", r"[A-Z]", "c"),
    ("contraction", r"\b\w+[’'](?:s|t|re|ve|ll|d|m)\b", "w"),
    ("first_person", r"\b(?:I|we|We|our|Our|us)\b", "w"),
    ("second_person", r"\b(?:you|You|your|Your)\b", "w"),
    (
        "not_x_but_y",
        r"\b(?:not|isn['’]t|wasn['’]t|aren['’]t)\b[^.;:!?]{1,40}?(?:—|,|;)\s*(?:but|it['’]s|they['’]re|it is)\b",
        "w",
    ),
    ("heres", r"\b[Hh]ere['’]s\b", "w"),
]

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'“‘(A-Z0-9])")
_WORD = re.compile(r"[A-Za-zÀ-ɏ']+")


def split_sentences(text: str) -> list[str]:
    s = [x for x in _SENT_SPLIT.split(text.strip()) if x]
    return s or [text]


def mattr(words: list[str], window: int = 50) -> float:
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)
    from collections import Counter

    c = Counter(words[:window])
    total = len(c)
    for i in range(window, len(words)):
        c[words[i]] += 1
        old = words[i - window]
        c[old] -= 1
        if c[old] == 0:
            del c[old]
        total += len(c)
    return total / (len(words) - window + 1)


def _per_doc(text: str) -> dict:
    sents = split_sentences(text)
    sl = np.array([len(s.split()) for s in sents], dtype=float)
    words = _WORD.findall(text)
    wl = np.array([len(w) for w in words], dtype=float) if words else np.array([0.0])
    lw = [w.lower() for w in words]
    first = lw[0] if lw else ""
    last_sent = sents[-1]
    return {
        "n_sent": len(sents),
        "sent_len_mean": sl.mean(),
        "sent_len_std": sl.std(),
        "sent_len_max": sl.max(),
        "question_sent_ratio": np.mean([s.rstrip().endswith("?") for s in sents]),
        "comma_per_sent": text.count(",") / len(sents),
        "word_len_mean": wl.mean(),
        "long_word_ratio": float((wl >= 10).mean()),
        "mattr": mattr(lw),
        "func_word_ratio": np.mean([w in _FW for w in lw]) if lw else 0.0,
        "opens_the": float(first == "the"),
        "opens_in": float(first == "in"),
        "opens_imagine": float(first in ("imagine", "picture")),
        "opens_question": float(sents[0].rstrip().endswith("?")),
        "conclusion_marker": float(bool(re.match(CONCLUSION_RE, last_sent.strip()))),
    }


_FW = set(FUNCTION_WORDS)


def stylometric_features(texts) -> pd.DataFrame:
    s = pd.Series(list(texts), dtype="object").astype(str)
    n_words = s.str.split().str.len().clip(lower=1).astype(float)
    n_chars = s.str.len().clip(lower=1).astype(float)
    out = {"log_n_words": np.log(n_words)}
    for name, pat, norm in _COUNT_FEATURES:
        cnt = s.str.count(pat).astype(float)
        out[name] = cnt / (n_words if norm == "w" else n_chars) * 100.0
    out["has_em_dash"] = (s.str.contains("—")).astype(float)
    out["has_curly"] = (s.str.contains("[‘’“”]")).astype(float)
    out["curly_apos_share"] = s.str.count("’") / (s.str.count("’") + s.str.count("'")).replace(0, np.nan)
    df = pd.DataFrame(out)
    df["curly_apos_share"] = df["curly_apos_share"].fillna(-1.0)
    doc = pd.DataFrame([_per_doc(t) for t in s])
    return pd.concat([df.reset_index(drop=True), doc], axis=1).astype(np.float32)


FEATURE_GROUPS = {
    "Dấu gạch": ["em_dash", "em_dash_spaced", "en_dash", "hyphen", "double_hyphen", "has_em_dash"],
    "Dấu nháy": ["curly_single", "curly_double", "straight_single", "straight_double", "has_curly", "curly_apos_share"],
    "Dấu câu": [
        "colon",
        "semicolon",
        "exclam",
        "question",
        "ellipsis_char",
        "three_dots",
        "paren",
        "comma",
        "comma_per_sent",
    ],
    "Định dạng": ["md_bold", "md_heading", "bullet", "newline", "digit", "non_ascii", "upper"],
    "Câu": ["n_sent", "sent_len_mean", "sent_len_std", "sent_len_max", "question_sent_ratio"],
    "Từ": [
        "log_n_words",
        "word_len_mean",
        "long_word_ratio",
        "mattr",
        "func_word_ratio",
        "contraction",
        "first_person",
        "second_person",
    ],
    "Mở và kết": [
        "opens_the",
        "opens_in",
        "opens_imagine",
        "opens_question",
        "conclusion_marker",
        "not_x_but_y",
        "heres",
    ],
}
