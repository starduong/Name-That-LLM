"""Bộ metric (mục 3.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score)

from src.labels import FAMILY_MAP, LABELS, LABELS_ARR


def expected_calibration_error(y_true, proba, classes=LABELS_ARR, n_bins: int = 15) -> float:
    y_idx = pd.Index(classes).get_indexer(np.asarray(y_true))
    conf = proba.max(1)
    correct = (proba.argmax(1) == y_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_curve(y_true, proba, classes=LABELS_ARR, n_bins: int = 15) -> pd.DataFrame:
    y_idx = pd.Index(classes).get_indexer(np.asarray(y_true))
    conf = proba.max(1)
    correct = (proba.argmax(1) == y_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append({"bin_mid": (lo + hi) / 2, "conf": conf[m].mean(), "acc": correct[m].mean(), "n": int(m.sum())})
    return pd.DataFrame(rows)


def evaluate(y_true, proba, classes=LABELS_ARR, family_map=FAMILY_MAP) -> dict:
    y_true = np.asarray(y_true)
    classes = np.asarray(classes)
    proba = np.clip(proba, 1e-12, 1)
    proba = proba / proba.sum(1, keepdims=True)
    y_pred = classes[proba.argmax(1)]
    # Cột của proba theo thứ tự `classes` (sắp theo hãng, KHÔNG theo bảng chữ cái) nên log loss và
    # top-k được tính trực tiếp bằng chỉ số thay vì sklearn (sklearn giả định nhãn đã sắp xếp).
    y_idx = pd.Index(classes).get_indexer(y_true)
    p_true = proba[np.arange(len(y_idx)), y_idx]
    top3 = np.argsort(-proba, axis=1)[:, :3]
    fam_t = np.array([family_map[c] for c in y_true])
    fam_p = np.array([family_map[c] for c in y_pred])
    same_fam = fam_t == fam_p
    return {
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),  # metric chính
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0),
        "log_loss": float(-np.log(p_true).mean()),
        "top3_acc": float((top3 == y_idx[:, None]).any(1).mean()),
        "family_acc": balanced_accuracy_score(fam_t, fam_p),
        "within_family_acc": float((y_true[same_fam] == y_pred[same_fam]).mean()) if same_fam.any() else np.nan,
        "ece": expected_calibration_error(y_true, proba, classes),
        "n": len(y_true),
    }


def per_class_recall(y_true, proba, classes=LABELS_ARR) -> pd.Series:
    y_pred = np.asarray(classes)[proba.argmax(1)]
    r = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    return pd.Series(r, index=classes, name="recall")


def confusion_df(y_true, proba, classes=LABELS_ARR, normalize: str | None = "true") -> pd.DataFrame:
    y_pred = np.asarray(classes)[proba.argmax(1)]
    cm = confusion_matrix(y_true, y_pred, labels=classes, normalize=normalize)
    return pd.DataFrame(cm, index=classes, columns=classes)


def balanced_acc_fast(y_idx: np.ndarray, pred_idx: np.ndarray, n_classes: int = len(LABELS)) -> float:
    """BA nhanh trên chỉ số nguyên (dùng trong bootstrap)."""
    tot = np.bincount(y_idx, minlength=n_classes)
    hit = np.bincount(y_idx[y_idx == pred_idx], minlength=n_classes)
    m = tot > 0
    return float((hit[m] / tot[m]).mean())
