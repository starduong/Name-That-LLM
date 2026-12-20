"""Khoảng tin cậy 95% bằng bootstrap theo prompt (1.000 lần) + kiểm định bootstrap ghép cặp."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import balanced_acc_fast
from src.labels import LABEL2ID


def _prompt_index(groups):
    codes, uniq = pd.factorize(np.asarray(groups))
    members = [np.flatnonzero(codes == g) for g in range(len(uniq))]
    return members


def bootstrap_ba(y_true, proba, groups, n_boot: int = 1000, seed: int = 42) -> dict:
    y = np.array([LABEL2ID[c] for c in y_true])
    pred = proba.argmax(1)
    members = _prompt_index(groups)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in pick])
        vals[b] = balanced_acc_fast(y[idx], pred[idx])
    return {
        "ba": balanced_acc_fast(y, pred),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "boot_sd": float(vals.std()),
    }


def paired_bootstrap(y_true, proba_a, proba_b, groups, n_boot: int = 1000, seed: int = 42) -> dict:
    """H0: BA(a) <= BA(b). p = tỉ lệ mẫu bootstrap mà chênh lệch <= 0 (một phía)."""
    y = np.array([LABEL2ID[c] for c in y_true])
    pa, pb = proba_a.argmax(1), proba_b.argmax(1)
    members = _prompt_index(groups)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in pick])
        diffs[b] = balanced_acc_fast(y[idx], pa[idx]) - balanced_acc_fast(y[idx], pb[idx])
    return {
        "diff": balanced_acc_fast(y, pa) - balanced_acc_fast(y, pb),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value": float((diffs <= 0).mean()),
    }
