"""Temperature scaling: p_T = softmax(log p / T), T chọn trên OOF bằng tối thiểu NLL."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from src.labels import LABEL2ID
from src.models.base import softmax


def apply_temperature(proba: np.ndarray, T: float) -> np.ndarray:
    return softmax(np.log(np.clip(proba, 1e-12, 1)) / T)


def nll(proba: np.ndarray, y_idx: np.ndarray) -> float:
    return float(-np.log(np.clip(proba[np.arange(len(y_idx)), y_idx], 1e-12, 1)).mean())


def fit_temperature(proba: np.ndarray, y_true) -> float:
    y = np.array([LABEL2ID[c] for c in y_true])
    r = minimize_scalar(lambda lt: nll(apply_temperature(proba, np.exp(lt)), y), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))
