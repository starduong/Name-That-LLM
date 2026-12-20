"""Chế độ nhóm (chỉ để nghiên cứu, E9): mỗi mô hình trả lời đúng một lần cho mỗi prompt
-> gán nhãn trong từng prompt bằng thuật toán Hungarian (cực đại tổng log-prob).

KHÔNG phản ánh khả năng nhận diện văn phong; báo cáo tách riêng."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def hungarian_predict(proba: np.ndarray, groups) -> np.ndarray:
    groups = np.asarray(groups)
    logp = np.log(np.clip(proba, 1e-12, 1))
    pred = proba.argmax(1).copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) > proba.shape[1]:
            continue  # nhóm có nhiều đoạn hơn số lớp: giả định không thoả, giữ argmax
        r, c = linear_sum_assignment(-logp[idx])
        pred[idx[r]] = c
    return pred


def hungarian_proba(proba: np.ndarray, groups) -> np.ndarray:
    """One-hot của phép gán Hungarian (để dùng chung hàm evaluate)."""
    pred = hungarian_predict(proba, groups)
    out = np.full_like(proba, 1e-6)
    out[np.arange(len(pred)), pred] = 1.0
    return out / out.sum(1, keepdims=True)
