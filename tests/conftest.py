"""Dữ liệu tổng hợp dùng chung: mỗi prompt có đúng 1 đoạn của mỗi mô hình (giống cấu trúc official)."""

import numpy as np
import pandas as pd
import pytest

from src.labels import LABELS


@pytest.fixture
def grouped_df():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(20):
        for i, m in enumerate(LABELS):
            # mỗi lớp có một "dấu hiệu" riêng (token m{i}) + từ chủ đề chung của prompt
            words = [f"topic{p}"] * 3 + [f"m{i}"] * 2 + list(rng.choice(["alpha", "beta", "gamma", "delta"], 20))
            rows.append({"uid": f"u{p}_{i}", "text": " ".join(words) + " — end.", "model": m, "prompt_id": f"p{p}"})
    return pd.DataFrame(rows)
