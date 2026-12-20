"""Giai đoạn 2: ba tập đánh giá cố định + cân bằng pool (bước 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.config import SPLITS


def make_official_splits(official: pd.DataFrame, n_test_prompts: int, n_folds: int, seed: int = 42):
    """Khoá test theo prompt + StratifiedGroupKFold 5 fold trên phần dev."""
    off = official.reset_index(drop=True)
    n_prompts = off.prompt_id.nunique()
    gss = GroupShuffleSplit(n_splits=1, test_size=n_test_prompts / n_prompts, random_state=seed)
    dev_idx, test_idx = next(gss.split(off, groups=off.prompt_id))
    test_prompts = sorted(off.prompt_id.iloc[test_idx].unique())
    dev = off.iloc[dev_idx].copy()
    dev["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, va) in enumerate(sgkf.split(dev, dev.model, groups=dev.prompt_id)):
        dev.iloc[va, dev.columns.get_loc("fold")] = f
    folds = pd.concat([dev[["uid", "prompt_id", "model", "fold"]],
                       off.iloc[test_idx][["uid", "prompt_id", "model"]].assign(fold=-1)])
    SPLITS.mkdir(parents=True, exist_ok=True)
    (SPLITS / "test_prompts.txt").write_text("\n".join(test_prompts) + "\n", encoding="utf-8")
    folds.to_csv(SPLITS / "folds.csv", index=False)
    return test_prompts, folds


def assign_pool_splits(pool: pd.DataFrame, test_prompts: list[str], cfg_splits: dict,
                       link_sim: float, seed: int = 42) -> pd.DataFrame:
    """split ∈ {train, ood, ood_unused, excluded_test_topic}; pool_rank để cân bằng theo prompt."""
    rng = np.random.default_rng(seed)
    pool = pool.copy()
    pool["split"] = "train"
    # Pool có chủ đề gần một prompt của Test-Official -> không bao giờ train (giữ test khoá kín).
    near_test = pool.off_link.isin(test_prompts) & (pool.off_sim >= link_sim)
    pool.loc[near_test, "split"] = "excluded_test_topic"

    # Test-OOD: giữ lại hẳn một số cụm chủ đề (prompt_id) không liên quan official.
    cand = pool[(pool.split == "train") & (pool.off_sim < link_sim)]
    nmod = cand.groupby("prompt_id").model.nunique()
    eligible = np.sort(nmod[nmod >= 3].index.to_numpy())
    n_ood = int(len(nmod) * cfg_splits["ood_prompt_frac"])
    ood_prompts = set(rng.choice(eligible, size=min(n_ood, len(eligible)), replace=False))
    in_ood = pool.prompt_id.isin(ood_prompts)
    pool.loc[in_ood, "split"] = "ood_unused"
    # chỉ lấy các đoạn thật sự xa chủ đề official làm Test-OOD; phần còn lại của cụm không dùng
    ood = pool[in_ood & (pool.off_sim < link_sim)].sample(frac=1.0, random_state=seed)
    ood = ood.groupby("model", group_keys=False).head(cfg_splits["ood_max_per_model"])
    pool.loc[ood.index, "split"] = "ood"

    # Bước 8: thứ hạng round-robin theo prompt trong mỗi mô hình -> lấy N đầu tiên = phân tầng theo prompt.
    tr = pool[pool.split == "train"].sample(frac=1.0, random_state=seed)
    tr["_r"] = tr.groupby(["model", "prompt_id"]).cumcount()
    tr["_u"] = rng.random(len(tr))
    tr = tr.sort_values(["model", "_r", "_u"])
    tr["pool_rank"] = tr.groupby("model").cumcount()
    pool["pool_rank"] = -1
    pool.loc[tr.index, "pool_rank"] = tr["pool_rank"]
    return pool
