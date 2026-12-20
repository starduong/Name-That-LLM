import numpy as np

from src.data import splits
from src.models.base import group_splits


def test_official_splits_are_grouped_by_prompt(grouped_df, tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "SPLITS", tmp_path)  # không ghi đè data/splits thật
    test_prompts, folds = splits.make_official_splits(grouped_df, n_test_prompts=4, n_folds=4, seed=42)
    assert len(test_prompts) == 4
    dev = folds[folds.fold >= 0]
    assert not set(dev.prompt_id) & set(test_prompts)
    assert dev.groupby("prompt_id").fold.nunique().max() == 1  # một prompt chỉ ở một fold
    assert (dev.groupby("fold").model.nunique() == 18).all()  # mỗi fold đủ 18 lớp
    assert (tmp_path / "folds.csv").exists() and (tmp_path / "test_prompts.txt").exists()


def test_group_splits_never_share_prompts(grouped_df):
    for tr, va in group_splits(grouped_df, n_splits=3):
        assert not set(grouped_df.prompt_id.iloc[tr]) & set(grouped_df.prompt_id.iloc[va])
        assert len(np.intersect1d(tr, va)) == 0
