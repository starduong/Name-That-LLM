from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS, PROCESSED, SPLITS


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_pred(kind: str, name: str, proba: np.ndarray, uids) -> None:
    """kind in {oof, test, ood}. Lưu xác suất (n,18) + uid tương ứng."""
    d = ARTIFACTS / kind
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{name}.npy", proba.astype(np.float32))
    pd.Series(list(uids), name="uid").to_csv(d / f"{name}.uids.csv", index=False)


def load_pred(kind: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    d = ARTIFACTS / kind
    proba = np.load(d / f"{name}.npy")
    uids = pd.read_csv(d / f"{name}.uids.csv")["uid"].to_numpy()
    return proba, uids


def has_pred(kind: str, name: str) -> bool:
    return (ARTIFACTS / kind / f"{name}.npy").exists()


def load_processed(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


def load_dev_test_ood_pool():
    """Trả về (dev, test, ood, pool). dev có cột `fold`; test là Test-Official khoá kín."""
    off = load_processed("official")
    folds = pd.read_csv(SPLITS / "folds.csv")
    test_prompts = set(Path(SPLITS / "test_prompts.txt").read_text(encoding="utf-8").split())
    off = off.merge(folds[["uid", "fold"]], on="uid", how="left")
    test = off[off.prompt_id.isin(test_prompts)].reset_index(drop=True)
    dev = off[~off.prompt_id.isin(test_prompts)].reset_index(drop=True)
    dev["fold"] = dev["fold"].astype(int)
    pool = load_processed("pool")
    ood = pool[pool.split == "ood"].reset_index(drop=True)
    pool = pool[pool.split == "train"].reset_index(drop=True)
    return dev, test, ood, pool


def record_failure(name: str, err: str | None) -> None:
    """artifacts/failures/<tên>.txt tồn tại <=> lần chạy gần nhất của mô hình/thí nghiệm đó bị lỗi."""
    f = ARTIFACTS / "failures" / f"{name}.txt"
    if err is None:
        f.unlink(missing_ok=True)
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(err, encoding="utf-8")
