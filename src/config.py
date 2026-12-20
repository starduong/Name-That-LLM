"""Đường dẫn dự án và nạp cấu hình yaml."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42


def load_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def data_config() -> dict:
    return load_yaml(CONFIGS / "data.yaml")


def model_config(name: str) -> dict:
    cfg = load_yaml(CONFIGS / "models" / f"{name}.yaml")
    cfg.setdefault("name", name)
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


for _d in (PROCESSED, SPLITS, ARTIFACTS / "oof", ARTIFACTS / "test", ARTIFACTS / "ood", ARTIFACTS / "cache", FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
