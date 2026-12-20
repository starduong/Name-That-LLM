"""18 nhãn cố định, ánh xạ mô hình -> hãng, và bảng alias để chuẩn hoá tên lạ."""
from __future__ import annotations

import re

import numpy as np

FAMILY_MODELS: dict[str, list[str]] = {
    "OpenAI": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "Google": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "Anthropic": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "Qwen": ["qwen3.8-max"],
    "ZAI": ["glm-5.3", "glm-5.3-flash"],
    "Moonshot": ["kimi-k3"],
}

# Thứ tự cột của mọi ma trận xác suất (n, 18). Sắp theo hãng để heatmap đọc được theo khối.
LABELS: list[str] = [m for fam in FAMILY_MODELS.values() for m in fam]
LABELS_ARR = np.array(LABELS)
FAMILIES: list[str] = list(FAMILY_MODELS)
FAMILY_MAP: dict[str, str] = {m: fam for fam, ms in FAMILY_MODELS.items() for m in ms}
LABEL2ID: dict[str, int] = {m: i for i, m in enumerate(LABELS)}
N_CLASSES = len(LABELS)

# Alias viết tay cho các tên thường gặp trong dữ liệu cộng đồng.
_MANUAL_ALIASES = {
    "claude opus 4.6": "claude-opus-4-6",
    "claude-opus-4.6": "claude-opus-4-6",
    "claude opus 4.8": "claude-opus-4-8",
    "claude-opus-4.8": "claude-opus-4-8",
    "claude opus 5": "claude-opus-5",
    "claude sonnet 5": "claude-sonnet-5",
    "claude fable 5": "claude-fable-5",
    "gemini 3.1 pro": "gemini-3.1-pro-preview",
    "gemini-3.1-pro": "gemini-3.1-pro-preview",
    "gemini 3.1 pro preview": "gemini-3.1-pro-preview",
    "gemini 3.6 flash": "gemini-3.6-flash",
    "gemini 3.7 flash": "gemini-3.7-flash",
    "gemini 3.8 flash": "gemini-3.8-flash",
    "glm 5.3": "glm-5.3",
    "glm-5.3-air": None,
    "glm 5.3 flash": "glm-5.3-flash",
    "kimi k3": "kimi-k3",
    "qwen 3.8 max": "qwen3.8-max",
    "qwen3.8 max": "qwen3.8-max",
    "qwen-3.8-max": "qwen3.8-max",
    "gpt 5.5": "gpt-5.5",
    "gpt-5.6 luna": "gpt-5.6-luna",
    "gpt-5.6 sol": "gpt-5.6-sol",
    "gpt-5.6 terra": "gpt-5.6-terra",
    "gpt 6 astra": "gpt-6-astra",
}


def _key(name: str) -> str:
    s = name.strip().lower()
    s = s.split("/")[-1]  # bỏ tiền tố nhà cung cấp, vd "anthropic/claude-opus-5"
    s = re.sub(r"[\s_]+", "-", s)
    return s


ALIASES: dict[str, str | None] = {_key(k): v for k, v in _MANUAL_ALIASES.items()}
ALIASES.update({_key(m): m for m in LABELS})


def normalize_label(name) -> str | None:
    """Trả về một trong 18 nhãn, hoặc None nếu không nhận ra."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    k = _key(str(name))
    if k in ALIASES:
        return ALIASES[k]
    # thử dạng có dấu chấm <-> gạch (claude-opus-4.6 -> claude-opus-4-6)
    k2 = k.replace(".", "-")
    for m in LABELS:
        if m.replace(".", "-") == k2:
            return m
    return None


def family_of(labels) -> np.ndarray:
    return np.array([FAMILY_MAP[m] for m in labels])
