"""Tải trước các mô hình Hugging Face cần dùng (một lần, có thử lại) để các tiến trình train chạy offline.

Chỉ tải tệp cần cho PyTorch: cấu hình, tokenizer, một bộ trọng số (safetensors nếu có, không thì pytorch_model.bin),
cấu hình sentence-transformers (modules.json, 1_Pooling/...). Bỏ tf_model.h5, rust_model.ot, onnx/, openvino/,
bản generator của DeBERTa... (vd. e5-large-v2: 6,2 GB -> 1,3 GB).
"""

from __future__ import annotations

import time

import pandas as pd

from src.config import model_config

SKIP_SUFFIX = (".h5", ".ot", ".msgpack", ".onnx", ".md", ".gitattributes", ".pdf", ".png", ".jpg")
SKIP_NAMES = {"LICENSE", "NOTICE", "handler.py", "train_script.py", "sample_finetune.py"}
PARAPHRASER = "microsoft/Phi-3.5-mini-instruct"  # = src.eval.robustness.HF_PARAPHRASER
EDA_EMBED = "sentence-transformers/all-MiniLM-L6-v2"


def repo_files(repo: str) -> list[str]:
    """Danh sách tệp cần tải của một repo."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo)
    root = [f for f in files if "/" not in f]
    keep = [f for f in files if f.split("/")[0] in ("1_Pooling", "2_Dense", "2_Normalize", "3_Dense")]
    has_st = any(f.endswith(".safetensors") for f in root)
    for f in root:
        if f.endswith(SKIP_SUFFIX) or f in SKIP_NAMES or "generator" in f:
            continue
        if f.endswith(".bin") and (has_st or not f.startswith("pytorch_model")):
            continue
        keep.append(f)
    return sorted(set(keep))


def prefetch(repos: list[str], retries: int = 4) -> pd.DataFrame:
    from huggingface_hub import snapshot_download

    rows = []
    for r in dict.fromkeys(repos):
        t0, err = time.time(), None
        for k in range(retries):
            try:
                files = repo_files(r)
                path = snapshot_download(r, allow_patterns=files, max_workers=8)
                break
            except Exception as e:  # noqa: BLE001 — mạng chập chờn / giới hạn tốc độ: chờ rồi thử lại
                err = f"{type(e).__name__}: {e}"
                print(f"[prefetch] {r}: lần {k + 1} lỗi ({err[:150]}) — thử lại sau {20 * (k + 1)}s")
                time.sleep(20 * (k + 1))
        else:
            raise RuntimeError(f"Không tải được {r}: {err}")
        from pathlib import Path

        size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 2**30
        rows.append({"repo": r, "n_files": len(files), "GB": round(size, 2), "seconds": round(time.time() - t0, 1)})
        print(f"[prefetch] {r}: {len(files)} tệp, {size:.2f} GB, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def repos_for(models: list[str], eda: bool = True, paraphrase: bool = True) -> list[str]:
    """Các repo HF cần cho danh sách mô hình (theo configs/models/*.yaml) + EDA (MiniLM) + paraphrase (Phi-3.5)."""
    out = []
    for n in models:
        cfg = model_config(n)
        if cfg["class"] in ("deberta", "lora", "embed"):
            out.append(cfg["params"]["model_name"])
    if eda:
        out.append(EDA_EMBED)
    if paraphrase:
        out.append(PARAPHRASER)
    return list(dict.fromkeys(out))
