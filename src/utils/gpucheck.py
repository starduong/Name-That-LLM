"""Kiểm tra nhanh mọi mô hình GPU trước khi train dài (python -m src.cli gpucheck [tên ...]).

Với mỗi mô hình: dựng đúng cấu hình thật (fp16, LoRA, gradient checkpointing...), train vài bước trên dữ liệu
rất nhỏ, dự đoán, lưu -> nạp lại -> dự đoán lại, đo thời gian mỗi bước và ước lượng thời gian train đầy đủ
(5 fold + 1 lần fit toàn phần). Mô hình nào lỗi sẽ được báo ngay (thoát mã 1), thay vì sau nhiều giờ.
"""

from __future__ import annotations

import copy
import math
import shutil
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS, data_config, model_config
from src.models.registry import build_model
from src.train import exclude_pool_for_prompts, make_train, select_pool
from src.utils.io import load_dev_test_ood_pool


def _n_unique_texts(cfg, dev, test, ood, pool) -> int:
    return len(dev) + len(test) + len(ood) + len(select_pool(pool, cfg.get("pool_n", 0)))


def _fold0_train(cfg, dev, pool):
    link_sim = data_config()["grouping"]["official_link_sim"]
    pool_sel = select_pool(pool, cfg.get("pool_n", 0))
    va = dev[dev.fold == 0]
    return make_train(dev[dev.fold != 0], exclude_pool_for_prompts(pool_sel, set(va.prompt_id), link_sim), cfg)


def check_hf(name, cfg, tiny, va, full_tr, steps=8):
    from src.models.hf_classifier import HFClassifier

    c = copy.deepcopy(cfg)
    c["params"]["max_steps"] = steps
    m = build_model(c)
    t0 = time.time()
    m.fit(tiny)
    fit_s = time.time() - t0
    st = np.diff(m.step_times[-(steps // 2 + 1) :]) if len(m.step_times) > 2 else np.array([np.nan])
    sec_step = float(np.median(st))
    p = m.predict_proba(va)
    assert p.shape == (len(va), 18) and np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-3), "proba lỗi"
    d = tempfile.mkdtemp()
    try:
        m.save(d)
        m2 = HFClassifier.load_dir(d)
        p2 = m2.predict_proba(va)
        assert np.abs(p - p2).max() < 0.05, f"nạp lại lệch {np.abs(p - p2).max():.3f}"
        del m2
    finally:
        shutil.rmtree(d, ignore_errors=True)
    # ước lượng: số bước tối ưu cho 1 lần fit đầy đủ (theo fold 0) x 6 lần fit
    pr = cfg["params"]
    bs, acc = pr.get("batch_size", 8), pr.get("grad_accum", 1)
    if pr.get("stages"):
        n_steps = sum(
            math.ceil(len(full_tr[full_tr.source.isin(s["sources"])]) * s.get("epochs", 1) / (bs * acc))
            for s in pr["stages"]
        )
    else:
        n_steps = math.ceil(len(full_tr) * pr.get("epochs", 2) / (bs * acc))
    del m
    return {
        "fit_s": fit_s,
        "sec_per_step": sec_step,
        "steps_per_fit": n_steps,
        "est_hours": sec_step * n_steps * 6 / 3600 * 1.1,
    }  # +10% cho dự đoán


def check_embed(name, cfg, tiny, va, n_texts):
    from src.models.embed import EmbeddingCache

    c = copy.deepcopy(cfg)
    pr = c["params"]
    cache = EmbeddingCache(pr["model_name"])
    cache.store, cache.path = {}, Path(tempfile.mkdtemp()) / "speed.npz"  # cache tạm, không bẩn cache thật
    texts = [f"{t} [{i}]" for i, t in enumerate(tiny.text.tolist()[:256])]  # chuỗi mới -> đo tốc độ thật
    cache.encode(
        texts[:16],
        prefix=pr.get("prefix", ""),
        batch_size=pr.get("batch_size", 32),
        max_seq_length=pr.get("max_seq_length", 256),
    )  # khởi động
    t0 = time.time()
    cache.encode(
        texts[16:],
        prefix=pr.get("prefix", ""),
        batch_size=pr.get("batch_size", 32),
        max_seq_length=pr.get("max_seq_length", 256),
    )
    per_text = (time.time() - t0) / max(1, len(texts) - 16)
    m = build_model(c).fit(tiny)
    p = m.predict_proba(va)
    assert p.shape == (len(va), 18) and np.isfinite(p).all(), "proba lỗi"
    return {
        "fit_s": np.nan,
        "sec_per_step": per_text,
        "steps_per_fit": n_texts,
        "est_hours": per_text * n_texts / 3600 * 1.2,
    }  # embedding được cache -> mã hoá một lần


def gpu_check(names: list[str]) -> pd.DataFrame:
    import os

    import torch

    assert torch.cuda.is_available() or os.environ.get("NTL_ALLOW_CPU_CHECK") == "1", "Không có CUDA"
    cuda = torch.cuda.is_available()
    dev, test, ood, pool = load_dev_test_ood_pool()
    tiny_dev = dev.groupby("model").head(3)
    tiny_pool = pool.groupby("model").head(3)
    tiny = make_train(tiny_dev, tiny_pool, {})
    va = dev.groupby("model").tail(1).reset_index(drop=True)
    rows, failed = [], []
    for n in names:
        cfg = model_config(n)
        t0 = time.time()
        print(f"\n===== gpucheck {n} ({cfg['params'].get('model_name')})", flush=True)
        try:
            if cfg["class"] in ("deberta", "lora"):
                r = check_hf(n, cfg, tiny, va, _fold0_train(cfg, dev, pool))
            else:
                r = check_embed(n, cfg, tiny, va, _n_unique_texts(cfg, dev, test, ood, pool))
            r.update(
                model=n,
                ok=True,
                check_s=time.time() - t0,
                gpu_mem_gb=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
            )
            print(f"[gpucheck] {n}: OK — ước lượng {r['est_hours']:.2f} giờ, VRAM đỉnh {r['gpu_mem_gb']:.1f} GB")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            r = {"model": n, "ok": False, "error": f"{type(e).__name__}: {e}"[:300], "check_s": time.time() - t0}
            failed.append(n)
        rows.append(r)
        out_dir = ARTIFACTS / "gpucheck"
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.Series(r).to_json(out_dir / f"{n}.json", force_ascii=False, default_handler=str)
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    if failed:
        raise SystemExit(f"gpucheck LỖI: {failed}")
    return out
