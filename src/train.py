"""run_cv(model, cfg): 5 fold -> lưu OOF -> train lại trên toàn bộ dev -> dự đoán Test-Official
và Test-OOD -> ghi một dòng vào artifacts/results.csv.

Test-Official chỉ được DỰ ĐOÁN và lưu ở đây; nhãn của nó chỉ được đọc trong
`python -m src.cli eval --final` (mở một lần ở cuối dự án).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.config import ARTIFACTS, config_hash, data_config, model_config
from src.eval.bootstrap import bootstrap_ba
from src.eval.metrics import evaluate
from src.models.base import SkipModel
from src.models.registry import build_model
from src.utils.io import load_dev_test_ood_pool, save_pred
from src.utils.seed import seed_everything
from src.utils.timer import peak_mem_gb
from src.utils.tracking import log_run

RESULT_COLS = [
    "run_id",
    "model",
    "tier",
    "config_hash",
    "cv_ba_mean",
    "cv_ba_std",
    "oof_ba",
    "oof_ba_ci_low",
    "oof_ba_ci_high",
    "test_ba",
    "test_ba_ci_low",
    "test_ba_ci_high",
    "ood_ba",
    "family_acc",
    "within_family_acc",
    "macro_f1",
    "top3_acc",
    "log_loss",
    "ece",
    "train_time_s",
    "infer_time_per_1k_s",
    "peak_mem_gb",
    "n_params",
]


def _free_gpu():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def select_pool(pool: pd.DataFrame, pool_n) -> pd.DataFrame:
    if not pool_n:
        return pool.iloc[0:0]
    if pool_n == "all":
        return pool
    return pool[pool.pool_rank < int(pool_n)]


def exclude_pool_for_prompts(pool: pd.DataFrame, prompts: set, link_sim: float) -> pd.DataFrame:
    """Loại khỏi pool những đoạn trùng prompt (hoặc gần chủ đề) với các prompt validation."""
    bad = pool.prompt_id.isin(prompts) | (pool.off_link.isin(prompts) & (pool.off_sim >= link_sim))
    return pool[~bad]


def make_train(official_part: pd.DataFrame, pool_part: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    a = official_part.assign(weight=float(cfg.get("official_weight", 3.0)))
    if len(pool_part) == 0:
        return a.reset_index(drop=True)
    b = pool_part.assign(weight=float(cfg.get("pool_weight", 1.0)))
    return pd.concat([a, b], ignore_index=True)


class FileLock:
    """Khoá file đơn giản (O_EXCL) để nhiều tiến trình train song song ghi results.csv an toàn."""

    def __init__(self, path, timeout: float = 600):
        self.path, self.timeout = str(path) + ".lock", timeout

    def __enter__(self):
        import os

        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                if time.time() - t0 > self.timeout:
                    raise TimeoutError(self.path) from None
                time.sleep(0.2)

    def __exit__(self, *a):
        import os

        os.close(self.fd)
        os.remove(self.path)


def upsert_result(row: dict) -> None:
    with FileLock(ARTIFACTS / "results.csv"):
        _upsert_result(row)


def _upsert_result(row: dict) -> None:
    path = ARTIFACTS / "results.csv"
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=RESULT_COLS)
    df = df[df.run_id != row["run_id"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df = df.reindex(columns=RESULT_COLS + [c for c in df.columns if c not in RESULT_COLS])
    df.to_csv(path, index=False)


def run_cv(
    name: str,
    cfg: dict | None = None,
    force: bool = False,
    data=None,
    save: bool = True,
    run_full: bool = True,
    verbose: bool = True,
) -> dict | None:
    """Chạy CV + fit toàn phần. Trả về dict gồm oof (n_dev,18), metrics..."""
    cfg = cfg or model_config(name)
    seed_everything(cfg.get("seed", 42))
    if save and not force and (ARTIFACTS / "oof" / f"{name}.npy").exists():
        print(f"[run_cv] {name}: đã có OOF, bỏ qua (dùng --force để chạy lại)")
        return None
    dcfg = data_config()
    link_sim = dcfg["grouping"]["official_link_sim"]
    dev, test, ood, pool = data if data is not None else load_dev_test_ood_pool()
    pool_sel = select_pool(pool, cfg.get("pool_n", 0))
    if cfg.get("pool_sources"):
        pool_sel = pool_sel[pool_sel.source.isin(cfg["pool_sources"])]

    oof = np.zeros((len(dev), 18), dtype=np.float32)
    fold_metrics = []
    t_cv = time.perf_counter()
    try:
        for k in sorted(dev.fold.unique()):
            va_m = (dev.fold == k).to_numpy()
            va = dev[va_m]
            p = exclude_pool_for_prompts(pool_sel, set(va.prompt_id), link_sim)
            tr = make_train(dev[~va_m], p, cfg)
            t0 = time.perf_counter()
            part = ARTIFACTS / "oof_folds" / name / f"fold{k}_{config_hash(cfg)}.npy"
            if save and part.exists():  # resume: fold đã xong ở phiên trước
                oof[va_m] = np.load(part)
            else:
                m = build_model(cfg).fit(tr, va)
                oof[va_m] = m.predict_proba(va)
                del m
                if save:
                    part.parent.mkdir(parents=True, exist_ok=True)
                    np.save(part, oof[va_m])
                _free_gpu()
            fm = evaluate(va.model, oof[va_m])
            fm.update(fold=int(k), n_train=len(tr), n_pool=len(p), time_s=time.perf_counter() - t0)
            fold_metrics.append(fm)
            if verbose:
                print(
                    f"[run_cv] {name} fold {k}: BA={fm['balanced_acc']:.4f} (train {len(tr):,}, "
                    f"pool {len(p):,}, {fm['time_s']:.0f}s)"
                )
    except SkipModel as e:
        print(f"[run_cv] {name}: BỎ QUA — {e}")
        return None
    cv_time = time.perf_counter() - t_cv

    fm_df = pd.DataFrame(fold_metrics)
    overall = evaluate(dev.model, oof)
    ci = bootstrap_ba(dev.model.to_numpy(), oof, dev.prompt_id.to_numpy())
    res = {"name": name, "oof": oof, "fold_metrics": fm_df, "overall": overall, "ci": ci}

    row = {
        "run_id": name,
        "model": name,
        "tier": cfg.get("tier", ""),
        "config_hash": config_hash(cfg),
        "cv_ba_mean": fm_df.balanced_acc.mean(),
        "cv_ba_std": fm_df.balanced_acc.std(ddof=1),
        "oof_ba": overall["balanced_acc"],
        "oof_ba_ci_low": ci["ci_low"],
        "oof_ba_ci_high": ci["ci_high"],
        "family_acc": overall["family_acc"],
        "within_family_acc": overall["within_family_acc"],
        "macro_f1": overall["macro_f1"],
        "top3_acc": overall["top3_acc"],
        "log_loss": overall["log_loss"],
        "ece": overall["ece"],
        "cv_time_s": cv_time,
    }

    if run_full:
        tr = make_train(dev, pool_sel, cfg)  # pool gần chủ đề Test-Official đã bị loại khi build
        t0 = time.perf_counter()
        model = build_model(cfg).fit(tr)
        row["train_time_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_test = model.predict_proba(test)
        p_ood = model.predict_proba(ood)
        row["infer_time_per_1k_s"] = (time.perf_counter() - t0) / (len(test) + len(ood)) * 1000
        row["n_params"] = model.n_params()
        om = evaluate(ood.model, p_ood)
        row["ood_ba"] = om["balanced_acc"]
        res.update(model=model, p_test=p_test, p_ood=p_ood, ood_metrics=om)
        if save:
            save_pred("test", name, p_test, test.uid)
            save_pred("ood", name, p_ood, ood.uid)
            try:
                (ARTIFACTS / "models").mkdir(parents=True, exist_ok=True)
                if cfg["class"] in ("deberta", "lora"):
                    model.save(ARTIFACTS / "models" / name)
                else:
                    model.save(ARTIFACTS / "models" / f"{name}.joblib")
            except Exception as e:  # noqa: BLE001
                print(f"[run_cv] không lưu được mô hình: {e}")
    row["peak_mem_gb"] = peak_mem_gb()
    res["row"] = row
    if save:
        save_pred("oof", name, oof, dev.uid)
        upsert_result(row)
        log_run(
            name,
            {**cfg, "n_dev": len(dev)},
            {k: v for k, v in row.items() if isinstance(v, (int, float))},
            fold_metrics,
        )
    if verbose:
        print(
            f"[run_cv] {name}: CV BA {row['cv_ba_mean']:.4f} ± {row['cv_ba_std']:.4f} | OOF BA "
            f"{row['oof_ba']:.4f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] | OOD BA {row.get('ood_ba', np.nan):.4f}"
        )
    return res
