"""T8: ensemble — trung bình có trọng số của log-prob + temperature scaling.

Trọng số chọn trên OOF của cả 5 fold. Để con số OOF của ensemble không bị lạc quan, dùng
nested: với fold k, trọng số được fit trên OOF của 4 fold còn lại rồi áp lên fold k.
Trọng số cuối cùng (fit trên toàn bộ OOF) được áp lên Test-Official và Test-OOD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import ARTIFACTS, model_config
from src.eval.bootstrap import bootstrap_ba
from src.eval.metrics import evaluate
from src.labels import LABEL2ID
from src.models.base import softmax
from src.train import upsert_result
from src.utils.io import has_pred, load_dev_test_ood_pool, load_pred, save_json, save_pred
from src.utils.tracking import log_run


def combine(logps: np.ndarray, w: np.ndarray, T: float) -> np.ndarray:
    """logps: (m, n, 18); w: (m,) trên simplex."""
    return softmax(np.tensordot(w, logps, axes=1) / T)


def fit_weights(logps: np.ndarray, y_idx: np.ndarray, temperature: bool = True) -> tuple[np.ndarray, float]:
    m = logps.shape[0]

    def unpack(z):
        w = softmax(z[:m][None])[0]
        T = float(np.exp(z[m])) if temperature else 1.0
        return w, T

    def loss(z):
        w, T = unpack(z)
        p = combine(logps, w, T)
        return -np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1)).mean()

    z0 = np.zeros(m + 1)
    r = minimize(loss, z0, method="L-BFGS-B", options={"maxiter": 300})
    return unpack(r.x)


def available_members(exclude=("random", "majority")) -> list[str]:
    res = pd.read_csv(ARTIFACTS / "results.csv")
    names = [
        n
        for n in res.run_id
        if n not in exclude
        and n != "ensemble"
        and not str(n).startswith("abl_")
        and has_pred("oof", n)
        and has_pred("test", n)
        and has_pred("ood", n)
    ]
    return names


def _stack(kind: str, names: list[str], uids: np.ndarray) -> np.ndarray:
    arrs = []
    for n in names:
        p, u = load_pred(kind, n)
        order = pd.Series(np.arange(len(u)), index=u).reindex(uids).to_numpy()
        arrs.append(np.log(np.clip(p[order], 1e-12, 1)))
    return np.stack(arrs)


def nested_oof(L: np.ndarray, y_idx: np.ndarray, folds: np.ndarray, temperature: bool) -> np.ndarray:
    out = np.zeros(L.shape[1:], dtype=np.float32)
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        w, T = fit_weights(L[:, tr], y_idx[tr], temperature)
        out[va] = combine(L[:, va], w, T)
    return out


def run_ensemble(members: list[str] | None = None, save: bool = True) -> dict:
    cfg = model_config("ensemble")
    dev, test, ood, _ = load_dev_test_ood_pool()
    members = members or available_members(tuple(cfg.get("exclude", [])))
    if len(members) < cfg.get("min_members", 2):
        raise RuntimeError(f"Cần ≥2 thành phần có OOF, hiện có: {members}")
    y_idx = dev.model.map(LABEL2ID).to_numpy()
    folds = dev.fold.to_numpy()
    temp = cfg.get("temperature_scaling", True)
    L = _stack("oof", members, dev.uid.to_numpy())
    oof = nested_oof(L, y_idx, folds, temp)
    w, T = fit_weights(L, y_idx, temp)
    p_test = combine(_stack("test", members, test.uid.to_numpy()), w, T)
    p_ood = combine(_stack("ood", members, ood.uid.to_numpy()), w, T)

    overall = evaluate(dev.model, oof)
    ci = bootstrap_ba(dev.model.to_numpy(), oof, dev.prompt_id.to_numpy())
    fold_ba = [evaluate(dev.model[folds == k], oof[folds == k])["balanced_acc"] for k in np.unique(folds)]
    weights = dict(zip(members, map(float, w)))
    print(f"[ensemble] thành phần: {weights} | T={T:.3f}")

    # leave-one-out: BA khi bỏ từng thành phần
    loo = []
    if len(members) > 2:
        for i, n in enumerate(members):
            keep = [j for j in range(len(members)) if j != i]
            o = nested_oof(L[keep], y_idx, folds, temp)
            loo.append({"removed": n, "oof_ba": evaluate(dev.model, o)["balanced_acc"]})
    loo = pd.DataFrame(loo)
    if len(loo):
        loo["delta_vs_full"] = loo.oof_ba - overall["balanced_acc"]

    res_tbl = pd.read_csv(ARTIFACTS / "results.csv").set_index("run_id")
    row = {
        "run_id": "ensemble",
        "model": "ensemble",
        "tier": "T8",
        "config_hash": "-",
        "cv_ba_mean": float(np.mean(fold_ba)),
        "cv_ba_std": float(np.std(fold_ba, ddof=1)),
        "oof_ba": overall["balanced_acc"],
        "oof_ba_ci_low": ci["ci_low"],
        "oof_ba_ci_high": ci["ci_high"],
        "ood_ba": evaluate(ood.model, p_ood)["balanced_acc"],
        "family_acc": overall["family_acc"],
        "within_family_acc": overall["within_family_acc"],
        "macro_f1": overall["macro_f1"],
        "top3_acc": overall["top3_acc"],
        "log_loss": overall["log_loss"],
        "ece": overall["ece"],
        "train_time_s": float(res_tbl.loc[members, "train_time_s"].sum()),
        "infer_time_per_1k_s": float(res_tbl.loc[members, "infer_time_per_1k_s"].sum()),
        "peak_mem_gb": float(res_tbl.loc[members, "peak_mem_gb"].max()),
        "n_params": float(res_tbl.loc[members, "n_params"].sum()),
    }
    if save:
        save_pred("oof", "ensemble", oof, dev.uid)
        save_pred("test", "ensemble", p_test, test.uid)
        save_pred("ood", "ensemble", p_ood, ood.uid)
        upsert_result(row)
        save_json({"members": members, "weights": weights, "temperature": T}, ARTIFACTS / "ensemble_weights.json")
        loo.to_csv(ARTIFACTS / "ensemble_loo.csv", index=False)
        log_run(
            "ensemble",
            {"members": members, "weights": weights, "T": T},
            {k: v for k, v in row.items() if isinstance(v, (int, float))},
        )
    print(
        f"[ensemble] OOF BA {overall['balanced_acc']:.4f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] | "
        f"OOD BA {row['ood_ba']:.4f}"
    )
    return {"row": row, "weights": weights, "T": T, "loo": loo, "oof": oof}
