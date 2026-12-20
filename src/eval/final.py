"""Giai đoạn 5 — đánh giá, phân tích lỗi, kiểm tra độ bền.

`run_eval(final=False)`: mọi thứ trên OOF (CV-Official) và Test-OOD.
`run_eval(final=True)` : MỞ Test-Official (một lần). Ghi dấu thời gian vào artifacts/TEST_UNLOCKED.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ARTIFACTS, FIGURES, REPORTS
from src.eval.bootstrap import bootstrap_ba, paired_bootstrap
from src.eval.calibration import apply_temperature, fit_temperature
from src.eval.group_mode import hungarian_proba
from src.eval.metrics import confusion_df, evaluate, expected_calibration_error, per_class_recall, reliability_curve
from src.eval.robustness import paraphrase_subset, paraphrase_table, robustness_table
from src.labels import FAMILY_MAP, FAMILY_MODELS, LABELS_ARR
from src.models.base import BaseModel
from src.models.ensemble import combine
from src.utils.io import has_pred, load_dev_test_ood_pool, load_json, load_pred

LOCK = ARTIFACTS / "TEST_UNLOCKED"
TIER_ORDER = ["T0", "T1", "T2a", "T2b", "T2c", "T3", "T4", "T5", "T6", "T7", "T8"]
ROBUST_MODELS = [
    "style_lgbm",
    "char_lr",
    "char_lr_pool",
    "word_svc_pool",
    "nbsvm_pool",
    "hierarchical",
    "embed_mpnet",
    "embed_e5",
    "embed_qwen3",
    "deberta_base",
    "deberta_large",
    "lora_qwen_kaggle",
    "lora_qwen",
]

sns.set_theme(style="whitegrid", font_scale=0.9)


# ----------------------------------------------------------------------------- tiện ích
def aligned(kind: str, name: str, uids) -> np.ndarray:
    p, u = load_pred(kind, name)
    return p[pd.Series(np.arange(len(u)), index=u).reindex(uids).to_numpy()]


def results() -> pd.DataFrame:
    r = pd.read_csv(ARTIFACTS / "results.csv")
    r["_t"] = r.tier.map({t: i for i, t in enumerate(TIER_ORDER)}).fillna(99)
    return r.sort_values(["_t", "oof_ba"]).drop(columns="_t").reset_index(drop=True)


def best_model(res: pd.DataFrame, include_ensemble: bool = True) -> str:
    r = res if include_ensemble else res[res.run_id != "ensemble"]
    return r.sort_values("oof_ba", ascending=False).run_id.iloc[0]


_MODEL_CACHE: dict = {}


def load_model(name: str):
    """Mô hình đã fit toàn phần: joblib (sklearn/embedding) hoặc thư mục HF (DeBERTa/LoRA). Có cache."""
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    path = ARTIFACTS / "models" / f"{name}.joblib"
    hf_dir = ARTIFACTS / "models" / name
    m = None
    if path.exists():
        m = BaseModel.load(path)
    elif (hf_dir / "ntl_meta.json").exists():
        try:
            from src.models.hf_classifier import HFClassifier

            m = HFClassifier.load_dir(hf_dir)
        except Exception as e:  # noqa: BLE001
            print(f"[eval] không nạp được {name}: {e}")
    _MODEL_CACHE[name] = m
    return m


class EnsemblePredictor:
    """Áp trọng số ensemble lên các mô hình thành phần đã lưu (để kiểm tra độ bền)."""

    def __init__(self):
        w = load_json(ARTIFACTS / "ensemble_weights.json")
        self.members = w["members"]
        self.w = np.array([w["weights"][m] for m in self.members])
        self.T = w["temperature"]
        self.models = {m: load_model(m) for m in self.members}
        self.ok = all(v is not None for v in self.models.values())

    def predict_proba(self, df):
        L = np.stack([np.log(np.clip(self.models[m].predict_proba(df), 1e-12, 1)) for m in self.members])
        return combine(L, self.w, self.T)


def fmt_ci(v, lo, hi):
    return "" if pd.isna(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


# ----------------------------------------------------------------------------- 6.1 bảng chính
def main_table(res: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame(
        {
            "Mô hình": res.tier.fillna("") + " " + res.run_id,
            "CV BA (± sd)": [
                f"{a:.3f} ± {b:.3f}" if b == b else f"{a:.3f}" for a, b in zip(res.cv_ba_mean, res.cv_ba_std)
            ],
            "OOF BA [95% CI]": [fmt_ci(a, b, c) for a, b, c in zip(res.oof_ba, res.oof_ba_ci_low, res.oof_ba_ci_high)],
            "Test-Official BA [95% CI]": [
                fmt_ci(a, b, c)
                for a, b, c in zip(
                    res.get("test_ba", np.nan), res.get("test_ba_ci_low", np.nan), res.get("test_ba_ci_high", np.nan)
                )
            ],
            "Test-OOD BA": res.ood_ba.map(lambda x: "" if pd.isna(x) else f"{x:.3f}"),
            "Family acc": res.family_acc.map("{:.3f}".format),
            "Within-family acc": res.within_family_acc.map("{:.3f}".format),
            "Log loss": res.log_loss.map("{:.3f}".format),
            "Train (s)": res.train_time_s.map(lambda x: "–" if pd.isna(x) else f"{x:,.0f}"),
            "Infer/1k (s)": res.infer_time_per_1k_s.map(lambda x: "–" if pd.isna(x) else f"{x:.2f}"),
            "RAM đỉnh (GB)": res.peak_mem_gb.map(lambda x: "–" if pd.isna(x) else f"{x:.1f}"),
            "Tham số": res.n_params.map(lambda x: "–" if pd.isna(x) else f"{x:,.0f}"),
        }
    )
    return t


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def pareto_plot(res: pd.DataFrame, path: Path) -> pd.DataFrame:
    r = res.dropna(subset=["infer_time_per_1k_s"]).copy()
    r = r[r.run_id != "random"]
    r = r.sort_values("infer_time_per_1k_s")
    r["pareto"] = r.oof_ba >= r.oof_ba.cummax()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(r.infer_time_per_1k_s, r.oof_ba, c=np.where(r.pareto, "C3", "C0"), s=40, zorder=3)
    for x in r.itertuples():
        ax.annotate(x.run_id, (x.infer_time_per_1k_s, x.oof_ba), fontsize=7, xytext=(4, 3), textcoords="offset points")
    pf = r[r.pareto]
    ax.step(pf.infer_time_per_1k_s, pf.oof_ba, where="post", color="C3", alpha=0.5)
    ax.errorbar(
        r.infer_time_per_1k_s,
        r.oof_ba,
        yerr=[r.oof_ba - r.oof_ba_ci_low, r.oof_ba_ci_high - r.oof_ba],
        fmt="none",
        ecolor="grey",
        alpha=0.5,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Thời gian suy luận / 1.000 đoạn (s, log)")
    ax.set_ylabel("OOF balanced accuracy")
    ax.set_title("Pareto: độ chính xác theo chi phí (đỏ = trên biên Pareto)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return r[["run_id", "oof_ba", "infer_time_per_1k_s", "pareto"]]


def paired_vs_best(dev, res, kind="oof", y=None, groups=None, uids=None) -> pd.DataFrame:
    best = best_model(res)
    y = dev.model.to_numpy() if y is None else y
    groups = dev.prompt_id.to_numpy() if groups is None else groups
    uids = dev.uid if uids is None else uids
    pb = aligned(kind, best, uids)
    rows = []
    for n in res.run_id:
        if n == best or not has_pred(kind, n):
            continue
        pt = paired_bootstrap(y, pb, aligned(kind, n, uids), groups)
        rows.append({"best": best, "other": n, **pt})
    return pd.DataFrame(rows).sort_values("diff")


# ----------------------------------------------------------------------------- 6.2 phân tích lỗi
def confusion_plot(cm: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(
        cm,
        cmap="Blues",
        vmin=0,
        vmax=max(0.5, cm.to_numpy().max()),
        annot=(cm * 100).round().astype(int),
        fmt="d",
        annot_kws={"size": 6},
        cbar_kws={"label": "tỉ lệ theo hàng"},
        ax=ax,
    )
    pos = np.cumsum([len(v) for v in FAMILY_MODELS.values()])[:-1]
    for p in pos:
        ax.axhline(p, color="k", lw=1)
        ax.axvline(p, color="k", lw=1)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thật")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def top_confusions(cm: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    s = cm.stack()
    s = s[[a != b for a, b in s.index]].sort_values(ascending=False).head(k)
    return pd.DataFrame(
        {
            "thật": [a for a, _ in s.index],
            "dự đoán": [b for _, b in s.index],
            "tỉ lệ": s.values,
            "cùng hãng": [FAMILY_MAP[a] == FAMILY_MAP[b] for a, b in s.index],
        }
    )


def confident_errors(df: pd.DataFrame, proba: np.ndarray, thr: float = 0.8, k: int = 30) -> pd.DataFrame:
    pred = LABELS_ARR[proba.argmax(1)]
    conf = proba.max(1)
    wrong = (pred != df.model.to_numpy()) & (conf > thr)
    e = df[wrong].assign(pred=pred[wrong], p_pred=conf[wrong])
    e = e.sort_values("p_pred", ascending=False).head(k)
    return e[["uid", "prompt_id", "model", "pred", "p_pred", "n_words", "text"]]


def errors_by_length(df, proba) -> pd.DataFrame:
    from src.eda.analysis import ba_by_length

    return ba_by_length(df.reset_index(drop=True), LABELS_ARR[proba.argmax(1)])


def errors_by_prompt(df, proba) -> pd.DataFrame:
    hit = LABELS_ARR[proba.argmax(1)] == df.model.to_numpy()
    return df.assign(hit=hit).groupby("prompt_id").hit.mean().sort_values().rename("accuracy").reset_index()


# ----------------------------------------------------------------------------- hiệu chỉnh
def calibration_report(dev, proba_oof, name: str, path: Path, test=None, proba_test=None) -> dict:
    # T cross-fit theo fold để đánh giá trung thực trên OOF
    cal = np.zeros_like(proba_oof)
    for k in np.unique(dev.fold):
        m = dev.fold.to_numpy() == k
        T = fit_temperature(proba_oof[~m], dev.model[~m])
        cal[m] = apply_temperature(proba_oof[m], T)
    T_all = fit_temperature(proba_oof, dev.model)
    out = {
        "model": name,
        "T": T_all,
        "ece_oof_before": expected_calibration_error(dev.model, proba_oof),
        "ece_oof_after": expected_calibration_error(dev.model, cal),
        "logloss_oof_before": evaluate(dev.model, proba_oof)["log_loss"],
        "logloss_oof_after": evaluate(dev.model, cal)["log_loss"],
    }
    curves = [
        ("OOF trước", reliability_curve(dev.model, proba_oof)),
        ("OOF sau T-scaling", reliability_curve(dev.model, cal)),
    ]
    if test is not None:
        pt = apply_temperature(proba_test, T_all)
        out.update(
            ece_test_before=expected_calibration_error(test.model, proba_test),
            ece_test_after=expected_calibration_error(test.model, pt),
        )
        curves += [
            ("Test trước", reliability_curve(test.model, proba_test)),
            ("Test sau T-scaling", reliability_curve(test.model, pt)),
        ]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for lab, c in curves:
        ax.plot(c.conf, c.acc, marker="o", ms=3, label=lab)
    ax.set_xlabel("Độ tự tin trung bình")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability diagram — {name} (T={T_all:.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- chạy
def _stratified(df, per_class, seed=42):
    return df.groupby("model", group_keys=False).apply(lambda g: g.sample(min(per_class, len(g)), random_state=seed))


def robust_models() -> dict:
    ms = {n: load_model(n) for n in ROBUST_MODELS}
    ms = {k: v for k, v in ms.items() if v is not None}
    if (ARTIFACTS / "ensemble_weights.json").exists():
        e = EnsemblePredictor()
        if e.ok:
            ms["ensemble"] = e
    return ms


def run_eval(final: bool = False, paraphrase: bool = True, robust_per_class: int = 100) -> dict:
    out_dir = REPORTS / "eval"
    out_dir.mkdir(exist_ok=True, parents=True)
    dev, test, ood, _ = load_dev_test_ood_pool()
    res = results()
    best = best_model(res)
    best_single = best_model(res, include_ensemble=False)
    out = {"best": best, "best_single": best_single}

    # ---- bảng chính + Pareto + paired bootstrap (OOF)
    (out_dir / "results_table.md").write_text(to_md(main_table(res)), encoding="utf-8")
    pareto = pareto_plot(res, FIGURES / "eval_pareto.png")
    pareto.to_csv(out_dir / "pareto.csv", index=False)
    pv = paired_vs_best(dev, res)
    pv.to_csv(out_dir / "paired_bootstrap_oof.csv", index=False)

    # ---- phân tích lỗi trên OOF của mô hình tốt nhất
    p_best = aligned("oof", best, dev.uid)
    cm = confusion_df(dev.model, p_best)
    confusion_plot(cm, FIGURES / "eval_confusion_oof.png", f"Ma trận nhầm lẫn OOF — {best}")
    top_confusions(cm).to_csv(out_dir / "top_confusions_oof.csv", index=False)
    per_class_recall(dev.model, p_best).to_csv(out_dir / "recall_oof.csv")
    confident_errors(dev, p_best).to_csv(out_dir / "confident_errors_oof.csv", index=False)
    errors_by_length(dev, p_best).to_csv(out_dir / "ba_by_length_oof.csv", index=False)
    errors_by_prompt(dev, p_best).to_csv(out_dir / "acc_by_prompt_oof.csv", index=False)

    # ---- hiệu chỉnh
    cal_rows = []
    for n in dict.fromkeys([best_single, best]):
        if has_pred("oof", n):
            cal_rows.append(
                calibration_report(
                    dev,
                    aligned("oof", n, dev.uid),
                    n,
                    FIGURES / f"eval_reliability_{n}.png",
                    test if final else None,
                    aligned("test", n, test.uid) if final else None,
                )
            )
    cal = pd.DataFrame(cal_rows)
    cal[[c for c in cal.columns if "test" not in c]].to_csv(out_dir / "calibration.csv", index=False)  # chỉ OOF
    if final:
        cal.to_csv(out_dir / "calibration_final.csv", index=False)

    # ---- độ bền trên Test-OOD (mẫu phân tầng)
    models = robust_models()
    ood_s = _stratified(ood, robust_per_class)
    rob = robustness_table(models, ood_s, "ood")
    rob.to_csv(out_dir / "robustness_ood.csv", index=False)
    if paraphrase:
        try:
            sub = paraphrase_subset(ood, "ood", per_class=4)
            paraphrase_table(models, sub, "ood").to_csv(out_dir / "paraphrase_ood.csv", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"[eval] bỏ qua paraphrase OOD: {e}")

    if final:
        out.update(final_test(dev, test, res, models, out_dir, paraphrase))
    return out


def final_test(dev, test, res, models, out_dir, paraphrase=True) -> dict:
    """Mở Test-Official — chỉ một lần ở cuối dự án."""
    if LOCK.exists():
        print(
            f"[eval --final] Test-Official đã được mở lúc {LOCK.read_text().strip()} — tính lại cùng số liệu, "
            "KHÔNG dùng kết quả này để chỉnh mô hình."
        )
    else:
        LOCK.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        print("[eval --final] MỞ Test-Official lần đầu.")
    r = pd.read_csv(ARTIFACTS / "results.csv")
    groups = test.prompt_id.to_numpy()
    rows = []
    for i, n in enumerate(r.run_id):
        if not has_pred("test", n):
            continue
        p = aligned("test", n, test.uid)
        m = evaluate(test.model, p)
        ci = bootstrap_ba(test.model.to_numpy(), p, groups)
        r.loc[i, ["test_ba", "test_ba_ci_low", "test_ba_ci_high"]] = [m["balanced_acc"], ci["ci_low"], ci["ci_high"]]
        g = evaluate(test.model, hungarian_proba(p, groups))
        rows.append(
            {"model": n, **{f"test_{k}": v for k, v in m.items()}, "test_ba_group_hungarian": g["balanced_acc"]}
        )
    r.to_csv(ARTIFACTS / "results.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "test_metrics.csv", index=False)
    res = results()
    (out_dir / "results_table.md").write_text(to_md(main_table(res)), encoding="utf-8")
    best = best_model(res)
    paired_vs_best(dev, res, "test", test.model.to_numpy(), groups, test.uid).to_csv(
        out_dir / "paired_bootstrap_test.csv", index=False
    )
    p = aligned("test", best, test.uid)
    cm = confusion_df(test.model, p)
    confusion_plot(cm, FIGURES / "eval_confusion_test.png", f"Ma trận nhầm lẫn Test-Official — {best}")
    top_confusions(cm).to_csv(out_dir / "top_confusions_test.csv", index=False)
    per_class_recall(test.model, p).to_csv(out_dir / "recall_test.csv")
    confident_errors(test, p).to_csv(out_dir / "confident_errors_test.csv", index=False)
    robustness_table(models, test, "test").to_csv(out_dir / "robustness_test.csv", index=False)
    if paraphrase:
        try:
            sub = paraphrase_subset(test, "test", per_class=4)
            paraphrase_table(models, sub, "test").to_csv(out_dir / "paraphrase_test.csv", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"[eval] bỏ qua paraphrase test: {e}")
    return {"test_best": best}
