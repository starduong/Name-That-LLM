"""Draw the English figures used in README.md from the committed result files.

    python scripts/make_readme_figures.py

Inputs: artifacts/results.csv, artifacts/ablations.csv, artifacts/oof/ensemble.npy (+ uids),
data/splits/folds.csv, reports/eval/robustness_test.csv. The typography figure also needs
data/processed/official.parquet and is skipped when it is missing.
Output: docs/figures/*.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.labels import FAMILY_MODELS, LABELS

ART, EV, OUT = ROOT / "artifacts", ROOT / "reports" / "eval", ROOT / "docs" / "figures"

# Reference palette (validated): categorical slots 1-3, ink, chrome, sequential blue ramp.
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

NAMES = {
    "majority": "Majority class",
    "style_lr": "Stylometry + LR",
    "style_lgbm": "Stylometry + LightGBM",
    "char_lr": "Char TF-IDF + LR",
    "word_svc": "Word TF-IDF + SVM",
    "nbsvm": "NB-SVM",
    "char_lr_pool": "Char TF-IDF + LR + pool",
    "word_svc_pool": "Word TF-IDF + SVM + pool",
    "nbsvm_pool": "NB-SVM + pool",
    "embed_mpnet": "all-mpnet embeddings + LR",
    "embed_e5": "e5-large embeddings + LR",
    "embed_qwen3": "Qwen3-Embedding + LR",
    "deberta_base": "DeBERTa-v3-base",
    "deberta_large": "DeBERTa-v3-large",
    "lora_qwen_kaggle": "LoRA Qwen3-1.7B",
    "hierarchical": "Hierarchical (family → model)",
    "ensemble": "Ensemble",
}
KIND = {  # approach group -> categorical slot (3 groups: all-pairs safe)
    **dict.fromkeys(
        [
            "majority",
            "style_lr",
            "style_lgbm",
            "char_lr",
            "word_svc",
            "nbsvm",
            "char_lr_pool",
            "word_svc_pool",
            "nbsvm_pool",
            "hierarchical",
        ],
        ("Stylometry / TF-IDF", S1),
    ),
    **dict.fromkeys(
        ["embed_mpnet", "embed_e5", "embed_qwen3", "deberta_base", "deberta_large", "lora_qwen_kaggle"],
        ("Neural (embeddings, fine-tuned)", S2),
    ),
    "ensemble": ("Ensemble", S3),
}
CHANCE = 1 / 18

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 26,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
    }
)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", (OUT / f"{name}.png").relative_to(ROOT).as_posix())


def subtitle(ax, text):
    ax.text(0, 1.022, text, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")


def results():
    r = pd.read_csv(ART / "results.csv")
    return r[r.run_id.isin(NAMES)].set_index("run_id")


# ----------------------------------------------------------------------------- 1. overview
def fig_overview(r):
    r = r.drop(index=["majority"]).sort_values("oof_ba")
    y = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.barh(y, r.oof_ba, height=0.62, color=S1, label="CV out-of-fold (95% CI)", zorder=2)
    ax.errorbar(
        r.oof_ba,
        y,
        xerr=[r.oof_ba - r.oof_ba_ci_low, r.oof_ba_ci_high - r.oof_ba],
        fmt="none",
        ecolor=INK,
        elinewidth=1,
        capsize=0,
        zorder=3,
    )
    ax.scatter(r.test_ba, y, s=46, color=S2, edgecolor="white", linewidth=1.5, label="Test-Official (locked)", zorder=4)
    ax.scatter(
        r.ood_ba,
        y,
        s=46,
        color=S3,
        marker="D",
        edgecolor="white",
        linewidth=1.5,
        label="Test-OOD (unseen topics)",
        zorder=4,
    )
    ax.axvline(CHANCE, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(CHANCE + 0.004, len(r) - 0.45, "chance 0.056", color=INK2, fontsize=9, va="center")
    ax.set_yticks(y, [NAMES[i] for i in r.index])
    for t, idx in zip(ax.get_yticklabels(), r.index):
        t.set_color(INK)
        if idx == "ensemble":
            t.set_fontweight("bold")
    e = r.loc["ensemble"]
    ax.text(
        e.ood_ba + 0.012,
        y[-1],
        f"CV {e.oof_ba:.3f} · test {e.test_ba:.3f} · OOD {e.ood_ba:.3f}",
        va="center",
        fontsize=9,
        color=INK,
    )
    ax.set_xlim(0, 0.66)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Balanced accuracy (18 classes)")
    ax.set_title("Balanced accuracy by model")
    subtitle(ax, "Bars: 5-fold grouped CV · dots: held-out test sets · 2× T4 Kaggle run")
    ax.legend(loc="lower right", fontsize=9.5)
    save(fig, "results_overview")


# ----------------------------------------------------------------------------- 2. cost vs accuracy
def fig_cost(r):
    r = r.drop(index=["majority"])
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    for label, color in dict(KIND.values()).items():
        sub = r[[KIND[i][0] == label for i in r.index]]
        ax.scatter(
            sub.infer_time_per_1k_s,
            sub.oof_ba,
            s=70,
            color=color,
            edgecolor="white",
            linewidth=2,
            label=label,
            zorder=3,
        )
    # Pareto frontier: best accuracy reachable at each cost
    srt = r.sort_values("infer_time_per_1k_s")
    front = srt[srt.oof_ba >= srt.oof_ba.cummax()]
    ax.step(front.infer_time_per_1k_s, front.oof_ba, where="post", color=AXIS, lw=1.5, zorder=2)
    offsets = {  # selective direct labels: (dx, dy, ha, va) in points
        "ensemble": (-10, 0, "right", "center"),
        "word_svc_pool": (9, 3, "left", "bottom"),
        "char_lr_pool": (9, 0, "left", "center"),
        "lora_qwen_kaggle": (9, 0, "left", "center"),
        "deberta_base": (0, -10, "center", "top"),
        "embed_e5": (9, 0, "left", "center"),
        "word_svc": (-10, 0, "right", "center"),
        "embed_mpnet": (9, 0, "left", "center"),
    }
    for idx, (dx, dy, ha, va) in offsets.items():
        ax.annotate(
            NAMES[idx],
            (r.loc[idx, "infer_time_per_1k_s"], r.loc[idx, "oof_ba"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.5,
            color=INK,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.07, 400)
    ax.set_ylim(0.12, 0.54)
    ax.set_xlabel("Inference time per 1,000 passages (s, log scale)")
    ax.set_ylabel("CV balanced accuracy")
    ax.set_title("Accuracy versus inference cost")
    subtitle(ax, "Grey step: Pareto frontier · unlabeled points: other models of the same group")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "cost_vs_accuracy")


# ----------------------------------------------------------------------------- 3. robustness to length
def fig_length():
    rob = pd.read_csv(EV / "robustness_test.csv")
    steps = ["first_32_words", "first_64_words", "first_128_words", "original"]
    xs = [32, 64, 128, 250]
    show = [("ensemble", S3), ("word_svc_pool", S1), ("lora_qwen_kaggle", S2)]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ends = []
    for m, color in show:
        v = rob[rob.model == m].set_index("perturbation").balanced_acc.reindex(steps).to_numpy()
        ax.plot(xs, v, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3)
        ends.append([v[-1], f"{NAMES[m]}  {v[-1]:.2f}"])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):  # end labels at least 0.03 apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.03)
    for y, label in ends:
        ax.text(xs[-1] + 8, y, label, color=INK, fontsize=9, va="center")
    ax.axhline(CHANCE, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(34, CHANCE + 0.012, "chance", color=INK2, fontsize=9)
    ax.set_xticks(xs, ["32", "64", "128", "full\n(≤ 250)"])
    ax.set_xlim(20, 250)
    ax.set_ylim(0, 0.55)
    ax.set_xlabel("Words kept from the start of each passage")
    ax.set_ylabel("Test-Official balanced accuracy")
    ax.set_title("Accuracy versus passage length")
    subtitle(ax, "Truncated copies of the locked test set")
    save(fig, "robustness_length")


# ----------------------------------------------------------------------------- 4. learning curves
def fig_curves():
    ab = pd.read_csv(ART / "ablations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.28})
    for ax, (exp, title, sub, xlabel) in zip(
        axes,
        [
            (
                "E3",
                "More pool data keeps helping",
                "Char TF-IDF + LR, pool passages added per class",
                "Pool passages per class",
            ),
            ("E7", "Longer passages are easier", "Char TF-IDF + LR on the first N words only", "Words per passage"),
        ],
    ):
        d = ab[ab.experiment == exp].reset_index(drop=True)
        x = np.arange(len(d))
        ax.fill_between(x, d.ci_low, d.ci_high, color=S1, alpha=0.14, lw=0)
        ax.plot(x, d.oof_ba, color=S1, lw=2, marker="o", ms=7, mec="white", mew=1.5)
        for xi, v in zip(x, d.oof_ba):
            ax.text(xi, v + 0.022, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
        labels = [str(v) if str(v) in ("all", "full") else f"{int(float(v)):,}" for v in d.variant]
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 0.55)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        subtitle(ax, sub)
    axes[0].set_ylabel("CV balanced accuracy")
    save(fig, "learning_curves")


# ----------------------------------------------------------------------------- 5. confusion matrix
def fig_confusion():
    p = np.load(ART / "oof" / "ensemble.npy")
    uids = pd.read_csv(ART / "oof" / "ensemble.uids.csv").uid
    truth = pd.read_csv(ROOT / "data" / "splits" / "folds.csv").set_index("uid").model.reindex(uids).to_numpy()
    yt = pd.Index(LABELS).get_indexer(truth)
    cm = np.zeros((18, 18))
    np.add.at(cm, (yt, p.argmax(1)), 1)
    cm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=0.8)
    for i in range(18):
        for j in range(18):
            if cm[i, j] >= 0.1:
                ax.text(
                    j,
                    i,
                    f"{cm[i, j] * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if cm[i, j] >= 0.45 else INK,
                )
    edges = np.cumsum([len(v) for v in FAMILY_MODELS.values()])[:-1] - 0.5
    for e in edges:
        ax.axhline(e, color=INK, lw=0.9)
        ax.axvline(e, color=INK, lw=0.9)
    ax.set_xticks(range(18), LABELS, rotation=55, ha="right", fontsize=8.5)
    ax.set_yticks(range(18), LABELS, fontsize=8.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted model")
    ax.set_ylabel("True model")
    ax.set_title("Where the ensemble goes wrong")
    subtitle(ax, "Row-normalised % of CV predictions · lines separate the 6 providers · cells < 10% unlabeled")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 0.2, 0.4, 0.6, 0.8])
    cb.ax.set_yticklabels(["0%", "20%", "40%", "60%", "≥ 80%"], fontsize=8.5, color=INK2)
    cb.outline.set_visible(False)
    save(fig, "confusion_ensemble")


# ----------------------------------------------------------------------------- 6. typography fingerprint
def fig_typography():
    path = ROOT / "data" / "processed" / "official.parquet"
    if not path.exists():
        print("skip typography (data/processed/official.parquet not found)")
        return
    off = pd.read_parquet(path, columns=["text", "model"])
    share = (
        pd.DataFrame(
            {
                "Em dash —": off.text.str.contains("—"),
                "Curly quotes ’ “ ”": off.text.str.contains("[‘’“”]"),
                "model": off.model,
            }
        )
        .groupby("model")
        .mean()
        .reindex(LABELS)
        * 100
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    x, w = np.arange(18), 0.38
    for k, (col, color) in enumerate(zip(share.columns, [S1, S2])):
        ax.bar(x + (k - 0.5) * (w + 0.02), share[col], width=w, color=color, label=col, zorder=2)
    edges = np.cumsum([len(v) for v in FAMILY_MODELS.values()])
    start = 0
    for fam, end in zip(FAMILY_MODELS, edges):
        ax.text((start + end - 1) / 2, 104, fam, ha="center", fontsize=9.5, color=INK, fontweight="semibold")
        if end < 18:
            ax.axvline(end - 0.5, color=AXIS, lw=1, zorder=1)
        start = end
    ax.set_xticks(x, LABELS, rotation=40, ha="right", fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Share of passages")
    ax.set_title("Typography is a provider fingerprint")
    subtitle(ax, "Share of passages containing each character (official proxy set, 150 per model)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=9.5)
    save(fig, "typography")


if __name__ == "__main__":
    r = results()
    fig_overview(r)
    fig_cost(r)
    fig_length()
    fig_curves()
    fig_confusion()
    fig_typography()
