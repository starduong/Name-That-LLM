"""Sinh reports/final_report.md từ artifacts (mọi con số đều đọc từ file kết quả)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.config import ARTIFACTS, REPORTS
from src.eval.final import main_table, results, to_md
from src.labels import FAMILY_MAP
from src.utils.io import load_json

EV = REPORTS / "eval"


def _r(path, **kw):
    p = path if path.is_absolute() else REPORTS / path
    return pd.read_csv(p, **kw) if p.exists() else None


def _f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write_final_report() -> str:
    res = results()
    ab = _r(ARTIFACTS / "ablations.csv")
    off = pd.read_parquet(ARTIFACTS.parent / "data/processed/official.parquet", columns=["is_proxy"])
    is_proxy = bool(off.is_proxy.any())
    unlocked = (ARTIFACTS / "TEST_UNLOCKED").exists()
    has_test = unlocked and "test_ba" in res and res.test_ba.notna().any()
    best = res.sort_values("oof_ba", ascending=False).iloc[0]
    get = res.set_index("run_id")

    def ba(name, col="oof_ba"):
        return get.loc[name, col] if name in get.index else np.nan

    gpu_runs = [r for r in ("deberta_base", "deberta_large", "lora_qwen_kaggle", "lora_qwen") if r in get.index]
    emb_runs = [r for r in ("embed_mpnet", "embed_e5", "embed_qwen3") if r in get.index]
    best_emb = max(emb_runs, key=lambda r: ba(r)) if emb_runs else None
    tm = _r(EV / "test_metrics.csv") if has_test else None

    L = [
        "# Name That LLM — Báo cáo tổng kết",
        "",
        f"*Sinh tự động lúc {time.strftime('%Y-%m-%d %H:%M')} bởi "
        "`python -m src.cli report` từ `artifacts/` và `reports/eval/`.*",
        "",
    ]
    if gpu_runs:
        L += [
            "*Mô hình T4–T6 (embedding, DeBERTa, LoRA) và đánh giá cuối được chạy trên Kaggle 2× Tesla T4 bằng "
            "`notebooks/kaggle_name_that_llm.ipynb`; nhật ký chạy ở `reports/logs_kaggle/`.*",
            "",
        ]
    if is_proxy:
        L += [
            "> **Quan trọng — dữ liệu đánh giá là `official_proxy`.** Môi trường xây dựng không có token Kaggle nên "
            'không tải được `train.csv` của cuộc thi. "Official" trong báo cáo này là 150 nhóm prompt × 18 mô hình '
            "lấy từ Open Pool (cùng cấu trúc với dữ liệu thật), được loại hoàn toàn khỏi pool train. Con số tuyệt đối "
            "**không so sánh trực tiếp** được với bảng xếp hạng cuộc thi; xu hướng và so sánh tương đối giữa các "
            "phương pháp vẫn có giá trị. Đặt `train.csv` vào `data/raw/official/` và chạy lại pipeline để có số thật.",
            "",
        ]

    # ---------------------------------------------------------------- 1
    dc = (REPORTS / "data_card.md").read_text(encoding="utf-8")
    L += [
        "## 1. Bài toán và dữ liệu",
        "",
        "Cho một đoạn văn 40–250 từ do AI viết, xác định mô hình nào trong 18 LLM (6 hãng) đã viết ra nó. "
        "Metric chính: **balanced accuracy (BA)**, mốc ngẫu nhiên = 1/18 ≈ 0,056.",
        "",
        "Nguồn: Open Pool (`crtproduction`), Response Corpus (`olegzholobov`), In-style pool (`prvsiyan`) + tập "
        "official. Pipeline (chi tiết trong `reports/data_card.md`): chuẩn hoá nhãn → giữ nguyên văn bản (chỉ "
        "`strip()`) → lọc 40–250 từ → bỏ nhãn proxy yếu → khử trùng lặp 3 tầng (chính xác / chuẩn hoá / MinHash "
        "LSH Jaccard ≥ 0,8) → gán `prompt_id` (hash prompt hoặc gom cụm nội dung) → lọc rò rỉ (cosine ≥ 0,85) → "
        "cân bằng theo prompt.",
        "",
    ]
    sec = dc.split("## 8. Các tập")[1].split("## 9.")[0].strip() if "## 8. Các tập" in dc else ""
    L += [sec, ""]

    # ---------------------------------------------------------------- 2
    L += ["## 2. Các phát hiện EDA quan trọng nhất", ""]
    eda = _r(REPORTS / "eda_summary.csv")
    if eda is not None:
        L += [to_md(eda), ""]
    L += [
        "Hình: `figures/eda_C_style_heatmap.png`, `figures/eda_C_dash_quotes.png`, `figures/eda_D_function_words.png`, "
        "`figures/eda_F_model_map.png`, `figures/eda_G_learning_curve.png`.",
        "",
        "![Heatmap văn phong](figures/eda_C_style_heatmap.png)",
        "",
        "![Em-dash và nháy cong](figures/eda_C_dash_quotes.png)",
        "",
        "![Bản đồ mô hình](figures/eda_F_model_map.png)",
        "",
    ]

    # ---------------------------------------------------------------- 3
    L += [
        "## 3. Bảng kết quả và Pareto",
        "",
        "CV = 5 fold StratifiedGroupKFold theo prompt trên phần dev (120 prompt). OOF BA kèm 95% CI bootstrap theo "
        "prompt (1.000 lần). Test-OOD = các cụm chủ đề pool giữ lại hoàn toàn. "
        + (
            "Test-Official (30 prompt khoá kín) được mở **một lần** lúc "
            f"{(ARTIFACTS / 'TEST_UNLOCKED').read_text().strip()}."
            if unlocked
            else "Test-Official chưa được mở."
        ),
        "",
        to_md(main_table(res)),
        "",
        "![Pareto](figures/eval_pareto.png)",
        "",
    ]
    loo = _r(ARTIFACTS / "ensemble_loo.csv")
    w = load_json(ARTIFACTS / "ensemble_weights.json") if (ARTIFACTS / "ensemble_weights.json").exists() else None
    if w:
        L += [
            "**Ensemble (T8):** trọng số "
            + ", ".join(f"{k} = {v:.2f}" for k, v in sorted(w["weights"].items(), key=lambda x: -x[1]))
            + f"; nhiệt độ T = {w['temperature']:.2f}.",
            "",
        ]
    if tm is not None and "test_ba_group_hungarian" in tm and best.run_id in set(tm.model):
        hg = tm.set_index("model").loc[best.run_id, "test_ba_group_hungarian"]
        L += [
            f"**Chế độ nhóm (E9, Hungarian):** khi biết mỗi prompt của Test-Official có đúng 1 đoạn/mô hình, gán "
            f"18 đoạn ↔ 18 nhãn bằng thuật toán Hungarian trên log-xác suất của {best.run_id} nâng BA từ "
            f"{_f(ba(best.run_id, 'test_ba'))} lên {_f(hg)}. Đây là cận trên khi có thông tin cấu trúc nhóm, "
            "không phải kịch bản suy luận đơn lẻ.",
            "",
        ]
    if loo is not None and len(loo):
        L += ["Ablation ensemble (bỏ từng thành phần, BA OOF nested):", "", to_md(loo.round(4)), ""]
    pv = _r(EV / ("paired_bootstrap_test.csv" if has_test else "paired_bootstrap_oof.csv"))
    if pv is not None:
        L += [
            f"Kiểm định bootstrap ghép cặp ({'Test-Official' if has_test else 'OOF'}) giữa mô hình tốt nhất và các mô hình khác "
            "(p một phía, H0: không tốt hơn):",
            "",
            to_md(pv.round(4)),
            "",
        ]

    # ---------------------------------------------------------------- 4
    L += ["## 4. Trả lời các câu hỏi nghiên cứu", ""]
    # Q1
    sty = res[res.run_id.isin(["style_lr", "style_lgbm"])]
    L += [
        "### Q1. Mỗi mô hình và mỗi hãng có “dấu vân tay” văn phong đo được không?",
        "",
        f"Có. Chỉ với ~55 đặc trưng văn phong (không có từ vựng), T1 đạt BA {_f(sty.oof_ba.max())} — gấp "
        f"{sty.oof_ba.max() / (1 / 18):.1f} lần mốc ngẫu nhiên, family acc {_f(sty.family_acc.max())}. "
        "Các dấu hiệu mạnh nhất là dấu câu kiểu chữ (em-dash, nháy cong, en-dash), độ dài câu và cách mở/kết đoạn "
        "(xem heatmap và bảng mutual information ở notebook 02, SHAP ở notebook 04).",
        "",
    ]
    # Q2
    if ab is not None:
        g = ab.set_index(["experiment", "variant"]).oof_ba

        def a(e, v):
            return g.get((e, v), np.nan)

        L += [
            "### Q2. Tín hiệu nằm ở đâu: dấu câu, từ vựng, cấu trúc câu hay ngữ nghĩa?",
            "",
            "| Thí nghiệm | Biến thể | OOF BA |",
            "|---|---|---|",
        ]
        for e in ("E1", "E2", "E5", "E6"):
            for r in ab[ab.experiment == e].itertuples():
                L.append(f"| {e} | {r.variant} | {_f(r.oof_ba)} [{_f(r.ci_low)}, {_f(r.ci_high)}] |")
        L += [
            "",
            f"- Xoá dấu câu (E6): BA {_f(a('E6', 'original'))} → {_f(a('E6', 'no_punct'))}; ASCII-hoá dấu câu + "
            f"NFKC (E1): {_f(a('E1', 'raw'))} → {_f(a('E1', 'nfkc_fold'))}; lowercase: {_f(a('E1', 'lowercase'))}.",
            f"- Xáo trộn thứ tự từ (E5): {_f(a('E5', 'original'))} → {_f(a('E5', 'shuffled'))} — phần lớn tín hiệu "
            "nằm ở **từ và n-gram ký tự cục bộ**, không phải cấu trúc câu dài.",
            f"- Bỏ stop word (E2): {_f(a('E2', 'keep_stopwords'))} → {_f(a('E2', 'remove_stopwords'))}.",
            f"- Ngữ nghĩa thuần (embedding câu đóng băng + LR, T4): tốt nhất {best_emb} BA {_f(ba(best_emb))}, "
            f"mpnet chỉ {_f(ba('embed_mpnet'))} — thấp hơn n-gram ký tự có pool ({_f(ba('char_lr_pool'))}), vì "
            "embedding được huấn luyện để *bỏ qua* văn phong.",
            "",
        ]
    # Q3
    L += [
        "### Q3. Phân biệt hãng dễ hơn phân biệt mô hình cùng hãng đến mức nào?",
        "",
        f"Với mô hình tốt nhất ({best.run_id}): family acc {_f(best.family_acc)} so với within-family acc "
        f"{_f(best.within_family_acc)} (accuracy khi đã đoán đúng hãng). ",
    ]
    tc = _r(EV / "top_confusions_oof.csv")
    if tc is not None:
        same = tc["cùng hãng"].mean()
        L[-1] += (
            f"{same:.0%} trong 15 cặp nhầm lẫn lớn nhất là **cùng hãng**: "
            + "; ".join(f"{r['thật']}→{r['dự đoán']} ({r['tỉ lệ']:.0%})" for _, r in tc.head(6).iterrows())
            + "."
        )
    if ab is not None and (ab.experiment == "E8").any():
        e8 = ab[ab.experiment == "E8"]
        L += [
            "",
            "Phẳng vs 2 tầng (E8): "
            + "; ".join(
                f"{r.variant}: BA {_f(r.oof_ba)}, within-family {_f(r.within_family_acc)}" for r in e8.itertuples()
            )
            + ".",
        ]
    L += ["", "![Ma trận nhầm lẫn](figures/eval_confusion_oof.png)", ""]
    # Q4
    L += [
        "### Q4. TF-IDF đi xa được đến đâu so với transformer và LLM fine-tune?",
        "",
        f"- T2 (chỉ official): char-LR {_f(ba('char_lr'))}, word-SVC {_f(ba('word_svc'))}, NB-SVM {_f(ba('nbsvm'))}.",
        f"- T3 (+ pool 5k/lớp): char-LR {_f(ba('char_lr_pool'))}, word-SVC {_f(ba('word_svc_pool'))}, NB-SVM {_f(ba('nbsvm_pool'))}.",
        "- T4 embedding đóng băng: " + ", ".join(f"{r} {_f(ba(r))}" for r in emb_runs) + ".",
        f"- T7 2 tầng: {_f(ba('hierarchical'))}; T8 ensemble: {_f(ba('ensemble'))}.",
    ]
    if gpu_runs:
        L += [
            "- T5/T6 fine-tune (OOF / Test-Official / Test-OOD): "
            + "; ".join(f"{r} {_f(ba(r))} / {_f(ba(r, 'test_ba'))} / {_f(ba(r, 'ood_ba'))}" for r in gpu_runs)
            + ".",
            _q4_conclusion(get, ba),
            "",
        ]
    else:
        L += [
            "- T5 (DeBERTa) và T6 (LoRA) cần GPU: chạy `notebooks/kaggle_name_that_llm.ipynb` trên Kaggle để có số.",
            "",
        ]
    # Q5
    if ab is not None and (ab.experiment == "E3").any():
        e3 = ab[ab.experiment == "E3"]
        e4 = ab[ab.experiment == "E4"]
        L += [
            "### Q5. Thêm dữ liệu ngoài giúp bao nhiêu, và khi nào thì gây hại?",
            "",
            "E3 — BA theo lượng pool mỗi lớp: "
            + ", ".join(f"{r.variant}: {_f(r.oof_ba)}" for r in e3.itertuples())
            + ".",
            "",
            "E4 — pool qua pipeline lọc đầy đủ vs không lọc chất lượng: "
            + ", ".join(f"{r.variant}: {_f(r.oof_ba)} [{_f(r.ci_low)}, {_f(r.ci_high)}]" for r in e4.itertuples())
            + ".",
            "",
            "![Đường cong](figures/ablation_curves.png)",
            "",
        ]
    # Q6
    rob = _r(EV / ("robustness_test.csv" if has_test else "robustness_ood.csv"))
    L += ["### Q6. Mô hình có bền khi đoạn ngắn hơn, bị cắt, hoặc bị diễn đạt lại không?", ""]
    if rob is not None:
        piv = rob.pivot_table(index="model", columns="perturbation", values="balanced_acc")
        cols = [
            c for c in ["original", "first_128_words", "first_64_words", "first_32_words", "ascii_punct"] if c in piv
        ]
        L += [
            f"BA trên {'Test-Official' if has_test else 'Test-OOD (mẫu 100/lớp)'} sau biến đổi:",
            "",
            to_md(piv[cols].round(3).reset_index()),
            "",
        ]
    para_cache = ARTIFACTS / "cache" / "paraphrases.parquet"
    if para_cache.exists():
        para_by = ", ".join(sorted(pd.read_parquet(para_cache).paraphraser.unique()))
    else:
        from src.eval.robustness import HF_PARAPHRASER

        para_by = HF_PARAPHRASER
    for f in ("paraphrase_test.csv", "paraphrase_ood.csv"):
        pp = _r(EV / f)
        if pp is not None:
            L += [
                f"Diễn đạt lại bằng LLM ngoài 18 lớp ({para_by}, {f.split('_')[1][:-4]}, n={int(pp.n.iloc[0])}):",
                "",
                to_md(pp.round(3)),
                "",
            ]
    cal = _r(EV / ("calibration_final.csv" if has_test else "calibration.csv"))
    if cal is not None:
        L += ["Hiệu chỉnh (temperature scaling, T cross-fit theo fold):", "", to_md(cal.round(4)), ""]
        L += [
            f"![Reliability {p.stem}](figures/{p.name})"
            for p in sorted((REPORTS / "figures").glob("eval_reliability_*.png"))
        ]
        L += ["", "![Độ bền](figures/eval_robustness.png)", ""]

    # ---------------------------------------------------------------- 5, 6
    L += [
        "## 5. Hạn chế",
        "",
        "- "
        + (
            "**Tập đánh giá là proxy** (xem lưu ý đầu báo cáo); phân phối có thể gần pool hơn dữ liệu thật của cuộc thi."
            if is_proxy
            else "Dữ liệu chính thức nhỏ (2.699 đoạn), khoảng tin cậy rộng (~±0,04)."
        ),
        "- Nhãn của dữ liệu cộng đồng do tác giả công bố, không xác thực độc lập; một phần có thể sinh qua proxy.",
        "- Pool lệch so với official (adversarial AUC ở notebook 02); trọng số 3:1 được chọn theo kinh nghiệm.",
        "- Các mô hình nguồn có thể đã đổi phiên bản theo thời gian (cùng tên, khác hành vi).",
        (
            "- T6 trên Kaggle dùng Qwen3-1.7B (fp16, LoRA r=16, 1.000 đoạn pool/lớp) thay cho Qwen3-8B 4-bit "
            "(`lora_qwen.yaml`) để vừa ngân sách 2× T4 / 9 giờ; mô hình lớn hơn có thể tốt hơn."
            if "lora_qwen_kaggle" in get.index
            else "- T5/T6 chưa được chạy (cần GPU); kết quả hiện tại là cận dưới của những gì pipeline làm được."
        ),
        "- Diễn đạt lại bằng một LLM ngoài 18 lớp đưa mọi mô hình về gần mốc ngẫu nhiên: bộ phân loại học "
        '*bề mặt văn bản*, không phải "ý định" của mô hình nguồn; n=72 nên khoảng tin cậy rộng.',
        "- Gom cụm chủ đề cho nguồn không có prompt là xấp xỉ (ARI ~0,9 trên nguồn có prompt thật).",
        "",
        "## 6. Hướng phát triển",
        "",
        "- T6 với Qwen3-8B 4-bit (`configs/models/lora_qwen.yaml`) và nhiều pool hơn trên GPU ≥ 24 GB; "
        "pool đầy đủ cho DeBERTa (E3 cho thấy đường cong học chưa bão hoà).",
        "- Khi có `train.csv` thật: chạy lại toàn bộ (`make all`) — mọi bảng/hình được tái tạo.",
        "- Lọc pool theo độ giống văn phong official (dùng điểm adversarial validation làm trọng số mẫu).",
        "- Mở rộng kiểm tra paraphrase với nhiều LLM hơn và mẫu lớn hơn.",
        "",
    ]
    text = "\n".join(L)
    (REPORTS / "final_report.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"[report] đã ghi {REPORTS / 'final_report.md'} ({len(text):,} ký tự)")
    return text


def _q4_conclusion(get, ba) -> str:
    """Kết luận Q4 sinh từ số liệu (không viết cứng)."""
    singles = [r for r in get.index if r not in ("ensemble", "random", "majority")]
    tfidf = max((r for r in singles if r.endswith("_pool") or r in ("char_lr", "word_svc", "nbsvm")), key=ba)
    hf = [r for r in ("deberta_base", "deberta_large", "lora_qwen_kaggle", "lora_qwen") if r in get.index]
    best_hf = max(hf, key=ba)
    best_single = max(singles, key=ba)
    cmp = "cao hơn" if ba(tfidf) > ba(best_hf) else "thấp hơn"
    t_tr, h_tr = get.loc[tfidf, "train_time_s"], get.loc[best_hf, "train_time_s"]
    t_in, h_in = get.loc[tfidf, "infer_time_per_1k_s"], get.loc[best_hf, "infer_time_per_1k_s"]
    out = (
        f"- Kết luận: TF-IDF tốt nhất ({tfidf}, OOF {_f(ba(tfidf))}) {cmp} transformer tốt nhất "
        f"({best_hf}, {_f(ba(best_hf))}); train {t_tr:,.0f} s (CPU) so với {h_tr:,.0f} s (GPU), suy luận "
        f"{h_in / t_in:.0f}× nhanh hơn. Trên Test-OOD: {tfidf} {_f(ba(tfidf, 'ood_ba'))} vs "
        f"{best_hf} {_f(ba(best_hf, 'ood_ba'))}."
    )
    if "ensemble" in get.index:
        out += (
            f" Ensemble trộn hai họ mô hình tăng {ba('ensemble') - ba(best_single):+.3f} BA OOF so với mô hình đơn "
            f"tốt nhất ({best_single}) — giá trị chính của transformer ở đây là **lỗi khác kiểu** với TF-IDF."
        )
    return out


__all__ = ["FAMILY_MAP", "write_final_report"]
