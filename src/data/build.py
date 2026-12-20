"""Giai đoạn 1 — pipeline xây dựng bộ dữ liệu (bước 1–9) + data card."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.config import PROCESSED, REPORTS, data_config
from src.data import loaders
from src.data.clean import keep_text_raw, length_filter, mark_drop, normalize_labels
from src.data.dedup import dedup
from src.data.grouping import assign_prompt_ids, link_to_official, prompt_hash
from src.data.leakage import apply_leakage_filters
from src.data.splits import assign_pool_splits, make_official_splits
from src.labels import LABELS
from src.utils.seed import seed_everything
from src.utils.timer import timer

pd.set_option("future.no_silent_downcasting", True)

SCHEMA = [
    "uid",
    "text",
    "model",
    "family",
    "prompt_id",
    "prompt_text",
    "source",
    "n_words",
    "n_chars",
    "max_cos_official",
    "dup_cluster",
    "keep",
    "drop_reason",
]


def _snapshot(df: pd.DataFrame, step: str, log: list) -> None:
    c = df[df.keep].groupby("source").size()
    row = {"step": step, **c.to_dict(), "total": int(df.keep.sum())}
    log.append(row)
    print(f"  {step:<28} {row}")


def build(n_jobs: int = 8) -> dict:
    cfg = data_config()
    seed = cfg["seed"]
    seed_everything(seed)
    log: list[dict] = []
    info: dict = {"started": time.strftime("%Y-%m-%d %H:%M")}

    # ---- Bước 1: nạp
    with timer("load"):
        op = loaders.load_open_pool()
        co = loaders.load_corpus()
        ins = loaders.load_instyle()
        off = loaders.load_official()
    official_is_real = off is not None
    proxy_prompt_hashes: set[str] = set()
    if not official_is_real:
        print("[build] Không có train.csv -> tạo official_proxy từ Open Pool.")
        off, chosen = loaders.make_official_proxy(
            op,
            LABELS,
            cfg["sources"]["official"]["proxy_n_prompts"],
            seed,
            cfg["length"]["min_words"],
            cfg["length"]["max_words"],
        )
        in_proxy = op.native_group.isin(chosen)
        proxy_prompt_hashes = {prompt_hash(t) for t in op.loc[in_proxy, "prompt_text"].dropna().unique()}
        op["proxy_group"] = in_proxy
    else:
        off["is_proxy"] = False
    info["official_is_real"] = official_is_real

    df = pd.concat([off, op, co, ins], ignore_index=True)
    df["keep"] = True
    df["drop_reason"] = None
    df["is_proxy"] = df["is_proxy"].fillna(False).astype(bool)
    for c in ("flag_kb_proxy", "flag_near_train_prompt", "proxy_group"):
        df[c] = df[c].fillna(False).astype(bool) if c in df else False
    _snapshot(df, "1_loaded", log)

    if not official_is_real:
        mark_drop(df, df.proxy_group.to_numpy(), "proxy_prompt")
        _snapshot(df, "1b_remove_proxy_prompts", log)

    # ---- Bước 2: nhãn
    normalize_labels(df)
    _snapshot(df, "2_label_normalized", log)

    # ---- Bước 3: giữ nguyên văn bản (chỉ strip)
    keep_text_raw(df)
    _snapshot(df, "3_text_strip", log)

    # ---- Bước 4: độ dài
    length_filter(df, cfg["length"]["min_words"], cfg["length"]["max_words"])
    _snapshot(df, "4_length_40_250", log)

    # ---- (chất lượng) nhãn yếu dạng proxy của Open Pool
    if cfg.get("quality", {}).get("drop_open_pool_kb_proxy", True):
        mark_drop(df, df.flag_kb_proxy.to_numpy(), "weak_label_proxy")
        _snapshot(df, "4b_drop_weak_proxy_labels", log)

    # ---- Bước 5: khử trùng lặp
    with timer("dedup"):
        dres = dedup(df, cfg["dedup"], n_jobs=n_jobs)
    info["dedup"] = dres["stats"]
    _snapshot(df, "5_dedup", log)

    # ---- Bước 6: prompt_id
    with timer("grouping"):
        gres = assign_prompt_ids(df, {**cfg["grouping"], "auto_tune": True}, seed)
    info["grouping"] = {k: v for k, v in gres.items() if k not in ("tune", "vectorizer")}

    # ---- Bước 7: rò rỉ
    with timer("leakage"):
        info["leakage"] = apply_leakage_filters(df, cfg["leakage"], official_is_real, proxy_prompt_hashes)
    _snapshot(df, "7_leakage_filter", log)
    with timer("link_to_official"):
        link_to_official(df, gres["vectorizer"])

    # ---- Chia tập (giai đoạn 2) + Bước 8 cân bằng
    official = df[(df.source == "official") & df.keep].reset_index(drop=True)
    test_prompts, _folds = make_official_splits(
        official, cfg["splits"]["n_test_prompts"], cfg["splits"]["n_folds"], seed
    )
    pool = df[(df.source != "official") & df.keep]
    pool = assign_pool_splits(pool, test_prompts, cfg["splits"], cfg["grouping"]["official_link_sim"], seed)
    n_max = cfg["balance"]["n_max"]
    df["split"] = None
    df.loc[pool.index, "split"] = pool["split"]
    df["pool_rank"] = -1
    df.loc[pool.index, "pool_rank"] = pool["pool_rank"]
    df.loc[(df.source == "official") & df.keep, "split"] = "official"

    # ---- Bước 9: xuất
    extra = [
        "native_group",
        "sub_source",
        "pool_w",
        "off_link",
        "off_sim",
        "split",
        "pool_rank",
        "is_proxy",
        "h_exact",
        "h_norm",
    ]
    cols = SCHEMA + [c for c in extra if c in df.columns]
    out = df[cols].copy()
    for c in (
        "prompt_text",
        "drop_reason",
        "sub_source",
        "off_link",
        "split",
        "h_exact",
        "h_norm",
        "native_group",
        "prompt_id",
    ):
        if c in out:
            out[c] = out[c].astype("string")
    with timer("write"):
        out.to_parquet(PROCESSED / "all.parquet", index=False)
        out[(out.source == "official") & out.keep].reset_index(drop=True).to_parquet(
            PROCESSED / "official.parquet", index=False
        )
        out[(out.source != "official") & out.keep].reset_index(drop=True).to_parquet(
            PROCESSED / "pool.parquet", index=False
        )
    gres["tune"].to_csv(REPORTS / "grouping_threshold_tuning.csv", index=False)
    dres["conflicts"].to_csv(REPORTS / "label_conflict_clusters.csv", index=False)

    step_tbl = pd.DataFrame(log).fillna(0)
    write_data_card(out, step_tbl, dres, gres, info, test_prompts, n_max)
    info["steps"] = step_tbl
    return info


def _md_table(df: pd.DataFrame, index: bool = True, floatfmt: str = "{:.3f}") -> str:
    d = df.reset_index() if index else df.copy()
    d = d.map(
        lambda x: (
            floatfmt.format(x)
            if isinstance(x, float) and not float(x).is_integer()
            else (f"{int(x):,}" if isinstance(x, (int, np.integer, float)) and x == x else str(x))
        )
    )
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_data_card(
    out: pd.DataFrame, steps: pd.DataFrame, dres: dict, gres: dict, info: dict, test_prompts: list[str], n_max: int
) -> None:
    keep = out[out.keep]
    pool = keep[keep.source != "official"]
    lines = ["# Data card — Name That LLM", "", f"Tạo lúc: {time.strftime('%Y-%m-%d %H:%M')}. Seed = 42.", ""]
    if not info["official_is_real"]:
        lines += [
            "> **Lưu ý: đang dùng `official_proxy`.** Chưa có `train.csv` của cuộc thi (cần token Kaggle và "
            "chấp nhận rules). Pipeline chọn ngẫu nhiên 150 nhóm prompt có đủ 18 mô hình từ Open Pool, mỗi "
            "(prompt, mô hình) lấy 1 đoạn, làm tập thay thế cùng cấu trúc. Toàn bộ nhóm prompt đó (và mọi đoạn "
            "ngoài có cùng nội dung prompt) đã bị loại khỏi pool. Khi có `train.csv`, đặt vào "
            "`data/raw/official/` và chạy lại `python -m src.cli data` — mọi con số sẽ được tính lại.",
            "",
        ]
    lines += ["## 1. Số dòng trước và sau mỗi bước lọc (theo nguồn)", "", _md_table(steps.set_index("step")), ""]
    dr = out[~out.keep].groupby(["source", "drop_reason"]).size().unstack(fill_value=0)
    lines += ["## 2. Lý do bị loại theo nguồn", "", _md_table(dr), ""]
    mt = keep.groupby(["model", "source"]).size().unstack(fill_value=0)
    mt["pool_train"] = pool[pool.split == "train"].groupby("model").size()
    mt[f"pool_train@{n_max}"] = pool[(pool.split == "train") & (pool.pool_rank < n_max)].groupby("model").size()
    mt["test_ood"] = pool[pool.split == "ood"].groupby("model").size()
    lines += ["## 3. Số dòng theo mô hình × nguồn (sau lọc)", "", _md_table(mt.fillna(0).astype(int)), ""]
    ln = keep.groupby("source").n_words.describe(percentiles=[0.1, 0.5, 0.9])[
        ["count", "mean", "std", "min", "10%", "50%", "90%", "max"]
    ]
    lines += [
        "## 4. Phân bố độ dài (số từ) theo nguồn",
        "",
        _md_table(ln.round(1)),
        "",
        "Hình chi tiết: `reports/figures/eda_A_length_violin.png` (notebook 02).",
        "",
    ]
    st = dres["stats"]
    lines += [
        "## 5. Khử trùng lặp và các cụm có nhãn mâu thuẫn",
        "",
        f"- Liên kết trùng chính xác: {st['links_exact']:,}; trùng sau chuẩn hoá: {st['links_norm']:,}; "
        f"gần trùng (MinHash, Jaccard ≥ 0.8): {st['links_minhash']:,}.",
        f"- Dòng bị loại vì trùng (cùng nhãn): {st['duplicate_rows']:,}.",
        f"- **Cụm có nhãn mâu thuẫn: {st['label_conflict_clusters']:,} cụm, {st['label_conflict_rows']:,} dòng** "
        "bị loại (cùng một đoạn văn nhưng gắn nhãn mô hình khác nhau → nhãn nhiễu).",
        "",
    ]
    conf = dres["conflicts"].head(25)
    if len(conf):
        lines += [
            "25 cụm mâu thuẫn lớn nhất (đầy đủ: `reports/label_conflict_clusters.csv`):",
            "",
            _md_table(conf, index=False),
            "",
        ]
    tune = gres["tune"]
    lines += [
        "## 6. Gán `prompt_id`",
        "",
        f"- Official: nhóm prompt gốc ({keep[keep.source == 'official'].prompt_id.nunique()} prompt).",
        "- Nguồn có prompt gốc: hash nội dung prompt đã chuẩn hoá.",
        f"- Nguồn không có prompt: {gres['n_units']:,} nhóm gốc → {gres['n_clusters']:,} cụm chủ đề "
        f"(agglomerative, average linkage, cosine distance ≤ **{gres['threshold']}** trên TF-IDF nội dung chiếu SVD 256 chiều).",
        "",
        "Tinh chỉnh ngưỡng trên các đoạn có prompt thật (mỗi đoạn là một đơn vị):",
        "",
        _md_table(tune, index=False),
        "",
    ]
    lk = info["leakage"]
    lines += [
        "## 7. Lọc rò rỉ",
        "",
        f"- `max_cos_official ≥ 0.85` (TF-IDF 1–2 gram): loại {lk.get('near_official', 0):,} dòng.",
        f"- Prompt trùng/gần trùng prompt official: loại {lk.get('near_official_prompt', 0):,} dòng.",
        f"- Pool gần chủ đề của {len(test_prompts)} prompt Test-Official (cosine centroid ≥ 0.30): "
        f"{int((pool.split == 'excluded_test_topic').sum()):,} dòng không bao giờ dùng để train.",
        "",
    ]
    sp = pool.split.value_counts()
    lines += [
        "## 8. Các tập",
        "",
        f"- Official: {int((keep.source == 'official').sum()):,} đoạn / "
        f"{keep[keep.source == 'official'].prompt_id.nunique()} prompt → Test-Official khoá kín "
        f"{len(test_prompts)} prompt (`data/splits/test_prompts.txt`), phần còn lại chia 5 fold "
        "StratifiedGroupKFold theo `prompt_id` (`data/splits/folds.csv`).",
        f"- Test-OOD: {int(sp.get('ood', 0)):,} đoạn từ các cụm chủ đề pool được giữ lại hoàn toàn "
        f"(tối đa 300/mô hình); {int(sp.get('ood_unused', 0)):,} đoạn khác cùng cụm bị bỏ khỏi train.",
        f"- Pool train: {int(sp.get('train', 0)):,} đoạn; cân bằng bằng `pool_rank` (round-robin theo prompt "
        f"trong mỗi mô hình), mặc định N_MAX = {n_max:,}/mô hình.",
        "",
    ]
    lines += [
        "## 9. Các giả định",
        "",
        "- Văn bản giữ nguyên (không lowercase/NFKC/đổi dấu); chỉ `strip()`.",
        "- Độ dài 40–250 từ (tách theo khoảng trắng).",
        "- MinHash: shingle 5 từ trên văn bản chuẩn hoá (chỉ để so sánh), 64 hoán vị, LSH 8×8, Jaccard ≥ 0.8.",
        "- Rò rỉ: cosine TF-IDF (1,2)-gram ≥ 0.85 với bất kỳ đoạn official nào.",
        f"- Ngưỡng cụm chủ đề: {gres['threshold']} (chọn theo ARI cao nhất ở bảng mục 6; lưới bắt đầu từ 0.6 vì "
        "ưu tiên completeness ≥ 0.98 — các đoạn cùng prompt phải rơi vào cùng cụm để không rò rỉ giữa các fold).",
        "- Liên kết chủ đề pool → official: cosine centroid nội dung ≥ 0.30; dùng để loại pool khỏi fold "
        "validation tương ứng khi train.",
        "- Nhãn của dữ liệu cộng đồng là nhãn do tác giả công bố, không được xác thực độc lập.",
        "",
    ]
    (REPORTS / "data_card.md").write_text("\n".join(lines), encoding="utf-8")
