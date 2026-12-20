"""Kiểm tra các bất biến của bộ dữ liệu đã build (chạy: python scripts/verify_build.py).

Mỗi kiểm tra in PASS/FAIL kèm số liệu; thoát với mã 1 nếu có FAIL."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import PROCESSED, SPLITS, data_config
from src.data.build import SCHEMA
from src.data.dedup import md5, norm_for_hash
from src.labels import FAMILY_MAP, LABELS

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def main():
    cfg = data_config()
    allp = pd.read_parquet(PROCESSED / "all.parquet")
    off = pd.read_parquet(PROCESSED / "official.parquet")
    pool = pd.read_parquet(PROCESSED / "pool.parquet")
    folds = pd.read_csv(SPLITS / "folds.csv")
    test_prompts = set((SPLITS / "test_prompts.txt").read_text(encoding="utf-8").split())
    keep = allp[allp.keep]

    # ---------------------------------------------------------------- schema
    check(
        "schema: all.parquet có đủ cột theo kế hoạch",
        set(SCHEMA) <= set(allp.columns),
        f"thiếu {set(SCHEMA) - set(allp.columns)}",
    )
    check("uid duy nhất toàn cục", allp.uid.is_unique, f"{len(allp):,} dòng")
    check(
        "official.parquet + pool.parquet = all.parquet[keep]",
        len(off) + len(pool) == len(keep),
        f"{len(off):,} + {len(pool):,} vs {len(keep):,}",
    )
    check(
        "dòng bị loại luôn có drop_reason, dòng giữ không có",
        allp.loc[~allp.keep, "drop_reason"].notna().all() and allp.loc[allp.keep, "drop_reason"].isna().all(),
    )

    # ---------------------------------------------------------------- nhãn
    check("mọi dòng keep có nhãn thuộc 18 lớp", keep.model.isin(LABELS).all())
    check("family khớp map nhãn -> hãng", (keep.family == keep.model.map(FAMILY_MAP)).all())
    check("đủ 18 lớp trong official và pool", off.model.nunique() == 18 and pool.model.nunique() == 18)

    # ---------------------------------------------------------------- văn bản giữ nguyên
    check("văn bản chỉ strip(): không có khoảng trắng thừa hai đầu", (keep.text == keep.text.str.strip()).all())
    from src.data.loaders import find_file, load_open_pool

    if find_file(cfg["sources"]["open_pool"]["local_dir"], "ntl_open_pool.parquet") is not None:
        raw = load_open_pool()[["uid", "text"]]
        m = (
            pool[pool.source == "open_pool"]
            .sample(5000, random_state=0)[["uid", "text"]]
            .merge(raw, on="uid", suffixes=("", "_raw"))
        )
        check(
            "văn bản open_pool trùng khớp byte với bản gốc sau strip() (mẫu 5.000)",
            len(m) == 5000 and (m.text == m.text_raw.str.strip()).all(),
            f"{len(m):,} dòng so khớp",
        )
    else:
        print("[SKIP] không có dữ liệu Open Pool gốc -> bỏ qua so khớp văn bản với bản gốc")
    check(
        "dấu câu kiểu chữ được giữ (em-dash, nháy cong còn trong dữ liệu)",
        keep.text.str.contains("—").mean() > 0.2 and keep.text.str.contains("[“”’]").mean() > 0.1,
        f"em-dash {keep.text.str.contains(chr(0x2014)).mean():.1%}, nháy cong "
        f"{keep.text.str.contains('[“”’]').mean():.1%}",
    )

    # ---------------------------------------------------------------- độ dài
    lo, hi = cfg["length"]["min_words"], cfg["length"]["max_words"]
    nw = keep.text.str.split().str.len()
    check(f"mọi dòng keep có {lo}–{hi} từ", nw.between(lo, hi).all(), f"min {nw.min()}, max {nw.max()}")
    check("n_words khớp với văn bản", (nw == keep.n_words).all())

    # ---------------------------------------------------------------- trùng lặp
    he = keep.text.map(md5)
    check(
        "không còn trùng chính xác trong dữ liệu giữ lại",
        he.is_unique,
        f"{(~he.duplicated(keep=False)).mean():.4%} duy nhất",
    )
    hn = keep.text.map(lambda s: md5(norm_for_hash(s)))
    check("không còn trùng sau chuẩn hoá", hn.is_unique, f"{hn.duplicated().sum()} cặp trùng")
    off_h = set(off.text.map(md5))
    check("không đoạn pool nào trùng chính xác một đoạn official", not pool.text.map(md5).isin(off_h).any())

    # ---------------------------------------------------------------- rò rỉ
    ext = keep[keep.source != "official"]
    check(
        "max_cos_official < 0.85 với mọi đoạn ngoài",
        (ext.max_cos_official < cfg["leakage"]["max_cos_official"]).all(),
        f"max = {ext.max_cos_official.max():.3f}",
    )
    check("prompt_id của pool không trùng prompt_id official", not pool.prompt_id.isin(set(off.prompt_id)).any())
    if off.is_proxy.any():
        canon = set(off.prompt_id.str.replace("off_", "op_", regex=False))
        check(
            "official_proxy: không đoạn open_pool nào thuộc nhóm prompt đã dùng làm proxy",
            not pool.native_group.isin(canon).any(),
        )

    # ---------------------------------------------------------------- official + splits
    per_prompt = off.groupby("prompt_id").model.agg(["size", "nunique"])
    check(
        "official: mỗi prompt có các câu trả lời từ các mô hình khác nhau (≤ 18, không lặp)",
        (per_prompt["size"] == per_prompt["nunique"]).all() and (per_prompt["size"] <= 18).all(),
        f"{len(per_prompt)} prompt, {len(off):,} đoạn",
    )
    check("Test-Official = 30 prompt", len(test_prompts) == cfg["splits"]["n_test_prompts"], f"{len(test_prompts)}")
    check("folds.csv phủ đúng toàn bộ official", set(folds.uid) == set(off.uid) and folds.uid.is_unique)
    dev = folds[folds.fold >= 0]
    check("không prompt nào vừa ở test vừa ở dev", not set(dev.prompt_id) & test_prompts)
    check("test (fold = -1) đúng là các prompt khoá kín", set(folds[folds.fold < 0].prompt_id) == test_prompts)
    check("mỗi prompt dev chỉ thuộc một fold", dev.groupby("prompt_id").fold.nunique().max() == 1)
    ct = pd.crosstab(dev.model, dev.fold)
    check(
        "fold phân tầng: mỗi (mô hình, fold) có số đoạn gần bằng nhau",
        ct.values.max() - ct.values.min() <= 3,
        f"min {ct.values.min()}, max {ct.values.max()} đoạn/(mô hình, fold)",
    )

    # ---------------------------------------------------------------- pool: OOD, chủ đề test, cân bằng
    tr = pool[pool.split == "train"]
    ood = pool[pool.split == "ood"]
    ood_prompts = set(pool[pool.split.isin(["ood", "ood_unused"])].prompt_id)
    check("Test-OOD: cụm chủ đề OOD không xuất hiện trong pool train", not tr.prompt_id.isin(ood_prompts).any())
    check(
        "Test-OOD: ≤ 300 đoạn/mô hình, đủ 18 lớp",
        ood.groupby("model").size().max() <= 300 and ood.model.nunique() == 18,
        f"{len(ood):,} đoạn",
    )
    link = cfg["grouping"]["official_link_sim"]
    check(
        "pool train không gần chủ đề prompt Test-Official",
        not (tr.off_link.isin(test_prompts) & (tr.off_sim >= link)).any(),
    )
    check("OOD không gần chủ đề official", (ood.off_sim < link).all(), f"max off_sim {ood.off_sim.max():.3f}")
    ranks_ok = tr.groupby("model").pool_rank.apply(lambda r: (np.sort(r.to_numpy()) == np.arange(len(r))).all()).all()
    check("pool_rank liên tiếp 0..n-1 trong mỗi mô hình", ranks_ok)
    check("chỉ pool train có pool_rank >= 0", (pool[pool.split != "train"].pool_rank == -1).all())
    n = cfg["balance"]["n_max"]
    top = tr[tr.pool_rank < n]
    div = top.groupby("model").prompt_id.nunique() / top.groupby("model").size()
    rnd = tr.groupby("model", group_keys=False).apply(lambda g: g.sample(min(n, len(g)), random_state=0))
    div_r = rnd.groupby("model").prompt_id.nunique() / rnd.groupby("model").size()
    check(
        "cân bằng theo prompt: N đầu tiên đa dạng prompt hơn lấy ngẫu nhiên",
        (div >= div_r - 1e-9).all(),
        f"tỉ lệ prompt khác nhau TB {div.mean():.3f} vs ngẫu nhiên {div_r.mean():.3f}",
    )

    # ---------------------------------------------------------------- loại theo fold khi train
    from src.train import exclude_pool_for_prompts, select_pool

    sel = select_pool(tr, n)
    for k in sorted(dev.fold.unique()):
        va = set(dev[dev.fold == k].prompt_id)
        p = exclude_pool_for_prompts(sel, va, link)
        bad = (p.off_link.isin(va) & (p.off_sim >= link)).sum() + p.prompt_id.isin(va).sum()
        check(
            f"fold {k}: pool train không chứa chủ đề validation",
            bad == 0,
            f"loại {len(sel) - len(p):,}/{len(sel):,} đoạn pool",
        )

    fails = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} kiểm tra PASS")
    if fails:
        print("FAIL:", fails)
        sys.exit(1)


if __name__ == "__main__":
    main()
