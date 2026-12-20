"""Đóng gói dữ liệu đã xử lý thành thư mục sẵn sàng đăng lên Hugging Face Hub.

    python scripts/export_hf_dataset.py [--out data-hugging-face] [--corpus-provenance PATH]

Đầu ra:
    <out>/default/{train,dev,test,ood}-*.parquet   dòng sạch, cột gọn, để huấn luyện/đánh giá
    <out>/all/all-*.parquet                        toàn bộ bảng pipeline (kể cả dòng bị loại + lý do)
    <out>/metadata/                                nguồn + giấy phép, folds, data card pipeline, thống kê
README.md (dataset card) viết tay, dùng số liệu trong metadata/stats.json.

Giấy phép: mỗi dòng mang `license` của nguồn gốc. Dòng có giấy phép không rõ / không thuộc nhóm giấy phép
mở cho phép phân phối lại (chủ yếu ở Response Corpus) bị loại khỏi bản phát hành.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.labels import FAMILY_MODELS, LABEL2ID, LABELS

PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
DEFAULT_PROV = [
    RAW / "corpus" / "external_cell_provenance.parquet",
    Path.home()
    / ".cache/kagglehub/datasets/olegzholobov/name-that-llm-response-corpus/versions/1"
    / "external_cell_provenance.parquet",
]
ALLOWED = {"cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0", "apache-2.0", "mit"}
INSTYLE_HANDLE = "prvsiyan/ntl-public-in-style-pool-v1"
UPSTREAM = {
    "open_pool": "crtproduction/name-that-llm-open-pool",
    "corpus": "olegzholobov/name-that-llm-response-corpus",
    "instyle": INSTYLE_HANDLE,
    "official": "crtproduction/name-that-llm-open-pool",  # official_proxy lấy từ Open Pool
}


def norm_license(s) -> str:
    """Chuẩn hoá chuỗi giấy phép tự do về id kiểu SPDX (chữ thường)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "unknown"
    t = str(s).strip().lower()
    if t.startswith("other"):
        return "other"
    if "unspecified output" in t or "no output-specific" in t or t in ("unknown", ""):
        return "unknown"
    if "by-sa" in t or "by sa" in t or "sharealike" in t:
        return "cc-by-sa-4.0"
    if t.startswith("cc0") or "cc0" in t:
        return "cc0-1.0"
    if "cc by 4.0" in t or "cc-by-4.0" in t or "attribution 4.0" in t or "declares cc-by-4.0" in t:
        return "cc-by-4.0"
    if t.startswith("apache"):
        return "apache-2.0"
    if t.startswith("mit"):
        return "mit"
    return "unknown"


def corpus_licenses(prov_path: Path) -> pd.DataFrame:
    pv = pd.read_parquet(
        prov_path,
        columns=["cell_id_short", "source", "license", "license_unknown", "output_terms_review", "source_url"],
    )
    pv = pv[pv.cell_id_short.notna()].drop_duplicates("cell_id_short")
    cm = pd.read_parquet(RAW / "corpus" / "external_cell_metadata.parquet", columns=["view", "id", "model", "cell_id"])
    cm = cm[cm.view == "short"]
    cm["uid"] = "corpus_" + cm["id"].str.replace("short:", "", regex=False) + "_" + cm["model"]
    m = cm.merge(pv, left_on="cell_id", right_on="cell_id_short", how="left")
    lic = m["license"].map(norm_license)
    lic = lic.where(~m["license_unknown"].fillna(True).astype(bool), "unknown")
    return pd.DataFrame(
        {
            "uid": m["uid"],
            "sub_source": m["source"],
            "license": lic,
            "license_note": m["license"],
            "source_url": m["source_url"],
            "output_terms_review": m["output_terms_review"].fillna(True).astype(bool),
        }
    )


def attach_licenses(df: pd.DataFrame, prov_path: Path) -> pd.DataFrame:
    df = df.copy()
    df["license"] = "unknown"
    df["license_note"] = None
    df["source_url"] = None
    df["output_terms_review"] = False

    # Open Pool + official_proxy (cùng gốc Open Pool): giấy phép từng dòng có sẵn.
    # Open Pool v23 dùng lại id số ("0", "1", ...) cho hai nguồn kirderf -> id không duy nhất.
    # Khoá (id, thứ tự xuất hiện): loader giữ nguyên thứ tự dòng gốc; kiểm tra lại bằng text.
    op = pd.read_parquet(
        RAW / "open_pool" / "ntl_open_pool.parquet", columns=["id", "text", "source_dataset", "source_license"]
    )
    op["k"] = op.groupby("id").cumcount()
    op = op.set_index(["id", "k"])
    is_op = df.source.isin(["open_pool", "official"])
    sub = df.loc[is_op, ["uid", "text"]].copy()
    sub["raw_id"] = sub["uid"].str.replace(r"^(open_pool_|official_proxy_)", "", regex=True)
    sub["k"] = sub.groupby("uid").cumcount()
    key = pd.MultiIndex.from_frame(sub[["raw_id", "k"]])
    raw = op.reindex(key)
    mism = (raw["text"].str.strip().values != sub["text"].values).sum()
    assert mism == 0, f"{mism} dòng Open Pool không khớp text khi gắn giấy phép"
    df.loc[is_op, "sub_source"] = raw["source_dataset"].values
    df.loc[is_op, "license_note"] = raw["source_license"].values
    df.loc[is_op, "license"] = df.loc[is_op, "license_note"].map(norm_license)
    dup = df.uid.duplicated(keep=False)
    df.loc[dup, "uid"] = df.loc[dup, "uid"] + "__" + df.loc[dup, "sub_source"].str.split("/").str[-1]
    assert not df.uid.duplicated().any()

    # In-style pool: phát hành lại theo giấy phép gộp CC BY-SA 4.0 của bộ đó.
    is_is = df.source == "instyle"
    df.loc[is_is, "license"] = "cc-by-sa-4.0"
    df.loc[is_is, "license_note"] = f"CC BY-SA 4.0 (aggregate licence of {INSTYLE_HANDLE})"

    # Response Corpus: giấy phép theo provenance từng ô.
    co = corpus_licenses(prov_path).set_index("uid")
    is_co = df.source == "corpus"
    u = df.loc[is_co, "uid"]
    for c in ("sub_source", "license", "license_note", "source_url", "output_terms_review"):
        df.loc[is_co, c] = u.map(co[c]).values
    df.loc[is_co, "license"] = df.loc[is_co, "license"].fillna("unknown")
    df["output_terms_review"] = df["output_terms_review"].fillna(True).astype(bool)
    df["upstream_dataset"] = df["source"].map(UPSTREAM)
    return df


def write_shards(df: pd.DataFrame, out_dir: Path, name: str, rows_per_shard: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = max(1, int(np.ceil(len(df) / rows_per_shard)))
    files = []
    table = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    for i in range(n):
        part = table.slice(i * rows_per_shard, rows_per_shard)
        f = out_dir / f"{name}-{i:05d}-of-{n:05d}.parquet"
        pq.write_table(part, f, compression="zstd", row_group_size=10_000)
        files.append(f.name)
    return files


DEFAULT_COLS = [
    "uid",
    "text",
    "model",
    "label",
    "family",
    "prompt_id",
    "prompt_text",
    "source",
    "sub_source",
    "upstream_dataset",
    "license",
    "n_words",
    "n_chars",
    "fold",
    "pool_rank",
    "pool_w",
    "off_link",
    "off_sim",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data-hugging-face"))
    ap.add_argument("--corpus-provenance", default=None)
    args = ap.parse_args()
    out = Path(args.out)

    prov = (
        Path(args.corpus_provenance) if args.corpus_provenance else next((p for p in DEFAULT_PROV if p.exists()), None)
    )
    if prov is None:
        raise SystemExit("Cần external_cell_provenance.parquet của Response Corpus (--corpus-provenance).")

    df = pd.read_parquet(PROC / "all.parquet")
    df = attach_licenses(df, prov)

    # fold cho official_proxy (dev: 0..4, test: -1)
    folds = pd.read_csv(ROOT / "data" / "splits" / "folds.csv")
    df["fold"] = df["uid"].map(folds.set_index("uid")["fold"]).fillna(-1).astype("int64")
    test_prompts = set((ROOT / "data" / "splits" / "test_prompts.txt").read_text(encoding="utf-8").split())

    # split phát hành
    hf = pd.Series(None, index=df.index, dtype="object")
    off = df.split.eq("official")
    hf[off & df.prompt_id.isin(test_prompts)] = "test"
    hf[off & ~df.prompt_id.isin(test_prompts)] = "dev"
    hf[df.split.eq("train")] = "train"
    hf[df.split.eq("ood")] = "ood"
    df["hf_split"] = hf
    assert (df.loc[hf.eq("dev"), "fold"] >= 0).all() and (df.loc[hf.eq("test"), "fold"] == -1).all()

    df["label"] = df["model"].map(LABEL2ID).astype("int64")

    # lọc giấy phép
    ok = df["license"].isin(ALLOWED)
    removed = (
        df[~ok]
        .assign(hf_split=lambda d: d.hf_split.fillna("-"))
        .groupby(["source", "hf_split", "license"])
        .size()
        .rename("rows")
        .reset_index()
    )
    before = df.hf_split.value_counts()
    df = df[ok].copy()

    # ---------------------------------------------------------------- ghi
    if out.exists():
        shutil.rmtree(out / "default", ignore_errors=True)
        shutil.rmtree(out / "all", ignore_errors=True)
        shutil.rmtree(out / "metadata", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    clean = df[df.keep & df.hf_split.notna()].copy()
    for c in ("pool_rank",):
        clean[c] = clean[c].astype("int64")
    files = {}
    for sp, rows in (("train", 200_000), ("dev", 200_000), ("test", 200_000), ("ood", 200_000)):
        part = clean.loc[clean.hf_split == sp, DEFAULT_COLS].sort_values(["prompt_id", "model", "uid"])
        files[sp] = write_shards(part, out / "default", sp, rows)

    all_cols = [
        "uid",
        "text",
        "model",
        "label",
        "family",
        "prompt_id",
        "prompt_text",
        "source",
        "sub_source",
        "upstream_dataset",
        "license",
        "license_note",
        "source_url",
        "output_terms_review",
        "n_words",
        "n_chars",
        "keep",
        "drop_reason",
        "split",
        "hf_split",
        "fold",
        "pool_rank",
        "pool_w",
        "off_link",
        "off_sim",
        "max_cos_official",
        "dup_cluster",
        "native_group",
        "is_proxy",
        "h_exact",
        "h_norm",
    ]
    files["all"] = write_shards(df[all_cols], out / "all", "all", 150_000)

    # ---------------------------------------------------------------- metadata
    md = out / "metadata"
    md.mkdir(exist_ok=True)
    src = (
        df.groupby(["source", "upstream_dataset", "sub_source", "license"], dropna=False)
        .agg(rows_all=("uid", "size"), rows_default=("hf_split", lambda s: int(s.notna().sum())))
        .reset_index()
        .sort_values("rows_all", ascending=False)
    )
    src["url"] = np.where(
        src.source.isin(["open_pool", "official", "instyle"]),
        "https://www.kaggle.com/datasets/" + src.sub_source.astype(str),
        None,
    )
    co_url = df[df.source == "corpus"].groupby("sub_source").source_url.first()
    src.loc[src.source == "corpus", "url"] = src.loc[src.source == "corpus", "sub_source"].map(co_url)
    src.to_csv(md / "sources.csv", index=False)
    removed.to_csv(md / "removed_by_license.csv", index=False)
    folds[folds.uid.isin(df.uid)].to_csv(md / "folds.csv", index=False)
    shutil.copy(ROOT / "data" / "splits" / "test_prompts.txt", md / "test_prompts.txt")
    shutil.copy(ROOT / "reports" / "data_card.md", md / "pipeline_data_card_vi.md")
    for f in ("grouping_threshold_tuning.csv", "label_conflict_clusters.csv"):
        shutil.copy(ROOT / "reports" / f, md / f)
    shutil.copy(ROOT / "configs" / "data.yaml", md / "data_config.yaml")
    (md / "labels.json").write_text(
        json.dumps({"labels": LABELS, "label2id": LABEL2ID, "families": FAMILY_MODELS}, indent=2), encoding="utf-8"
    )

    stats = {
        "splits": {sp: int((clean.hf_split == sp).sum()) for sp in ("train", "dev", "test", "ood")},
        "splits_before_license_filter": {k: int(v) for k, v in before.items()},
        "all_rows": len(df),
        "all_rows_keep": int(df.keep.sum()),
        "removed_by_license": int((~ok).sum()),
        "prompts": {
            sp: int(clean.loc[clean.hf_split == sp, "prompt_id"].nunique()) for sp in ("train", "dev", "test", "ood")
        },
        "per_model": clean.pivot_table(index="model", columns="hf_split", values="uid", aggfunc="size", fill_value=0)
        .reindex(LABELS)
        .astype(int)
        .to_dict(orient="index"),
        "per_source": clean.pivot_table(index="source", columns="hf_split", values="uid", aggfunc="size", fill_value=0)
        .astype(int)
        .to_dict(orient="index"),
        "per_license": clean.license.value_counts().astype(int).to_dict(),
        "train_pool_rank_lt_5000": int(((clean.hf_split == "train") & (clean.pool_rank < 5000)).sum()),
        "n_words": clean.n_words.describe().round(1).to_dict(),
        "n_sub_sources": int(clean.sub_source.nunique()),
        "files": files,
    }
    (md / "stats.json").write_text(json.dumps(stats, indent=2, default=int), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("per_model", "files")}, indent=1, default=int))
    print(removed.to_string())


if __name__ == "__main__":
    main()
