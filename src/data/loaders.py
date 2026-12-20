"""Bước 1: tải và nạp từng nguồn về schema thống nhất (dạng dài).

Mỗi hàm load_<source>() trả về DataFrame có ít nhất các cột:
uid, text, model_raw, prompt_text, native_group, source  (+ cột phụ tuỳ nguồn).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW, ROOT, data_config

PROMPT_TEXT_EVIDENCE = {"prompt_text", "own_bank", "own_text", "other_text"}


# --------------------------------------------------------------------------- tải dữ liệu
def _copy_tree(src: Path, dst: Path, patterns: list[str]) -> list[str]:
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for pat in patterns:
        for f in src.glob(pat):
            target = dst / f.name
            if not target.exists() or target.stat().st_size != f.stat().st_size:
                shutil.copy2(f, target)
            copied.append(f.name)
    return copied


def download_all(force: bool = False) -> pd.DataFrame:
    """Tải các nguồn qua kagglehub, chép vào data/raw/<source>/ và ghi SOURCES.md."""
    import kagglehub

    cfg = data_config()["sources"]
    rows = []
    for name in ("open_pool", "corpus", "instyle"):
        c = cfg[name]
        dst = ROOT / c["local_dir"]
        marker = dst / ".downloaded"
        if marker.exists() and not force:
            rows.append(
                {
                    "source": name,
                    "handle": c["kaggle_dataset"],
                    "version": marker.read_text().strip(),
                    "status": "cached",
                }
            )
            continue
        path = Path(kagglehub.dataset_download(c["kaggle_dataset"]))
        version = path.name  # .../versions/<n>
        patterns = {
            "open_pool": ["ntl_open_pool.parquet", "prompts.parquet", "*.csv", "README.md"],
            "corpus": [
                "external_short_wide.parquet",
                "external_row_metadata.parquet",
                "external_cell_metadata.parquet",
                "*.json",
                "*.csv",
                "README.txt",
            ],
            "instyle": ["*.parquet", "*.json", "README.md"],
        }[name]
        _copy_tree(path, dst, patterns)
        marker.write_text(f"v{version} {time.strftime('%Y-%m-%d')}")
        rows.append({"source": name, "handle": c["kaggle_dataset"], "version": f"v{version}", "status": "downloaded"})

    # Dữ liệu chính thức: cần token Kaggle + đã chấp nhận rules của cuộc thi.
    off_dir = ROOT / cfg["official"]["local_dir"]
    off_status = "present" if (off_dir / "train.csv").exists() else "missing"
    if off_status == "missing":
        try:
            p = Path(kagglehub.competition_download(cfg["official"]["kaggle_competition"]))
            _copy_tree(p, off_dir, ["*.csv"])
            off_status = "downloaded" if (off_dir / "train.csv").exists() else "missing"
        except Exception as e:  # noqa: BLE001
            print(
                f"[download] Không tải được dữ liệu chính thức ({type(e).__name__}). "
                "Sẽ dùng official_proxy. Đặt train.csv vào data/raw/official/ hoặc cấu hình "
                "~/.kaggle/kaggle.json rồi chạy lại."
            )
    rows.append(
        {"source": "official", "handle": cfg["official"]["kaggle_competition"], "version": "-", "status": off_status}
    )
    df = pd.DataFrame(rows)
    _write_sources_md(df)
    return df


def _write_sources_md(df: pd.DataFrame) -> None:
    lines = [
        "# Nguồn dữ liệu",
        "",
        "Dataset cộng đồng có thể bị cập nhật; bảng dưới ghi phiên bản và ngày tải.",
        "",
        "| Nguồn | Kaggle handle | Phiên bản / ngày tải | Trạng thái |",
        "|---|---|---|---|",
    ]
    for r in df.itertuples():
        lines.append(f"| {r.source} | `{r.handle}` | {r.version} | {r.status} |")
    lines += ["", "Dữ liệu gốc không được commit (xem .gitignore). Chạy `python -m src.cli download`."]
    (RAW / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- loaders
KAGGLE_INPUT = Path("/kaggle/input")


def find_file(local_dir: str, filename: str, hint: str | None = None) -> Path | None:
    """Tìm file trong data/raw/<nguồn>/ trước, sau đó trong /kaggle/input/** (khi chạy trên Kaggle).
    `hint`: chuỗi phải có trong đường dẫn (vd. 'name-that-llm' cho train.csv của cuộc thi)."""
    d = ROOT / local_dir
    if (d / filename).exists():
        return d / filename
    if KAGGLE_INPUT.exists():
        for f in sorted(KAGGLE_INPUT.rglob(filename)):
            if hint is None or hint in str(f):
                return f
    return None


def _pick(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


def load_official() -> pd.DataFrame | None:
    """train.csv của cuộc thi. Trả về None nếu chưa có."""
    c = data_config()["sources"]["official"]
    f = find_file(c["local_dir"], "train.csv", hint=c["kaggle_competition"])
    if f is None:
        return None
    print(f"[load_official] dùng {f}")
    raw = pd.read_csv(f, keep_default_na=False)
    tcol = _pick(raw.columns, ["text", "response", "passage", "answer", "output"])
    lcol = _pick(raw.columns, ["model", "label", "llm", "target", "author"])
    pcol = _pick(raw.columns, ["prompt_id", "group", "prompt_group", "prompt"])
    icol = _pick(raw.columns, ["id", "row_id", "uid"])
    if tcol is None or lcol is None:
        raise ValueError(f"Không nhận ra cột của train.csv: {list(raw.columns)}")
    ids = raw[icol].astype(str) if icol else pd.Series(np.arange(len(raw)).astype(str))
    return pd.DataFrame(
        {
            "uid": "official_" + ids,
            "text": raw[tcol].astype(str),
            "model_raw": raw[lcol].astype(str),
            "prompt_text": None,
            "native_group": "off_" + (raw[pcol].astype(str) if pcol else ids),
            "source": "official",
        }
    )


def load_open_pool() -> pd.DataFrame:
    d = find_file(data_config()["sources"]["open_pool"]["local_dir"], "ntl_open_pool.parquet").parent
    cols = [
        "id",
        "text",
        "model",
        "prompt_canon",
        "prompt_evidence",
        "source_dataset",
        "w",
        "flag_kb_proxy_after_ruling",
        "flag_near_train_prompt",
        "flag_train_prompt_regen",
        "flag_gemini37_routing_risk",
        "max_cos_train",
    ]
    df = pd.read_parquet(d / "ntl_open_pool.parquet", columns=cols)
    prompts = pd.read_parquet(d / "prompts.parquet", columns=["prompt_canon", "prompt_text"])
    df = df.merge(prompts, on="prompt_canon", how="left")
    has_pt = (
        df.prompt_evidence.isin(PROMPT_TEXT_EVIDENCE)
        & df.prompt_text.notna()
        & (df.prompt_text.fillna("").str.len() > 10)
    )
    # File gốc có một số `id` bị trùng (các dòng khác nhau được nối thêm ở bản v23) -> thêm hậu tố cho uid duy nhất.
    rid = df["id"].astype(str)
    k = rid.groupby(rid).cumcount()
    uid = "open_pool_" + rid + np.where(k > 0, "_dup" + k.astype(str), "")
    return pd.DataFrame(
        {
            "uid": uid,
            "text": df["text"].astype(str),
            "model_raw": df["model"],
            "prompt_text": df["prompt_text"].where(has_pt, None),
            # prompt_canon rỗng = không rõ prompt -> mỗi dòng là một đơn vị riêng (gom cụm theo nội dung sau)
            "native_group": np.where(
                df["prompt_canon"].fillna("").str.len() > 0,
                "op_" + df["prompt_canon"].fillna("").astype(str),
                "op_row_" + df["id"].astype(str),
            ),
            "source": "open_pool",
            "sub_source": df["source_dataset"],
            "pool_w": df["w"].astype(float),
            "flag_kb_proxy": df["flag_kb_proxy_after_ruling"].fillna(False).astype(bool),
            "flag_near_train_prompt": df["flag_near_train_prompt"].fillna(False).astype(bool)
            | df["flag_train_prompt_regen"].fillna(False).astype(bool),
        }
    )


def load_corpus() -> pd.DataFrame:
    """Response Corpus: dạng rộng (id, prompt, 18 cột) -> dạng dài."""
    d = find_file(data_config()["sources"]["corpus"]["local_dir"], "external_short_wide.parquet").parent
    wide = pd.read_parquet(d / "external_short_wide.parquet")
    long = wide.melt(id_vars=["id", "prompt"], var_name="model", value_name="text").dropna(subset=["text"])
    rm = pd.read_parquet(d / "external_row_metadata.parquet")
    rm = rm[rm.view == "short"][["id", "prompt_group_id", "prompt_exact"]]
    long = long.merge(rm, on="id", how="left")
    exact = long.prompt_exact.fillna(False).astype(bool)
    return pd.DataFrame(
        {
            "uid": "corpus_" + long["id"].str.replace("short:", "", regex=False) + "_" + long["model"],
            "text": long["text"].astype(str),
            "model_raw": long["model"],
            "prompt_text": long["prompt"].where(exact, None),
            "native_group": "co_" + long["prompt_group_id"].fillna(long["id"]).astype(str),
            "source": "corpus",
        }
    )


def load_instyle() -> pd.DataFrame:
    f = find_file(data_config()["sources"]["instyle"]["local_dir"], "pool_v1.parquet")
    df = pd.read_parquet(f)
    return pd.DataFrame(
        {
            "uid": "instyle_" + pd.Series(np.arange(len(df))).astype(str),
            "text": df["text"].astype(str),
            "model_raw": df["model"],
            "prompt_text": None,
            "native_group": "is_" + df["prompt_id"].astype(str),
            "source": "instyle",
            "sub_source": df["source"],
        }
    )


def make_official_proxy(
    open_pool: pd.DataFrame, labels: list[str], n_prompts: int, seed: int, min_words: int, max_words: int
) -> tuple[pd.DataFrame, set[str]]:
    """Tạo tập thay thế dữ liệu chính thức khi chưa có train.csv:
    chọn n_prompts nhóm prompt của Open Pool có đủ 18 mô hình (trong khoảng độ dài),
    mỗi (prompt, mô hình) lấy đúng 1 đoạn -> cấu trúc giống 150 x 18 của cuộc thi."""
    nw = open_pool.text.str.split().str.len()
    ok = open_pool[(nw >= min_words) & (nw <= max_words) & open_pool.model_raw.isin(labels) & ~open_pool.flag_kb_proxy]
    n_models = ok.groupby("native_group").model_raw.nunique()
    eligible = n_models[n_models == len(labels)].index.to_numpy()
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(np.sort(eligible), size=min(n_prompts, len(eligible)), replace=False))
    sub = ok[ok.native_group.isin(chosen)]
    sub = sub.sample(frac=1.0, random_state=seed).drop_duplicates(["native_group", "model_raw"])
    proxy = sub[["uid", "text", "model_raw", "native_group"]].copy()
    proxy["uid"] = proxy["uid"].str.replace("open_pool_", "official_proxy_", regex=False)
    proxy["prompt_text"] = None  # như dữ liệu chính thức: không có nội dung prompt
    proxy["native_group"] = "off_" + proxy["native_group"].str.replace("op_", "", regex=False)
    proxy["source"] = "official"
    proxy["is_proxy"] = True
    return proxy.reset_index(drop=True), chosen
