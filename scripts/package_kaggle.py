"""Đóng gói dữ liệu cuối cùng thành một Kaggle Dataset.

    python scripts/package_kaggle.py [--slug name-that-llm-processed] [--no-zip]

Tạo kaggle_upload/<slug>/ gồm:
  processed/{official,pool}.parquet   (nén lại bằng zstd)
  processed/all.parquet               (bảng đầy đủ kèm drop_reason — cần cho E4 và verify_build)
  splits/{folds.csv,test_prompts.txt}
  reports/data_card.md, reports/grouping_threshold_tuning.csv, reports/label_conflict_clusters.csv
  SOURCES.md, README.md, MANIFEST.csv (md5 + số dòng), dataset-metadata.json
và kaggle_upload/<slug>.zip (để tải lên qua giao diện web).
Không chứa thông tin cá nhân; id Kaggle là chỗ trống YOUR_KAGGLE_USERNAME.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def recompress(src: Path, dst: Path) -> int:
    t = pq.read_table(src)
    pq.write_table(t, dst, compression="zstd", compression_level=9, row_group_size=50_000)
    return t.num_rows


README = """# Name That LLM — processed dataset (18-class LLM authorship attribution)

Bộ dữ liệu đã làm sạch / khử trùng lặp / gom nhóm theo prompt / chia tập cho dự án
*Name That LLM*: đoán mô hình nào (trong 18 mô hình) viết một đoạn văn 40–250 từ.

## Tệp
| tệp | nội dung |
|---|---|
| `processed/official.parquet` | {n_off:,} đoạn official ({off_kind}); fold nằm ở `splits/folds.csv`: 0–4 = CV-Official, `-1` = **Test-Official (khoá)** |
| `processed/pool.parquet` | {n_pool:,} đoạn pool (Open Pool, corpus, in-style) đã giữ lại; cột `split` = train / ood / … , `pool_rank` để lấy N đoạn/lớp |
| `processed/all.parquet` | {n_all:,} dòng = toàn bộ dữ liệu trước lọc kèm `keep`, `drop_reason` (dùng cho thí nghiệm E4 và kiểm tra build) |
| `splits/folds.csv`, `splits/test_prompts.txt` | gán fold theo prompt và danh sách prompt của Test-Official |
| `reports/data_card.md` | data card: nguồn, các bước lọc và số dòng sau từng bước, giả định |
| `SOURCES.md` | nguồn gốc dữ liệu thô (Kaggle handle, ngày tải) |
| `MANIFEST.csv` | md5 + số dòng từng tệp |

## Quy tắc dùng
* **Không train / chọn mô hình trên Test-Official (`fold == -1`)**; chỉ mở một lần ở cuối.
* Mọi đánh giá nội bộ phải chia **theo `prompt_id`** (mỗi prompt có đúng một đoạn cho mỗi mô hình;
  chia ngẫu nhiên theo dòng cho kết quả *dưới mức ngẫu nhiên*).
* Văn bản chỉ `strip()` — **không** chuẩn hoá Unicode (em-dash, nháy cong là tín hiệu).

## Giấy phép
Dữ liệu gốc thuộc các bộ dữ liệu cộng đồng liệt kê trong `SOURCES.md`; bản dẫn xuất phát hành theo CC BY-SA 4.0.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="name-that-llm-processed")
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()

    out = ROOT / "kaggle_upload" / a.slug
    if out.exists():
        shutil.rmtree(out)
    (out / "processed").mkdir(parents=True)
    (out / "splits").mkdir()
    (out / "reports").mkdir()

    rows = {}
    for name in ["official", "pool", "all"]:
        src = ROOT / "data" / "processed" / f"{name}.parquet"
        rows[name] = recompress(src, out / "processed" / f"{name}.parquet")
        print(
            f"[pack] {name}: {rows[name]:,} dòng, {src.stat().st_size / 2**20:.0f} MB -> "
            f"{(out / 'processed' / f'{name}.parquet').stat().st_size / 2**20:.0f} MB"
        )
    for f in ["folds.csv", "test_prompts.txt"]:
        shutil.copy2(ROOT / "data" / "splits" / f, out / "splits" / f)
    for f in ["data_card.md", "grouping_threshold_tuning.csv", "label_conflict_clusters.csv"]:
        if (ROOT / "reports" / f).exists():
            shutil.copy2(ROOT / "reports" / f, out / "reports" / f)
    if (ROOT / "data" / "raw" / "SOURCES.md").exists():
        shutil.copy2(ROOT / "data" / "raw" / "SOURCES.md", out / "SOURCES.md")

    off = pq.read_table(out / "processed" / "official.parquet", columns=["is_proxy"]).to_pandas()
    off_kind = (
        "official_proxy dựng từ Open Pool — chưa có train.csv của cuộc thi"
        if off.is_proxy.any()
        else "train.csv chính thức"
    )
    (out / "README.md").write_text(
        README.format(n_off=rows["official"], n_pool=rows["pool"], n_all=rows["all"], off_kind=off_kind),
        encoding="utf-8",
    )
    meta = {
        "title": "Name That LLM - processed",
        "id": f"YOUR_KAGGLE_USERNAME/{a.slug}",
        "licenses": [{"name": "CC-BY-SA-4.0"}],
        "subtitle": "Cleaned, deduplicated, prompt-grouped splits for 18-class LLM attribution",
        "keywords": ["nlp", "text classification"],
    }
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    man = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.csv":
            n = pq.read_metadata(p).num_rows if p.suffix == ".parquet" else ""
            man.append(f"{p.relative_to(out).as_posix()},{p.stat().st_size},{n},{md5(p)}")
    (out / "MANIFEST.csv").write_text("path,bytes,rows,md5\n" + "\n".join(man) + "\n", encoding="utf-8")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"[pack] thư mục {out} — {total / 2**20:.0f} MB")
    if not a.no_zip:
        z = out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_STORED) as zf:  # parquet đã nén zstd
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out).as_posix())
        print(f"[pack] zip {z} — {z.stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
