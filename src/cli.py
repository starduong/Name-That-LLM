"""Điểm vào dòng lệnh: python -m src.cli <stage> [...]

  download              tải dữ liệu (kagglehub) + data/raw/SOURCES.md
  data                  giai đoạn 1: all/official/pool.parquet + data_card.md + splits
  eda                   giai đoạn 3: chạy notebook 02_eda
  train MODEL [...]     giai đoạn 4: run_cv cho từng mô hình (hoặc 'all' / 'cpu')
  ablations [E1 ...]    thí nghiệm E1–E9
  ensemble              T8
  eval [--final]        giai đoạn 5; --final mở Test-Official MỘT LẦN
  report                sinh reports/final_report.md
  notebooks             chạy lại 4 notebook theo thứ tự
  gpucheck [MODEL ...]  thử nhanh các mô hình GPU (vài bước train + lưu/nạp) và ước lượng thời gian
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _s in (sys.stdout, sys.stderr):  # console Windows mặc định cp1252
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

CPU_MODELS = ["random", "majority", "style_lr", "style_lgbm", "char_lr", "word_svc", "nbsvm",
              "char_lr_pool", "word_svc_pool", "nbsvm_pool", "embed_mpnet", "hierarchical"]
GPU_MODELS = ["embed_e5", "embed_qwen3", "deberta_base", "deberta_large", "lora_qwen_kaggle", "lora_qwen"]
GPU_MODELS_KAGGLE = ["deberta_base", "deberta_large", "embed_mpnet", "embed_e5", "embed_qwen3", "lora_qwen_kaggle"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="src.cli")
    ap.add_argument("stage")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)

    if a.stage == "download":
        from src.data.loaders import download_all

        print(download_all(force=a.force))
    elif a.stage == "data":
        from src.data.build import build

        build(n_jobs=a.jobs)
    elif a.stage == "train":
        from src.train import run_cv

        names = a.args or ["char_lr"]
        if names == ["all"]:
            names = CPU_MODELS + GPU_MODELS
        elif names == ["cpu"]:
            names = CPU_MODELS
        from src.utils.io import record_failure

        failed = []
        for n in names:  # mỗi mô hình độc lập: một mô hình lỗi không chặn các mô hình sau
            try:
                run_cv(n, force=a.force)
                record_failure(n, None)
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                record_failure(n, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
                failed.append(n)
                from src.train import _free_gpu

                _free_gpu()
        if failed:
            print(f"[train] LỖI ở: {failed} (chi tiết: artifacts/failures/)")
            sys.exit(1)
    elif a.stage == "ablations":
        from src.experiments.ablations import run_ablations

        run_ablations(a.args or None)
    elif a.stage == "ensemble":
        from src.models.ensemble import run_ensemble

        run_ensemble()
    elif a.stage == "eval":
        from src.eval.final import run_eval

        run_eval(final=a.final)
    elif a.stage == "report":
        from src.report.final_report import write_final_report

        write_final_report()
    elif a.stage == "gpucheck":
        from src.utils.gpucheck import gpu_check

        gpu_check(a.args or GPU_MODELS_KAGGLE)
    elif a.stage in ("eda", "notebooks"):
        from src.utils.notebooks import run_notebooks

        run_notebooks(["02_eda"] if a.stage == "eda" else None)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
