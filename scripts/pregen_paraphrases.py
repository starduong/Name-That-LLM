"""Sinh trước bản paraphrase (LLM cục bộ qwen3:8b qua Ollama — không thuộc 18 lớp) cho mẫu phân tầng
4 đoạn/lớp của Test-OOD và Test-Official. Chỉ biến đổi văn bản, KHÔNG chấm điểm -> không 'mở' test.
Kết quả cache ở artifacts/cache/paraphrases.parquet và được dùng lại bởi `src.cli eval`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.robustness import paraphrase_subset  # noqa: E402
from src.utils.io import load_dev_test_ood_pool  # noqa: E402

if __name__ == "__main__":
    dev, test, ood, _ = load_dev_test_ood_pool()
    for name, df in (("ood", ood), ("test", test)):
        sub = paraphrase_subset(df, name, per_class=4)
        print(name, "xong:", len(sub), "đoạn")
