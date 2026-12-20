"""Chạy notebook theo thứ tự bằng nbconvert (kernel của .venv)."""
from __future__ import annotations

import os

from src.config import ROOT

ORDER = ["01_build_data", "02_eda", "03_train", "04_evaluate"]


def run_notebooks(names: list[str] | None = None, timeout: int = 6 * 3600, kernel: str = "ntl") -> None:
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # kernelspec "ntl" được cài bằng `ipykernel install --sys-prefix` vào .venv/share/jupyter
    venv_share = str(ROOT / ".venv" / "share" / "jupyter")
    os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None, [venv_share, os.environ.get("JUPYTER_PATH")]))
    for n in names or ORDER:
        path = ROOT / "notebooks" / f"{n}.ipynb"
        print(f"[notebooks] chạy {path.name} ...")
        nb = nbformat.read(path, as_version=4)
        ep = ExecutePreprocessor(timeout=timeout, kernel_name=kernel)
        ep.preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
        nbformat.write(nb, path)
        print(f"[notebooks] xong {path.name}")
