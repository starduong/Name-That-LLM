"""Theo dõi thí nghiệm: ghi lên MLflow (backend SQLite ./mlflow.db) nếu có, và luôn ghi artifacts/runs.jsonl."""
from __future__ import annotations

import json
import os
import subprocess
import time

from src.config import ARTIFACTS, ROOT

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def log_run(run_name: str, params: dict, metrics: dict, fold_metrics: list[dict] | None = None,
            experiment: str = "name-that-llm") -> None:
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "run": run_name, "commit": git_commit(),
           "params": params, "metrics": metrics, "fold_metrics": fold_metrics or []}
    with open(ARTIFACTS / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
    try:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("commit", rec["commit"])
            flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()}
            mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if isinstance(v, (int, float)) and v == v})
            for i, fm in enumerate(fold_metrics or []):
                mlflow.log_metrics({k: float(v) for k, v in fm.items() if isinstance(v, (int, float))}, step=i)
    except Exception as e:  # noqa: BLE001
        print(f"[tracking] MLflow bỏ qua: {e}")
