import os as _os
import sys as _sys

_os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _s in (_sys.stdout, _sys.stderr):  # console Windows mặc định cp1252 -> in được tiếng Việt
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
