import time
from contextlib import contextmanager

import psutil


def peak_mem_gb() -> float:
    """Bộ nhớ đỉnh của tiến trình (GB). Windows: peak working set; Linux: ru_maxrss."""
    p = psutil.Process()
    mi = p.memory_info()
    peak = getattr(mi, "peak_wset", None)
    if peak is None:
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        except Exception:  # noqa: BLE001
            peak = mi.rss
    gpu = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.max_memory_allocated() / 1e9
    except ImportError:
        pass
    return round(max(peak / 1e9, gpu), 3)


@contextmanager
def timer(name: str = "", verbose: bool = True):
    t0 = time.perf_counter()
    box = {}
    yield box
    box["s"] = time.perf_counter() - t0
    if verbose:
        print(f"[{name}] {box['s']:.1f}s")
