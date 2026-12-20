"""E1–E9 (mục 5.2). Chỉ chạy CV trên phần dev; không đụng Test-Official."""

from __future__ import annotations

import copy
import traceback

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import ARTIFACTS, data_config, load_yaml, model_config
from src.data.grouping import content_vectorizer, group_centroids
from src.eval.bootstrap import bootstrap_ba
from src.eval.group_mode import hungarian_proba
from src.eval.metrics import evaluate
from src.train import run_cv
from src.utils.io import has_pred, load_dev_test_ood_pool, load_pred, load_processed, record_failure

OUT = ARTIFACTS / "ablations.csv"


def _record(exp: str, variant: str, res: dict, extra: dict | None = None) -> dict:
    fm = res["fold_metrics"]
    return {
        "experiment": exp,
        "variant": variant,
        "cv_ba_mean": fm.balanced_acc.mean(),
        "cv_ba_std": fm.balanced_acc.std(ddof=1),
        "oof_ba": res["overall"]["balanced_acc"],
        "ci_low": res["ci"]["ci_low"],
        "ci_high": res["ci"]["ci_high"],
        "family_acc": res["overall"]["family_acc"],
        "within_family_acc": res["overall"]["within_family_acc"],
        "log_loss": res["overall"]["log_loss"],
        "n_train_fold0": int(fm.n_train.iloc[0]),
        **(extra or {}),
    }


def _cv(cfg, data):
    return run_cv(cfg["name"], cfg=cfg, data=data, save=False, run_full=False, force=True, verbose=False)


def _save(rows: list[dict], exp: str) -> pd.DataFrame:
    new = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        new = pd.concat([old[old.experiment != exp], new], ignore_index=True)
    new.to_csv(OUT, index=False)
    print(new[new.experiment == exp].to_string(index=False))
    return new


def e_transform(exp: str, spec: dict, base: str, data) -> list[dict]:
    rows = []
    for v, tr in spec["variants"].items():
        cfg = copy.deepcopy(model_config(base))
        cfg["text_transform"] = tr
        rows.append(_record(exp, v, _cv(cfg, data)))
    return rows


def e2_stopwords(spec, base, data):
    rows = []
    for v, sw in spec["variants"].items():
        cfg = copy.deepcopy(model_config(base))
        cfg.setdefault("params", {})["stop_words"] = sw
        rows.append(_record("E2", v, _cv(cfg, data)))
    return rows


def e3_pool_size(spec, base, data):
    rows = []
    for n in spec["pool_n"]:
        cfg = copy.deepcopy(model_config(base))
        cfg["pool_n"] = n
        rows.append(_record("E3", str(n), _cv(cfg, data), {"pool_n": str(n)}))
    return rows


def _raw_pool_extras(dev: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Các đoạn bị loại CHỈ vì bộ lọc chất lượng (độ dài, trùng, nhãn mâu thuẫn, nhãn proxy yếu).
    Vẫn áp lọc rò rỉ (cosine ≥ 0.85 với official) và tính liên kết chủ đề để loại theo fold."""
    allp = load_processed("all")
    quality = {"length", "duplicate", "label_conflict", "weak_label_proxy"}
    ex = allp[
        (allp.source != "official")
        & allp.drop_reason.isin(quality)
        & allp.model.notna()
        & allp.n_words.between(20, 400)
    ].copy()
    off = pd.concat([dev, test])
    # rò rỉ
    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, stop_words="english", max_features=300_000, dtype=np.float32
    ).fit(pd.concat([off.text, ex.text.sample(min(60_000, len(ex)), random_state=42)]))
    off_mat = normalize(vec.transform(off.text))
    mc = np.zeros(len(ex), np.float32)
    for s in range(0, len(ex), 20_000):
        mc[s : s + 20_000] = (
            (normalize(vec.transform(ex.text.iloc[s : s + 20_000])) @ off_mat.T).max(1).toarray().ravel()
        )
    ex = ex[mc < data_config()["leakage"]["max_cos_official"]]
    # liên kết chủ đề
    cv = content_vectorizer().fit(pd.concat([off.text, ex.text.sample(min(60_000, len(ex)), random_state=42)]))
    C, pids = group_centroids(cv.transform(off.text), off.prompt_id.to_numpy())
    link, sim = [], []
    for s in range(0, len(ex), 20_000):
        S = (normalize(cv.transform(ex.text.iloc[s : s + 20_000])) @ C.T).toarray()
        j = S.argmax(1)
        link.append(pids[j])
        sim.append(S[np.arange(len(j)), j])
    ex["off_link"] = np.concatenate(link)
    ex["off_sim"] = np.concatenate(sim)
    ex["prompt_id"] = ex["prompt_id"].fillna(ex["uid"])
    test_prompts = set(test.prompt_id)
    ex = ex[~(ex.off_link.isin(test_prompts) & (ex.off_sim >= data_config()["grouping"]["official_link_sim"]))]
    return ex


def e4_filter(spec, base, data):
    dev, test, ood, pool = data
    n = int(spec["pool_n"])
    cfg = copy.deepcopy(model_config(base))
    cfg["pool_n"] = n
    rows = [_record("E4", "filtered_pipeline", _cv(cfg, data), {"pool_n": n})]
    extras = _raw_pool_extras(dev, test)
    raw = pd.concat([pool, extras], ignore_index=True)
    raw = raw.sample(frac=1.0, random_state=42)
    raw["pool_rank"] = raw.groupby("model").cumcount()  # lấy ngẫu nhiên, không phân tầng theo prompt
    rows.append(
        _record("E4", "unfiltered", _cv(cfg, (dev, test, ood, raw)), {"pool_n": n, "n_extra_rows": len(extras)})
    )
    return rows


def e7_first_n(spec, base, data):
    rows = []
    for n in spec["first_n_words"]:
        cfg = copy.deepcopy(model_config(base))
        cfg["first_n_words"] = n
        rows.append(_record("E7", str(n or "full"), _cv(cfg, data), {"first_n_words": n or 0}))
    return rows


def e8_hierarchy(spec, data):
    dev = data[0]
    rows = []
    for v in ("flat", "hierarchical"):
        name = spec[v]
        if not has_pred("oof", name):
            print(f"[E8] chưa có OOF của {name} -> chạy `python -m src.cli train {name}` trước")
            continue
        p, u = load_pred("oof", name)
        p = p[pd.Series(np.arange(len(u)), index=u).reindex(dev.uid).to_numpy()]
        m = evaluate(dev.model, p)
        ci = bootstrap_ba(dev.model.to_numpy(), p, dev.prompt_id.to_numpy())
        rows.append(
            {
                "experiment": "E8",
                "variant": f"{v}:{name}",
                "oof_ba": m["balanced_acc"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "family_acc": m["family_acc"],
                "within_family_acc": m["within_family_acc"],
                "log_loss": m["log_loss"],
            }
        )
    return rows


def e9_group(data):
    dev = data[0]
    res = pd.read_csv(ARTIFACTS / "results.csv")
    rows = []
    for name in res.run_id:
        if not has_pred("oof", name) or name in ("random", "majority"):
            continue
        p, u = load_pred("oof", name)
        p = p[pd.Series(np.arange(len(u)), index=u).reindex(dev.uid).to_numpy()]
        ind = evaluate(dev.model, p)["balanced_acc"]
        grp = evaluate(dev.model, hungarian_proba(p, dev.prompt_id.to_numpy()))["balanced_acc"]
        rows.append(
            {"experiment": "E9", "variant": name, "oof_ba": ind, "oof_ba_group_hungarian": grp, "gain": grp - ind}
        )
    return rows


def run_ablations(which: list[str] | None = None) -> pd.DataFrame:
    spec = load_yaml("configs/experiments.yaml")
    which = which or ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]
    data = load_dev_test_ood_pool()
    out = None
    failed = []
    for e in which:
        print(f"===== {e}: {spec[e]['question']}")
        try:  # một thí nghiệm lỗi không chặn các thí nghiệm sau
            rows = _run_one(e, spec, data)
            record_failure(f"ablation_{e}", None)
        except Exception as ex:  # noqa: BLE001
            traceback.print_exc()
            record_failure(f"ablation_{e}", f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}")
            failed.append(e)
            continue
        if rows:
            out = _save(rows, e)
    if failed:
        raise RuntimeError(f"Thí nghiệm lỗi: {failed} (chi tiết: artifacts/failures/)")
    return out


def _run_one(e, spec, data):
    runners = {
        "E1": lambda: e_transform(e, spec[e], spec["base_official"], data),
        "E5": lambda: e_transform(e, spec[e], spec["base_official"], data),
        "E6": lambda: e_transform(e, spec[e], spec["base_official"], data),
        "E2": lambda: e2_stopwords(spec[e], spec["base_word"], data),
        "E3": lambda: e3_pool_size(spec[e], spec["base_pool"], data),
        "E4": lambda: e4_filter(spec[e], spec["base_pool"], data),
        "E7": lambda: e7_first_n(spec[e], spec["base_official"], data),
        "E8": lambda: e8_hierarchy(spec[e], data),
        "E9": lambda: e9_group(data),
    }
    if e not in runners:
        raise ValueError(e)
    return runners[e]()
