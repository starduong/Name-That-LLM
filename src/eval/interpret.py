"""Diễn giải mô hình (mục 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.labels import LABELS


def linear_top_features(model, k: int = 12) -> pd.DataFrame:
    """Top hệ số dương cho từng lớp của CharLR (n-gram nào 'bỏ phiếu' cho từng mô hình)."""
    names = np.array(model.vec.get_feature_names_out())
    coef = model.clf.coef_
    rows = []
    for ci, cls in enumerate(model.clf.classes_):
        top = np.argsort(-coef[ci])[:k]
        rows.append({"model": LABELS[cls], "top_ngrams": " | ".join(repr(names[j])[1:-1] for j in top)})
    return pd.DataFrame(rows)


def shap_style(model, df: pd.DataFrame, n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Mean |SHAP| theo (đặc trưng, lớp) cho StyleModel với LightGBM."""
    import shap

    sub = df.sample(min(n, len(df)), random_state=seed)
    X = model._X(sub)
    expl = shap.TreeExplainer(model.clf)
    sv = expl.shap_values(X)
    if isinstance(sv, list):  # list (n_class) x (n, f)
        arr = np.stack(sv, axis=-1)
    else:
        arr = np.asarray(sv)  # (n, f, n_class)
    mean_abs = np.abs(arr).mean(0)  # (f, n_class)
    cols = [LABELS[c] for c in model.clf.classes_]
    return pd.DataFrame(mean_abs, index=X.columns, columns=cols)


def gradient_x_input(model_dir: str, texts: list[str], max_len: int = 256) -> list[list[tuple[str, float]]]:
    """Attribution token (gradient × input trên embedding) cho classifier transformer đã lưu.
    Dùng cho T5/T6 khi đã train trên GPU. Điểm được chuẩn hoá trong từng đoạn (chia cho max |điểm|) về [-1, 1]:
    giá trị thô rất nhỏ (~1e-3) nên in 2 chữ số thập phân sẽ toàn 0."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForSequenceClassification.from_pretrained(model_dir).float().eval()
    out = []
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=max_len)
        emb = m.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
        logits = m(inputs_embeds=emb, attention_mask=enc["attention_mask"]).logits
        logits[0, logits.argmax()].backward()
        score = (emb.grad * emb).sum(-1)[0].detach().numpy()
        toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
        special = set(tok.all_special_tokens)
        keep = np.array([t not in special for t in toks])
        score = score[keep]  # bỏ [CLS]/[SEP] rồi mới chuẩn hoá
        score = score / max(float(np.abs(score).max(initial=0.0)), 1e-12)
        out.append(list(zip([t for t, k in zip(toks, keep) if k], score.tolist())))
    return out
