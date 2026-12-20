"""Kiểm tra độ bền (mục 6.4): đoạn ngắn, đổi dấu câu, diễn đạt lại (paraphrase), hiệu chỉnh."""

from __future__ import annotations

import json
import re
import time
import urllib.request

import pandas as pd

from src.config import ARTIFACTS
from src.eval.metrics import evaluate
from src.features import textops

PARAPHRASE_CACHE = ARTIFACTS / "cache" / "paraphrases.parquet"
PARAPHRASE_PROMPT = (
    "Paraphrase the following paragraph in your own words. Keep the meaning and roughly the same "
    "length, write a single paragraph, and output only the paraphrased paragraph.\n\n{text}"
)

PERTURBATIONS = {
    "original": None,
    "first_32_words": textops.first_n_words(32),
    "first_64_words": textops.first_n_words(64),
    "first_128_words": textops.first_n_words(128),
    "ascii_punct": textops.ascii_punct,
}


def perturb(df: pd.DataFrame, fn) -> pd.DataFrame:
    if fn is None:
        return df
    out = df.copy()
    out["text"] = [fn(t) for t in df.text]
    return out


def robustness_table(models: dict, df: pd.DataFrame, set_name: str) -> pd.DataFrame:
    """models: {tên: mô hình đã fit (có predict_proba)}. Trả về BA theo (mô hình, biến đổi)."""
    rows = []
    for pname, fn in PERTURBATIONS.items():
        d = perturb(df, fn)
        for mname, m in models.items():
            p = m.predict_proba(d)
            rows.append(
                {
                    "set": set_name,
                    "model": mname,
                    "perturbation": pname,
                    "balanced_acc": evaluate(df.model, p)["balanced_acc"],
                }
            )
    t = pd.DataFrame(rows)
    base = t[t.perturbation == "original"].set_index("model").balanced_acc
    t["delta"] = t.balanced_acc - t.model.map(base)
    return t


# ----------------------------------------------------------------- paraphrase qua Ollama (LLM cục bộ)
def ollama_available(host: str = "http://localhost:11434", timeout: float = 5) -> list[str]:
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.load(r)["models"]]
    except Exception:  # noqa: BLE001
        return []


def _ollama_generate(text: str, model: str, host: str, timeout: float = 600) -> str:
    body = {
        "model": model,
        "prompt": PARAPHRASE_PROMPT.format(text=text),
        "stream": False,
        "think": False,
        "options": {"temperature": 0.7, "seed": 42, "num_predict": 512},
    }
    req = urllib.request.Request(
        f"{host}/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)["response"]
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    return out


HF_PARAPHRASER = "microsoft/Phi-3.5-mini-instruct"  # Microsoft: không thuộc 18 lớp / 6 hãng


def _hf_paraphrase(texts: list[str], model_name: str = HF_PARAPHRASER, batch_size: int = 8) -> list[str]:
    """Paraphrase bằng LLM HF trên GPU (dùng trên Kaggle, nơi không có Ollama)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    from src.models.hf_classifier import from_pretrained_compat

    gpu = torch.cuda.device_count() - 1  # GPU cuối (GPU0 đang giữ các classifier khi đánh giá độ bền)
    m = from_pretrained_compat(AutoModelForCausalLM, model_name, dtype=torch.float16, device_map={"": gpu}).eval()
    torch.manual_seed(42)
    out = []
    for i in range(0, len(texts), batch_size):
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": PARAPHRASE_PROMPT.format(text=t)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for t in texts[i : i + batch_size]
        ]
        enc = tok(chats, return_tensors="pt", padding=True).to(m.device)
        with torch.no_grad():
            gen = m.generate(
                **enc, max_new_tokens=400, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.pad_token_id
            )
        out += [tok.decode(g[enc["input_ids"].shape[1] :], skip_special_tokens=True).strip() for g in gen]
        print(f"[paraphrase-hf] {min(i + batch_size, len(texts))}/{len(texts)}")
    del m
    torch.cuda.empty_cache()
    return out


def paraphrase_subset(
    df: pd.DataFrame,
    set_name: str,
    per_class: int = 4,
    model: str = "qwen3:8b",
    host: str = "http://localhost:11434",
    seed: int = 42,
    backend: str = "auto",
) -> pd.DataFrame:
    """Paraphrase một mẫu phân tầng (per_class đoạn/lớp). Kết quả được cache theo uid.
    backend: 'ollama' (LLM cục bộ), 'hf' (GPU, Phi-3.5-mini), 'auto' = ollama nếu có, không thì hf nếu có CUDA."""
    sub = df.groupby("model", group_keys=False).apply(lambda g: g.sample(min(per_class, len(g)), random_state=seed))
    if backend == "auto":
        if ollama_available(host):
            backend = "ollama"
        else:
            import torch

            backend = "hf" if torch.cuda.is_available() else "none"
    if backend == "hf":
        model = HF_PARAPHRASER
    cache = (
        pd.read_parquet(PARAPHRASE_CACHE)
        if PARAPHRASE_CACHE.exists()
        else pd.DataFrame(columns=["uid", "set", "paraphraser", "text_para", "seconds"])
    )
    todo = sub[~sub.uid.isin(cache[cache.paraphraser == model].uid)]
    if len(todo) and backend == "none":
        raise RuntimeError("Không có Ollama (http://localhost:11434) và không có GPU cho paraphrase HF.")
    if len(todo) and backend == "hf":
        t0 = time.time()
        paras = _hf_paraphrase(todo.text.tolist(), model)
        new = pd.DataFrame(
            {
                "uid": todo.uid.to_numpy(),
                "set": set_name,
                "paraphraser": model,
                "text_para": paras,
                "seconds": (time.time() - t0) / len(todo),
            }
        )
        cache = pd.concat([cache, new], ignore_index=True)
        cache.to_parquet(PARAPHRASE_CACHE, index=False)
        todo = todo.iloc[0:0]
    for i, r in enumerate(todo.itertuples()):
        t0 = time.time()
        para = _ollama_generate(r.text, model, host)
        cache = pd.concat(
            [
                cache,
                pd.DataFrame(
                    [
                        {
                            "uid": r.uid,
                            "set": set_name,
                            "paraphraser": model,
                            "text_para": para,
                            "seconds": time.time() - t0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        cache.to_parquet(PARAPHRASE_CACHE, index=False)
        print(f"[paraphrase] {set_name} {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)")
    c = cache[cache.paraphraser == model].drop_duplicates("uid", keep="last").set_index("uid")
    sub = sub[sub.uid.isin(c.index)].copy()
    sub["text_para"] = sub.uid.map(c.text_para)
    return sub


def paraphrase_table(models: dict, sub: pd.DataFrame, set_name: str) -> pd.DataFrame:
    rows = []
    para = sub.assign(text=sub.text_para)
    for mname, m in models.items():
        a = evaluate(sub.model, m.predict_proba(sub))
        b = evaluate(sub.model, m.predict_proba(para))
        rows.append(
            {
                "set": set_name,
                "model": mname,
                "n": len(sub),
                "ba_original": a["balanced_acc"],
                "ba_paraphrased": b["balanced_acc"],
                "family_acc_original": a["family_acc"],
                "family_acc_paraphrased": b["family_acc"],
            }
        )
    t = pd.DataFrame(rows)
    t["delta"] = t.ba_paraphrased - t.ba_original
    return t
