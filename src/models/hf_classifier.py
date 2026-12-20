"""Vòng huấn luyện chung cho classifier transformer (T5 DeBERTa, T6 LoRA LLM).

- fp16 trên GPU (T4 KHÔNG hỗ trợ bf16 — chỉ dùng bf16 khi GPU hỗ trợ và cấu hình yêu cầu).
- Cross-entropy có trọng số theo sample_weight (official = 3, pool = 1).
- Warmup tuyến tính 10%, lưu checkpoint mỗi epoch để chịu được ngắt phiên Colab/Kaggle.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.labels import N_CLASSES
from src.models.base import BaseModel, SkipModel


def from_pretrained_compat(cls, name, dtype=None, **kw):
    """transformers mới dùng `dtype=`, bản cũ (< 4.56) dùng `torch_dtype=`."""
    if dtype is None:
        return cls.from_pretrained(name, **kw)
    try:
        return cls.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:
        return cls.from_pretrained(name, torch_dtype=dtype, **kw)


def disable_old_torchao():
    """peft >= 0.17 ném ImportError nếu có torchao cũ (Kaggle cài sẵn torchao 0.10) dù không dùng tới.
    Ta không dùng torchao -> báo cho peft là không có."""
    try:
        import peft.import_utils as iu

        try:
            iu.is_torchao_available()
        except ImportError:
            iu.is_torchao_available = lambda: False
            import peft.tuners.lora.torchao as lt

            lt.is_torchao_available = lambda: False
            print("[lora] bỏ qua torchao cũ không tương thích")
    except Exception:  # noqa: BLE001
        pass


def trainable_to_fp32(model) -> int:
    """GradScaler không unscale được gradient fp16 -> mọi tham số được train phải là fp32."""
    import torch

    n = 0
    for prm in model.parameters():
        if prm.requires_grad and prm.dtype != torch.float32:
            prm.data = prm.data.float()
            n += 1
    return n


def require_torch_device(allow_cpu: bool):
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise SkipModel("Cần GPU (CUDA). Chạy trên Kaggle/Colab, hoặc đặt allow_cpu: true để smoke-test.")


class _DS:
    def __init__(self, enc, y, w):
        self.enc, self.y, self.w = enc, y, w

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "labels": int(self.y[i]),
            "weight": float(self.w[i]),
        }


class HFClassifier(BaseModel):
    name = "hf"

    # ---- được lớp con override
    def build_model(self, device):
        raise NotImplementedError

    def build_tokenizer(self, source=None):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(source or self.params["model_name"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok

    # ---- chung
    def _collate(self, batch):
        import torch

        L = max(len(b["input_ids"]) for b in batch)
        pad = self.tok.pad_token_id
        side = getattr(self.tok, "padding_side", "right")
        ids, am = [], []
        for b in batch:
            n = L - len(b["input_ids"])
            if side == "left":
                ids.append([pad] * n + b["input_ids"])
                am.append([0] * n + b["attention_mask"])
            else:
                ids.append(b["input_ids"] + [pad] * n)
                am.append(b["attention_mask"] + [0] * n)
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(am),
            "labels": torch.tensor([b["labels"] for b in batch]),
            "weight": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
        }

    def _encode(self, df):
        return self.tok(self.texts(df), truncation=True, max_length=self.params.get("max_len", 256))

    def _train_stage(self, df: pd.DataFrame, epochs: float, lr: float, tag: str):
        import torch
        from torch.utils.data import DataLoader
        from transformers import get_linear_schedule_with_warmup

        p = self.params
        ds = _DS(self._encode(df), self.y(df), self.w(df))
        dl = DataLoader(
            ds,
            batch_size=p.get("batch_size", 8),
            shuffle=True,
            collate_fn=self._collate,
            generator=torch.Generator().manual_seed(42),
        )
        accum = p.get("grad_accum", 1)
        steps = math.ceil(len(dl) * epochs / accum)
        if p.get("max_steps"):
            steps = min(steps, p["max_steps"])
        trainable_to_fp32(self.model)
        params = [x for x in self.model.parameters() if x.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=p.get("weight_decay", 0.01))
        sch = get_linear_schedule_with_warmup(opt, int(p.get("warmup", 0.1) * steps), steps)
        use_amp = self.device.type == "cuda" and p.get("fp16", True)
        amp_dtype = torch.bfloat16 if (p.get("bf16") and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
        self.model.train()
        step, t0 = 0, time.time()
        self.step_times = []
        while step < steps:
            for i, b in enumerate(dl):
                b = {k: v.to(self.device) for k, v in b.items()}
                with torch.autocast(self.device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), b["labels"], reduction="none")
                loss = (loss * b["weight"]).sum() / b["weight"].sum() / accum
                scaler.scale(loss).backward()
                if (i + 1) % accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sch.step()
                    step += 1
                    self.step_times.append(time.time())
                    if step % 50 == 0:
                        print(
                            f"[{self.name}:{tag}] step {step}/{steps} loss {loss.item() * accum:.4f} "
                            f"({time.time() - t0:.0f}s)"
                        )
                    if step >= steps:
                        break
            if p.get("checkpoint_dir"):
                self.save(Path(p["checkpoint_dir"]) / f"{tag}_last")

    def fit(self, train_df, valid_df=None):
        self.device = require_torch_device(self.params.get("allow_cpu", False))
        self.tok = self.build_tokenizer()
        self.model = self.build_model(self.device)
        p = self.params
        stages = p.get("stages")
        if stages:  # vd. LoRA: giai đoạn 1 trên pool, giai đoạn 2 trên official
            for st in stages:
                sub = train_df[train_df.source.isin(st["sources"])] if st.get("sources") else train_df
                if len(sub):
                    self._train_stage(sub, st.get("epochs", 1), st.get("lr", p.get("lr", 2e-5)), st["name"])
        else:
            self._train_stage(train_df, p.get("epochs", 2), p.get("lr", 2e-5), "main")
        return self

    def predict_proba(self, df):
        import torch
        from torch.utils.data import DataLoader

        self.model.eval()
        ds = _DS(self._encode(df), np.zeros(len(df), int), np.ones(len(df)))
        dl = DataLoader(ds, batch_size=self.params.get("eval_batch_size", 32), collate_fn=self._collate)
        out = []
        use_amp = self.device.type == "cuda"
        with torch.no_grad():
            for b in dl:
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
                    lg = self.model(
                        input_ids=b["input_ids"].to(self.device), attention_mask=b["attention_mask"].to(self.device)
                    ).logits
                out.append(torch.softmax(lg.float(), -1).cpu().numpy())
        return np.vstack(out)

    def n_params(self):
        return int(sum(p.numel() for p in self.model.parameters()))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "ntl_meta.json").write_text(
            json.dumps(
                {
                    "class": type(self).__name__,
                    "params": self.params,
                    "text_transform": self.text_transform,
                    "first_n_words": self.first_n_words,
                },
                default=str,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def load_dir(path):
        """Nạp lại mô hình HF đã lưu bằng save() (để đánh giá độ bền / diễn giải)."""
        path = Path(path)
        meta = json.loads((path / "ntl_meta.json").read_text(encoding="utf-8"))
        cls = {"DebertaClassifier": DebertaClassifier, "LoraClassifier": LoraClassifier}[meta["class"]]
        obj = cls(text_transform=meta.get("text_transform"), first_n_words=meta.get("first_n_words"), **meta["params"])
        obj.device = require_torch_device(True)
        obj.tok = cls.build_tokenizer(obj, str(path))
        obj.model = obj.load_trained(path, obj.device).eval()
        return obj


class DebertaClassifier(HFClassifier):
    """T5: fine-tune toàn bộ DeBERTa-v3 (base -> large)."""

    name = "deberta"

    def build_model(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification

        # transformers 5 mặc định dtype="auto" -> checkpoint DeBERTa-v3 lưu fp16 sẽ nạp ở fp16 và GradScaler lỗi
        # "Attempting to unscale FP16 gradients". Trọng số chủ luôn fp32; fp16 chỉ qua autocast.
        m = from_pretrained_compat(
            AutoModelForSequenceClassification, self.params["model_name"], dtype=torch.float32, num_labels=N_CLASSES
        )
        return m.to(device)

    def load_trained(self, path, device):
        import torch
        from transformers import AutoModelForSequenceClassification

        return from_pretrained_compat(AutoModelForSequenceClassification, str(path), dtype=torch.float32).to(device)


class LoraClassifier(HFClassifier):
    """T6: LoRA trên LLM decoder làm classifier: Qwen3-1.7B fp16 (Kaggle T4) hoặc Qwen3-8B 4-bit cắt ~24 layer
    (cần bitsandbytes, GPU >= 24 GB)."""

    name = "lora"

    def build_tokenizer(self, source=None):
        tok = super().build_tokenizer(source)
        tok.padding_side = "left"
        return tok

    def _base_model(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification

        p = self.params
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        kw = {"num_labels": N_CLASSES}
        if p.get("load_in_4bit") and device.type == "cuda":
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
            kw["device_map"] = {"": 0}
        if p.get("keep_layers"):  # chỉ nạp n layer đầu: nhanh hơn, ít VRAM, mất ít độ chính xác (theo cộng đồng)
            kw["num_hidden_layers"] = p["keep_layers"]
        m = from_pretrained_compat(AutoModelForSequenceClassification, p["model_name"], dtype=dtype, **kw)
        m.config.pad_token_id = self.tok.pad_token_id
        return m

    def load_trained(self, path, device):
        from peft import PeftModel

        disable_old_torchao()
        m = PeftModel.from_pretrained(self._base_model(device), str(path))
        if not (self.params.get("load_in_4bit") and device.type == "cuda"):
            m = m.to(device)
        return m

    def build_model(self, device):
        from peft import LoraConfig, TaskType, get_peft_model

        disable_old_torchao()
        p = self.params
        m = self._base_model(device)
        if p.get("load_in_4bit") and device.type == "cuda":
            from peft import prepare_model_for_kbit_training

            m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
        elif p.get("gradient_checkpointing", True) and device.type == "cuda":
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.enable_input_require_grads()
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=p.get("r", 16),
            lora_alpha=p.get("alpha", 32),
            lora_dropout=p.get("dropout", 0.05),
            target_modules=p.get(
                "target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            ),
        )
        m = get_peft_model(m, cfg)
        named = dict(m.named_parameters())
        if not any("score" in n and prm.requires_grad for n, prm in named.items()):
            for n, prm in named.items():  # PEFT cũ không tự thêm đầu phân loại vào modules_to_save
                if "score" in n:
                    prm.requires_grad = True
        trainable_to_fp32(m)  # tham số train ở fp32 (GradScaler không unscale được grad fp16)
        if not (p.get("load_in_4bit") and device.type == "cuda"):
            m = m.to(device)
        return m
