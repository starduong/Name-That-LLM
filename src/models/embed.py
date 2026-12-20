"""T4: embedding câu cố định -> LogReg. Embedding được cache theo md5(text) để không tính lại."""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS
from src.models.base import BaseModel


def _h(t: str) -> str:
    return hashlib.md5(t.encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.path = ARTIFACTS / "cache" / f"emb_{model_name.replace('/', '__')}.npz"
        self.store: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.store = dict(zip(z["h"].tolist(), z["v"]))
        self._model = None

    def _load_model(self, device: str | None, max_seq_length: int):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            # T4 không có bf16 phần cứng (Qwen3-Embedding mặc định bf16) -> fp16 trên GPU, fp32 trên CPU
            on_gpu = (device or ("cuda" if torch.cuda.is_available() else "cpu")).startswith("cuda")
            dt = torch.float16 if on_gpu else torch.float32
            try:
                self._model = SentenceTransformer(
                    self.model_name, device=device, trust_remote_code=True, model_kwargs={"dtype": dt}
                )
            except TypeError:  # transformers < 4.56 dùng torch_dtype
                self._model = SentenceTransformer(
                    self.model_name, device=device, trust_remote_code=True, model_kwargs={"torch_dtype": dt}
                )
            self._model.max_seq_length = max_seq_length
        return self._model

    def encode(
        self,
        texts: list[str],
        prefix: str = "",
        batch_size: int = 32,
        device: str | None = None,
        max_seq_length: int = 256,
    ) -> np.ndarray:
        hs = [_h(prefix + t) for t in texts]
        missing = sorted({h: t for h, t in zip(hs, texts) if h not in self.store}.items())
        if missing:
            m = self._load_model(device, max_seq_length)
            print(f"[embed] {self.model_name}: mã hoá {len(missing):,} đoạn mới")
            vecs = m.encode(
                [prefix + t for _, t in missing],
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            for (h, _), v in zip(missing, vecs):
                self.store[h] = v.astype(np.float32)
            np.savez(self.path, h=np.array(list(self.store)), v=np.vstack(list(self.store.values())))
        return np.vstack([self.store[h] for h in hs])


def torch_logreg(X, y, sample_weight, C: float, n_classes: int, max_iter: int = 300, device=None):
    """LogReg đa lớp (L2, class_weight='balanced' × sample_weight) giải bằng L-BFGS trên GPU.
    Cùng hàm mục tiêu với sklearn: C * sum_i w_i CE_i + 0.5 ||W||^2. Trả về (coef (K,d), intercept (K,))."""
    import torch

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y, dtype=torch.long, device=dev)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    cw = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    w = torch.as_tensor(cw[y] * np.asarray(sample_weight, dtype=np.float64), dtype=torch.float32, device=dev)
    W = torch.zeros(X.shape[1], n_classes, device=dev, requires_grad=True)
    b = torch.zeros(n_classes, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W, b],
        lr=1,
        max_iter=max_iter,
        tolerance_grad=1e-6,
        tolerance_change=1e-9,
        history_size=20,
        line_search_fn="strong_wolfe",
    )
    scale = float(w.sum())  # chia cho tổng trọng số để ổn định số học (cùng nghiệm)

    def closure():
        opt.zero_grad()
        ce = torch.nn.functional.cross_entropy(Xt @ W + b, yt, reduction="none")
        loss = (C * (w * ce).sum() + 0.5 * (W * W).sum()) / scale
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().T.cpu().numpy().astype(np.float64), b.detach().cpu().numpy().astype(np.float64)


class _LinearProba:
    """Thay cho LogisticRegression đã fit: chỉ giữ coef_/intercept_/classes_ (pickle được, không cần torch)."""

    def __init__(self, coef, intercept, classes):
        self.coef_, self.intercept_, self.classes_ = coef, intercept, classes

    def predict_proba(self, X):
        z = X @ self.coef_.T + self.intercept_
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


class EmbedLR(BaseModel):
    name = "embed"

    def _X(self, df):
        p = self.params
        cache = EmbeddingCache(p["model_name"])
        return cache.encode(
            self.texts(df),
            prefix=p.get("prefix", ""),
            batch_size=p.get("batch_size", 32),
            device=p.get("device"),
            max_seq_length=p.get("max_seq_length", 256),
        )

    def fit(self, train_df, valid_df=None):
        X = self._X(train_df)
        self.scaler = StandardScaler().fit(X)
        Xs, y, w = self.scaler.transform(X), self.y(train_df), self.w(train_df)
        import torch

        if torch.cuda.is_available() and self.params.get("solver", "auto") != "sklearn":
            classes = np.unique(y)
            yi = np.searchsorted(classes, y)
            coef, icpt = torch_logreg(
                Xs, yi, w, self.params.get("C", 1.0), len(classes), self.params.get("max_iter", 300)
            )
            self.clf = _LinearProba(coef, icpt, classes)
        else:
            self.clf = LogisticRegression(
                C=self.params.get("C", 1.0), class_weight="balanced", max_iter=self.params.get("max_iter", 300)
            )
            self.clf.fit(Xs, y, sample_weight=w)
        return self

    def predict_proba(self, df):
        X = self.scaler.transform(self._X(df))
        return self.full_proba(self.clf.predict_proba(X), self.clf.classes_)

    def n_params(self):
        return int(self.clf.coef_.size)
