"""T7: phân loại 2 tầng — đoán hãng trước, rồi đoán mô hình trong hãng.

P(model) = P(hãng) * P(model | hãng).
Tầng 1: char TF-IDF + LogReg trên nhãn hãng.
Tầng 2 (mỗi hãng có >1 mô hình): LinearSVC (hiệu chỉnh sigmoid) trên tần suất hư từ + char n-gram.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from src.features.stylometry import FUNCTION_WORDS
from src.labels import FAMILIES, FAMILY_MAP, FAMILY_MODELS, LABEL2ID, N_CLASSES
from src.models.base import BaseModel, group_splits


class HierarchicalModel(BaseModel):
    name = "hierarchical"

    def fit(self, train_df, valid_df=None):
        p = self.params
        texts = self.texts(train_df)
        w = self.w(train_df)
        fam = train_df["model"].map(FAMILY_MAP).to_numpy()
        # ---- tầng 1
        self.vec1 = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 5),
            lowercase=False,
            sublinear_tf=True,
            min_df=2,
            max_features=p.get("max_features", 300_000),
            dtype=np.float32,
        )
        X1 = self.vec1.fit_transform(texts)
        if p.get("stage1_solver", "lbfgs") == "sgd":
            from sklearn.linear_model import SGDClassifier

            self.clf1 = SGDClassifier(
                loss="log_loss",
                alpha=p.get("alpha1", 2e-6),
                max_iter=15,
                tol=None,
                class_weight="balanced",
                n_jobs=6,
                random_state=42,
            )
        else:
            self.clf1 = LogisticRegression(C=p.get("C1", 10.0), class_weight="balanced", max_iter=300)
        self.clf1.fit(X1, fam, sample_weight=w)
        # ---- tầng 2
        self.fw = CountVectorizer(vocabulary=sorted(set(FUNCTION_WORDS)), lowercase=True, token_pattern=r"(?u)\b\w+\b")
        self.stage2 = {}
        for f, models in FAMILY_MODELS.items():
            if len(models) < 2:
                continue
            m = fam == f
            sub = [t for t, k in zip(texts, m) if k]
            vec = TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 4),
                lowercase=False,
                sublinear_tf=True,
                min_df=2,
                max_features=p.get("max_features2", 150_000),
                dtype=np.float32,
            )
            X = self._x2(vec, sub, fit=True)
            clf = CalibratedClassifierCV(
                LinearSVC(C=p.get("C2", 0.3), class_weight="balanced", max_iter=5000),
                cv=group_splits(train_df[m]),
                method="sigmoid",
            )
            clf.fit(X, train_df["model"].to_numpy()[m], sample_weight=w[m])
            self.stage2[f] = (vec, clf)
        return self

    def _x2(self, vec, texts, fit=False):
        Xc = vec.fit_transform(texts) if fit else vec.transform(texts)
        Xf = self.fw.transform(texts).astype(np.float32)
        nw = np.array([max(len(t.split()), 1) for t in texts], dtype=np.float32)
        Xf = sp.diags(100.0 / nw) @ Xf  # tần suất trên 100 từ
        Xf = normalize(Xf) * self.params.get("fw_scale", 1.0)
        return sp.hstack([Xc, Xf]).tocsr()

    def predict_proba(self, df):
        texts = self.texts(df)
        pf = self.clf1.predict_proba(self.vec1.transform(texts))
        fam_idx = {f: list(self.clf1.classes_).index(f) for f in self.clf1.classes_}
        out = np.full((len(df), N_CLASSES), 1e-9)
        for f, models in FAMILY_MODELS.items():
            if f not in fam_idx:
                continue
            pfam = pf[:, fam_idx[f]]
            if f in self.stage2:
                vec, clf = self.stage2[f]
                pm = clf.predict_proba(self._x2(vec, texts))
                for j, mdl in enumerate(clf.classes_):
                    out[:, LABEL2ID[mdl]] = pfam * pm[:, j]
            else:
                out[:, LABEL2ID[models[0]]] = pfam
        return out / out.sum(1, keepdims=True)

    def n_params(self):
        n = self.clf1.coef_.size
        for _, clf in self.stage2.values():
            n += sum(c.estimator.coef_.size for c in clf.calibrated_classifiers_)
        return int(n)


__all__ = ["FAMILIES", "HierarchicalModel"]
