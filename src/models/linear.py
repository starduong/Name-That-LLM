"""T2a char-TF-IDF + LogReg, T2b word-TF-IDF + LinearSVC, T2c NB-SVM. (T3 = cùng mô hình + pool)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.labels import N_CLASSES
from src.models.base import BaseModel, group_splits, softmax

WORD_TOKEN = r"(?u)\b\w+\b|[^\w\s]"  # giữ dấu câu làm token


class CharLR(BaseModel):
    """TF-IDF (mặc định char 1–5, giữ hoa thường) + hồi quy logistic.

    solver='lbfgs' : LogisticRegression đa lớp (đúng cấu hình kế hoạch).
    solver='sgd'   : cùng hàm mất mát log-loss nhưng tối ưu bằng SGD (one-vs-rest, đa luồng) — nhanh hơn
                     ~13 lần ở quy mô pool trên CPU (benchmark 2k/lớp: BA 0.373 so với 0.384 của lbfgs).
    """

    name = "char_lr"

    def _vec(self):
        p = self.params
        analyzer = p.get("analyzer", "char")
        kw = {"token_pattern": WORD_TOKEN} if analyzer == "word" else {}
        return TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=tuple(p.get("ngram_range", (1, 5))),
            lowercase=p.get("lowercase", False),
            sublinear_tf=True,
            min_df=p.get("min_df", 2),
            max_features=p.get("max_features", 300_000),
            stop_words=p.get("stop_words"),
            dtype=np.float32,
            **kw,
        )

    def fit(self, train_df, valid_df=None):
        self.vec = self._vec()
        X = self.vec.fit_transform(self.texts(train_df))
        p = self.params
        if p.get("solver", "lbfgs") == "sgd":
            from sklearn.linear_model import SGDClassifier

            self.clf = SGDClassifier(
                loss="log_loss",
                alpha=p.get("alpha", 2e-6),
                max_iter=p.get("epochs", 15),
                tol=None,
                class_weight="balanced",
                n_jobs=p.get("n_jobs", 6),
                random_state=42,
            )
        else:
            self.clf = LogisticRegression(
                C=p.get("C", 10.0), class_weight="balanced", max_iter=p.get("max_iter", 300), solver="lbfgs"
            )
        self.clf.fit(X, self.y(train_df), sample_weight=self.w(train_df))
        return self

    def predict_proba(self, df):
        return self.full_proba(self.clf.predict_proba(self.vec.transform(self.texts(df))), self.clf.classes_)

    def n_params(self):
        return int(self.clf.coef_.size + self.clf.intercept_.size)


class WordSVC(BaseModel):
    """LinearSVC; xác suất qua CalibratedClassifierCV (sigmoid, 3 fold THEO PROMPT) để log loss có nghĩa."""

    name = "word_svc"

    def fit(self, train_df, valid_df=None):
        p = self.params
        self.vec = TfidfVectorizer(
            analyzer="word",
            token_pattern=WORD_TOKEN,
            lowercase=p.get("lowercase", False),
            ngram_range=tuple(p.get("ngram_range", (1, 3))),
            sublinear_tf=True,
            min_df=p.get("min_df", 2),
            max_features=p.get("max_features", 500_000),
            stop_words=p.get("stop_words"),
            dtype=np.float32,
        )
        X = self.vec.fit_transform(self.texts(train_df))
        base = LinearSVC(C=p.get("C", 0.5), class_weight="balanced", max_iter=5000)
        if p.get("calibrate", True):
            self.clf = CalibratedClassifierCV(base, cv=group_splits(train_df), method="sigmoid")
        else:
            self.clf = base
        self.clf.fit(X, self.y(train_df), sample_weight=self.w(train_df))
        return self

    def predict_proba(self, df):
        X = self.vec.transform(self.texts(df))
        if hasattr(self.clf, "predict_proba"):
            return self.full_proba(self.clf.predict_proba(X), self.clf.classes_)
        return self.full_proba(softmax(self.clf.decision_function(X) * 3.0), self.clf.classes_)

    def n_params(self):
        return int(len(self.vec.vocabulary_) * N_CLASSES)


class NBSVM(BaseModel):
    """NB-SVM (Wang & Manning 2012): đặc trưng nhị phân nhân với log-count ratio, một-chọi-còn-lại."""

    name = "nbsvm"

    def fit(self, train_df, valid_df=None):
        p = self.params
        self.vec = TfidfVectorizer(
            analyzer=p.get("analyzer", "word"),
            token_pattern=WORD_TOKEN,
            ngram_range=tuple(p.get("ngram_range", (1, 3))),
            lowercase=False,
            binary=True,
            use_idf=False,
            norm=None,
            min_df=p.get("min_df", 2),
            max_features=p.get("max_features", 500_000),
            dtype=np.float32,
        )
        X = self.vec.fit_transform(self.texts(train_df)).tocsr()
        y = self.y(train_df)
        w = self.w(train_df)
        alpha = p.get("alpha", 1.0)
        self.r, self.clfs, self.classes_ = [], [], np.unique(y)
        for c in self.classes_:
            pos = np.asarray(X[y == c].sum(0)).ravel() + alpha
            neg = np.asarray(X[y != c].sum(0)).ravel() + alpha
            r = np.log((pos / pos.sum()) / (neg / neg.sum())).astype(np.float32)
            Xr = X @ sp.diags(r)
            clf = LogisticRegression(C=p.get("C", 4.0), class_weight="balanced", max_iter=500, solver="liblinear")
            clf.fit(Xr, (y == c).astype(int), sample_weight=w)
            self.r.append(r)
            self.clfs.append(clf)
        return self

    def predict_proba(self, df):
        X = self.vec.transform(self.texts(df)).tocsr()
        scores = np.column_stack([clf.decision_function(X @ sp.diags(r)) for r, clf in zip(self.r, self.clfs)])
        return self.full_proba(softmax(scores), self.classes_)

    def n_params(self):
        return int(sum(c.coef_.size for c in self.clfs))
