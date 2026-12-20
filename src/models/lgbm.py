"""T1: đặc trưng văn phong (~55 đặc trưng) -> LogReg / LightGBM."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.stylometry import stylometric_features
from src.models.base import BaseModel


class StyleModel(BaseModel):
    name = "style"

    def _X(self, df):
        return stylometric_features(self.texts(df))

    def fit(self, train_df, valid_df=None):
        X = self._X(train_df)
        self.feature_names = list(X.columns)
        y, w = self.y(train_df), self.w(train_df)
        p = self.params
        if p.get("clf", "lgbm") == "lgbm":
            import lightgbm as lgb

            self.clf = lgb.LGBMClassifier(n_estimators=p.get("n_estimators", 300),
                                          learning_rate=p.get("learning_rate", 0.05),
                                          num_leaves=p.get("num_leaves", 31), class_weight="balanced",
                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                          min_child_samples=p.get("min_child_samples", 10),
                                          random_state=42, n_jobs=p.get("n_jobs", 8), verbose=-1)
        else:
            self.clf = make_pipeline(StandardScaler(),
                                     LogisticRegression(C=p.get("C", 1.0), class_weight="balanced", max_iter=2000))
        fit_kw = {"sample_weight": w} if p.get("clf", "lgbm") == "lgbm" else {"logisticregression__sample_weight": w}
        self.clf.fit(X, y, **fit_kw)
        return self

    def predict_proba(self, df):
        return self.full_proba(self.clf.predict_proba(self._X(df)), self.clf.classes_)

    def n_params(self):
        if hasattr(self.clf, "booster_"):
            return int(self.clf.booster_.trees_to_dataframe().shape[0])
        lr = self.clf[-1]
        return int(lr.coef_.size + lr.intercept_.size)
