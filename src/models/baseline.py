"""T0: mốc sàn."""

import numpy as np

from src.labels import N_CLASSES
from src.models.base import BaseModel


class RandomModel(BaseModel):
    """Đoán ngẫu nhiên đều: xác suất 1/18 cho mọi lớp (argmax ngẫu nhiên để BA ≈ 1/18)."""

    name = "random"

    def fit(self, train_df, valid_df=None):
        return self

    def predict_proba(self, df):
        rng = np.random.default_rng(42 + len(df))
        p = np.full((len(df), N_CLASSES), 1.0 / N_CLASSES)
        # nhiễu cực nhỏ để argmax là ngẫu nhiên, log loss vẫn = log(18)
        return p + rng.random(p.shape) * 1e-9


class MajorityModel(BaseModel):
    """Luôn đoán lớp nhiều nhất; xác suất = tần suất lớp trong train."""

    name = "majority"

    def fit(self, train_df, valid_df=None):
        y = self.y(train_df)
        self.prior = np.bincount(y, weights=self.w(train_df), minlength=N_CLASSES) + 1e-3
        self.prior /= self.prior.sum()
        return self

    def predict_proba(self, df):
        return np.tile(self.prior, (len(df), 1))
