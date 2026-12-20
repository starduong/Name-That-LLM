import numpy as np
import pytest

from src.config import model_config
from src.eval.metrics import evaluate
from src.models.registry import build_model
from src.train import exclude_pool_for_prompts, make_train


@pytest.mark.parametrize("name", ["majority", "style_lr", "char_lr", "word_svc", "nbsvm", "hierarchical"])
def test_cpu_models_fit_predict(name, grouped_df):
    cfg = model_config(name)
    train = grouped_df[grouped_df.prompt_id.str[1:].astype(int) < 15]
    valid = grouped_df[grouped_df.prompt_id.str[1:].astype(int) >= 15]
    model = build_model(cfg).fit(make_train(train, train.iloc[0:0], cfg))
    p = model.predict_proba(valid)
    assert p.shape == (len(valid), 18)
    assert np.allclose(p.sum(1), 1, atol=1e-4)
    if name in ("char_lr", "word_svc", "nbsvm"):  # dấu hiệu m{i} giúp tách lớp dễ dàng
        assert evaluate(valid.model, p)["balanced_acc"] > 0.5


def test_exclude_pool_removes_validation_topics(grouped_df):
    pool = grouped_df.assign(off_link=grouped_df.prompt_id, off_sim=0.5)
    kept = exclude_pool_for_prompts(pool, {"p0", "p1"}, link_sim=0.3)
    assert not kept.prompt_id.isin(["p0", "p1"]).any()
    assert len(kept) == len(pool) - 2 * 18
