import numpy as np

from src.eval.bootstrap import bootstrap_ba, paired_bootstrap
from src.eval.calibration import apply_temperature, fit_temperature
from src.eval.group_mode import hungarian_predict
from src.eval.metrics import evaluate
from src.labels import LABEL2ID, LABELS


def _onehot(labels, eps=1e-3):
    p = np.full((len(labels), 18), eps)
    p[np.arange(len(labels)), [LABEL2ID[m] for m in labels]] = 1.0
    return p / p.sum(1, keepdims=True)


def test_evaluate_perfect_and_floor():
    y = np.array(LABELS * 5)
    m = evaluate(y, _onehot(y))
    assert m["balanced_acc"] == 1.0 and m["family_acc"] == 1.0 and m["top3_acc"] == 1.0
    uniform = evaluate(y, np.full((len(y), 18), 1 / 18))
    assert abs(uniform["balanced_acc"] - 1 / 18) < 1e-9
    assert abs(uniform["log_loss"] - np.log(18)) < 1e-6


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = np.array(LABELS * 10)
    p = rng.dirichlet(np.ones(18), len(y)) + _onehot(y) * 0.3
    groups = np.repeat(np.arange(10), 18)
    ci = bootstrap_ba(y, p, groups, n_boot=200)
    assert ci["ci_low"] <= ci["ba"] <= ci["ci_high"]
    pb = paired_bootstrap(y, _onehot(y), p, groups, n_boot=200)
    assert pb["diff"] > 0


def test_temperature_scaling():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(18), 50)
    assert np.allclose(apply_temperature(p, 1.0), p, atol=1e-6)
    y = np.array(LABELS)[p.argmax(1)]
    assert fit_temperature(p, y) > 0


def test_hungarian_fixes_duplicate_argmax():
    # hai đoạn cùng nghiêng về lớp 0; phép gán 1-1 phải đưa đoạn thứ hai về lớp 1
    p = np.full((2, 18), 0.01)
    p[0, 0], p[1, 0], p[1, 1] = 0.9, 0.6, 0.3
    assert list(hungarian_predict(p, ["g", "g"])) == [0, 1]
