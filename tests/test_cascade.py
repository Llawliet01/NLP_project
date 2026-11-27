import numpy as np
import pandas as pd

from src.cascade import cascade_predict, choose, frange, route


def test_route_boundaries():
    assert route(0.10, 0.2, 0.8) == "clean"
    assert route(0.20, 0.2, 0.8) == "clean"   # p <= t_low is fast clean
    assert route(0.50, 0.2, 0.8) == "slow"
    assert route(0.80, 0.2, 0.8) == "toxic"   # p >= t_high is fast toxic
    assert route(0.95, 0.2, 0.8) == "toxic"


def test_cascade_predict_uses_slow_model_only_in_the_middle():
    p_svm = np.array([0.05, 0.5, 0.5, 0.9])
    p_slow = np.array([0.99, 0.9, 0.1, 0.01])  # slow model disagrees on the confident ones: must be ignored
    pred, p_final, fast = cascade_predict(p_svm, p_slow, 0.2, 0.8)
    assert pred.tolist() == [0, 1, 0, 1]
    assert fast.tolist() == [True, False, False, True]
    assert p_final.tolist() == [0.05, 0.9, 0.1, 0.9]


def test_choose_highest_fast_share_within_tolerance():
    res = pd.DataFrame({"t_low": [0.1, 0.2, 0.3], "t_high": [0.9, 0.8, 0.7],
                        "macro_f1": [0.80, 0.795, 0.70], "fast_share": [0.3, 0.5, 0.8]})
    best = choose(res, slow_f1=0.80, max_drop=0.01)
    assert (best["t_low"], best["t_high"]) == (0.2, 0.8)


def test_frange_inclusive():
    assert frange(0.05, 0.45, 0.05) == [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
    assert frange(0.55, 0.95, 0.05)[-1] == 0.95
