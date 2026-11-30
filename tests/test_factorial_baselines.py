"""Unit tests for factorial baseline components: HoeffdingAdaptiveTreeLearner and placebo partition."""

import numpy as np
import pandas as pd

from src.models.base_learner import HoeffdingAdaptiveTreeLearner
from scripts.run_factorial_baselines import make_size_matched_placebo_segments


def test_hat_learner_interface_and_determinism():
    m1 = HoeffdingAdaptiveTreeLearner(grace_period=10, delta=1e-7, seed=42)
    m2 = HoeffdingAdaptiveTreeLearner(grace_period=10, delta=1e-7, seed=42)
    rng = np.random.default_rng(7)
    for i in range(60):
        x = {"a": float(rng.normal()), "b": float(rng.normal())}
        y = int(x["a"] + x["b"] > 0)
        p1 = m1.predict_one(x)
        p2 = m2.predict_one(x)
        assert p1 == p2
        assert 0.0 <= p1 <= 1.0
        m1.learn_one(x, y)
        m2.learn_one(x, y)
    m1.reset()
    assert m1.predict_one({"a": 0.1, "b": 0.2}) == 0.0


def test_size_matched_placebo_segments_no_eval_leakage():
    # Warmup has only A (80%) and B (20%); stream has C too -> placebo must only use warmup distribution
    real_seg = pd.Series(["A"] * 80 + ["B"] * 20 + ["C"] * 100)
    p1 = make_size_matched_placebo_segments(real_seg, warmup_size=100, seed=42)
    p2 = make_size_matched_placebo_segments(real_seg, warmup_size=100, seed=42)
    assert p1.equals(p2)
    assert len(p1) == len(real_seg)
    assert set(p1.unique()).issubset({"A", "B"})
