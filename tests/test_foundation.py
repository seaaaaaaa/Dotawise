"""TabPFN wrapper and blending (D29). A fake classifier stands in for TabPFN: no torch in CI."""

import numpy as np
import polars as pl
import pytest

from dotawise.foundation import PerMinuteTabPFN, choose_weight, logit_blend


class FakeClf:
    """Predicts the context's win rate; records what it was given."""

    def fit(self, x, y):
        self.n, self.rate, self.classes_ = len(y), float(np.mean(y)), np.array([0, 1])
        return self

    def predict_proba(self, x):
        return np.tile([1 - self.rate, self.rate], (len(x), 1))


def frame(n_matches: int, minutes: list[int]) -> tuple[pl.DataFrame, np.ndarray]:
    rows = [{"match_id": i, "minute": m, "f": float(i)} for i in range(n_matches) for m in minutes]
    df = pl.DataFrame(rows)
    # Radiant wins more at minute 20 than minute 5 here, so contexts must be kept apart.
    y = np.array(
        [int((r["match_id"] % 4 != 0) if r["minute"] == 20 else r["match_id"] % 2) for r in rows]
    )
    return df, y


def test_one_context_per_minute_capped_and_from_that_minute_only():
    df, y = frame(50, [5, 20])
    m = PerMinuteTabPFN(["f"], n_context=30, factory=FakeClf).fit(df, y)
    assert m.context_size == {5: 30, 20: 30}
    p = m.predict(pl.DataFrame({"minute": [5, 20], "f": [0.0, 0.0]}))
    assert p[1] > p[0]  # minute-20 context has the higher win rate


def test_full_context_when_small():
    df, y = frame(50, [5, 20])
    m = PerMinuteTabPFN(["f"], n_context=10_000, factory=FakeClf).fit(df, y)
    assert m.context_size == {5: 50, 20: 50}
    assert m.predict(pl.DataFrame({"minute": [20], "f": [0.0]}))[0] == pytest.approx(0.74)


def test_unseen_minute_uses_nearest_context():
    df, y = frame(50, [5, 20])
    m = PerMinuteTabPFN(["f"], factory=FakeClf).fit(df, y)
    assert m.nearest(45) == 20 and m.nearest(1) == 5
    assert m.nearest(12) == 5 and m.nearest(13) == 20


def test_logit_blend_endpoints_and_symmetry():
    a, b = np.array([0.2, 0.9]), np.array([0.6, 0.5])
    assert logit_blend(a, b, 1.0) == pytest.approx(a)
    assert logit_blend(a, b, 0.0) == pytest.approx(b)
    assert logit_blend(a, b, 0.5) == pytest.approx(logit_blend(b, a, 0.5))


def test_choose_weight_prefers_the_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = np.where(y == 1, 0.8, 0.2)
    noise = rng.random(2000)
    assert choose_weight(y, good, noise) == 1.0
    assert choose_weight(y, noise, good) == 0.0


def test_calibrator_softens_overconfident_predictions():
    from dotawise.foundation import PerMinuteCalibrator

    rng = np.random.default_rng(1)
    n = 4000
    true_p = rng.uniform(0.2, 0.8, n)
    y = (rng.random(n) < true_p).astype(int)
    z = np.log(true_p / (1 - true_p))
    over = 1 / (1 + np.exp(-3 * z))  # three times too sharp
    mins = np.full(n, 20)
    cal = PerMinuteCalibrator().fit(y, over, mins)
    a, _ = cal.params[20]
    assert 0.25 < a < 0.45  # recovers roughly 1/3
    fixed = cal.transform(over, mins)
    assert np.abs(fixed - true_p).mean() < np.abs(over - true_p).mean() / 2
    assert cal.transform(over[:5], np.full(5, 40)) == pytest.approx(fixed[:5])  # nearest minute
