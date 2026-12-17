"""SHAP swing drivers (D28): exact additivity, side, grouping."""

import numpy as np
import polars as pl
import pytest

from dotawise.explain import contributions, describe_drivers, group_of, swing_drivers
from dotawise.pipeline import FEATURE_SETS, feature_list
from dotawise.winprob import LGBMWinProb


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    n = 3000
    df = pl.DataFrame(
        {
            "minute": rng.integers(0, 50, n).astype(float),
            "nw_lead": rng.normal(0, 5000, n),
            "dead_diff": rng.integers(-5, 6, n).astype(float),
            "rad_rax_lost": rng.integers(0, 3, n).astype(float),
        }
    )
    logit = df["nw_lead"].to_numpy() / 3000 - 0.4 * df["dead_diff"].to_numpy()
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return LGBMWinProb(features=df.columns, params={"num_leaves": 7}).fit(
        df, y, num_boost_round=60
    ), df


def test_contributions_add_up_to_the_raw_score(model):
    m, df = model
    c = contributions(m, df.head(50))
    raw = m.booster.predict(df.head(50).to_numpy(), raw_score=True)
    bias = raw - c.sum(axis=1)
    assert np.allclose(bias, bias[0])  # same expected value for every row


def test_drivers_sum_to_the_swing_and_flip_for_dire(model):
    m, df = model
    rows = df.head(2)
    c = contributions(m, rows)
    p = m.predict(rows)
    rad = swing_drivers(c[0], c[1], m.features, float(p[1] - p[0]), True)
    assert sum(v for _, v in rad) == pytest.approx(100 * (p[1] - p[0]))
    dire = swing_drivers(c[0], c[1], m.features, float(p[0] - p[1]), False)
    # same story from the other side: what helped Radiant hurt Dire, by the same amount
    assert dict(dire) == pytest.approx({g: -v for g, v in rad})
    assert {g for g, _ in rad} <= {"Game time", "Gold lead", "Heroes dead right now", "Buildings"}


def test_drivers_attribute_to_the_feature_that_changed(model):
    m, df = model
    a = df.head(1)
    b = a.with_columns(pl.lit(9000.0).alias("nw_lead"))  # only the gold lead moves
    c = contributions(m, pl.concat([a, b]))
    p = m.predict(pl.concat([a, b]))
    d = dict(swing_drivers(c[0], c[1], m.features, float(p[1] - p[0]), True))
    swing = 100 * (p[1] - p[0])
    # TreeSHAP shares a little credit through interactions; the changed feature gets nearly all
    assert d["Gold lead"] == pytest.approx(swing, rel=0.02)
    assert sum(abs(v) for g, v in d.items() if g != "Gold lead") < 0.02 * abs(swing)


def test_every_model_feature_has_a_named_group():
    for fs in FEATURE_SETS:
        missing = [f for f in feature_list(fs) if group_of(f) == "Other"]
        assert not missing, (fs, missing)


def test_describe_drivers_skips_tiny_parts():
    assert describe_drivers([("Gold lead", 9.4), ("Kills", -2.2), ("Draft", 0.3)]) == (
        "Gold lead +9 pts, Kills -2 pts"
    )
    assert describe_drivers([("Draft", 0.2)]) is None
