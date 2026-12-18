"""Double ML habit effects (D47) on simulated data with a known effect."""

from __future__ import annotations

import numpy as np
import polars as pl

from dotawise.impact import CONFOUNDERS, dml_plr, estimate_effects, gain_points
from dotawise.pipeline import combine_tables


def _confounded(n: int = 6000, theta: float = 0.03, seed: int = 0):
    """Skill (in X) raises both the measure and winning; the measure adds theta per unit."""
    rng = np.random.default_rng(seed)
    medal = rng.integers(1, 9, n).astype(float)
    draft = rng.normal(0, 0.05, n)
    d = 2 + 0.5 * medal + rng.normal(0, 1, n)
    p = np.clip(0.2 + 0.05 * medal + 2 * draft + theta * (d - d.mean()), 0.02, 0.98)
    y = (rng.random(n) < p).astype(float)
    x = np.column_stack([medal, draft])
    return y, d, x


def test_dml_removes_confounding_and_recovers_effect():
    y, d, x = _confounded(theta=0.03)
    groups = np.arange(len(y)) // 2  # two rows per "match"
    r = dml_plr(y, d, x, groups, cat=[])
    assert abs(r["naive"]) > 0.045  # the unadjusted slope also picks up rank
    assert abs(r["theta"] - 0.03) < 3 * r["se"] + 0.005
    assert r["se"] > 0


def test_dml_null_effect_interval_covers_zero():
    y, d, x = _confounded(theta=0.0, seed=1)
    r = dml_plr(y, d, x, np.arange(len(y)), cat=[])
    assert abs(r["theta"]) < 2.6 * r["se"]


def _frame(n_matches: int = 800, seed: int = 2) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for mid in range(n_matches):
        medal = int(rng.integers(1, 9))
        for slot, pos in enumerate((4, 5)):
            deaths = int(rng.poisson(2))
            won = int(rng.random() < np.clip(0.6 - 0.04 * deaths + 0.01 * medal - 0.04, 0, 1))
            rows.append({"match_id": mid, "slot": slot, "role_group": "support", "pos": pos,
                         "medal": medal, "is_radiant": slot % 2,
                         "hero_id": int(rng.integers(1, 20)),
                         "patch": 192, "draft_wr": 0.0, "draft_late": 0.0, "won": won,
                         "deaths_10": float(deaths)})  # fmt: skip
    return pl.DataFrame(rows)


def test_estimate_effects_signs_better_direction_positive():
    f = _frame()
    assert set(CONFOUNDERS) <= set(f.columns)
    (e,) = estimate_effects(f, {"support": ["deaths_10"]}, n_folds=3)
    # One fewer death is worth about +4 points here; reported in the "better" direction.
    assert e.effect > 0 and e.lo < 4 < e.hi + 2
    assert abs(e.placebo) < e.hi - e.lo
    assert e.n == f.height and e.n_matches == 800 and not e.late


def test_gain_points_only_for_clear_effects():
    eff = {("support", "deaths_10"): {"effect": 3.5, "clear": True},
           ("support", "sen_10"): {"effect": 0.1, "clear": False}}  # fmt: skip
    gap = {"metric": "deaths_10", "peer": 1.5, "est": 2.5, "direction": -1}
    assert gain_points(gap, eff, "support") == 3.5
    assert gain_points({**gap, "metric": "sen_10"}, eff, "support") is None
    assert gain_points({**gap, "metric": "kp"}, eff, "support") is None


def test_combine_tables_refuses_duplicate_matches():
    a = {"matches": pl.DataFrame({"match_id": [1, 2], "x": [1, 2]})}
    b = {"matches": pl.DataFrame({"match_id": [3], "y": [0.5]}), "aegis_minute": pl.DataFrame()}
    c = combine_tables(a, b)
    assert c["matches"].height == 3 and set(c) == {"matches", "aegis_minute"}
    try:
        combine_tables(a, a)
    except AssertionError:
        return
    raise AssertionError("duplicates were accepted")
