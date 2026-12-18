import numpy as np
import polars as pl
import pytest

from dotawise.features import BASE_FEATURES
from dotawise.winprob import (
    Baseline,
    LGBMWinProb,
    assert_disjoint,
    evaluate,
    paired_delta,
    time_split,
)


def matches_df(n=100, mine=(3, 50)):
    return pl.DataFrame(
        {
            "match_id": list(range(n)),
            "start_time": [1_000 + (n - i) * 10 for i in range(n)],  # ids in reverse time order
            "keep": [i != 7 for i in range(n)],
            "is_mine": [i in mine for i in range(n)],
        }
    )


def test_time_split_is_chronological_and_excludes_mine():
    m = matches_df()
    s = time_split(m)
    t = dict(zip(m["match_id"].to_list(), m["start_time"].to_list(), strict=True))
    assert max(t[i] for i in s.train) < min(t[i] for i in s.val)
    assert max(t[i] for i in s.val) < min(t[i] for i in s.test)
    used = set(s.train) | set(s.val) | set(s.test)
    assert not used & {3, 50, 7}
    assert len(used) == 97
    assert_disjoint(s, {3, 50})
    with pytest.raises(AssertionError):
        assert_disjoint(s, {s.test[0]})


def synthetic(n_matches=400, seed=0):
    """Games where the networth lead drifts toward the eventual winner."""
    rng = np.random.default_rng(seed)
    rows, ys = [], []
    for mid in range(n_matches):
        win = rng.random() < 0.5
        drift = (1 if win else -1) * rng.uniform(50, 250)
        nw = 0.0
        kd = 0
        for minute in range(0, 41):
            nw += drift + rng.normal(0, 600)
            kd += int(rng.normal(0.1 * np.sign(drift), 1))
            rows.append(
                {
                    "match_id": mid,
                    "minute": minute,
                    "nw_lead": nw,
                    "xp_lead": nw * 0.8,
                    "kill_diff": kd,
                    "nw_lead_rel": nw / (5000 + 1500 * minute),
                    "total_nw": 5000 + 1500 * minute,
                    "rad_towers_lost": 0,
                    "dire_towers_lost": 0,
                }
            )
            ys.append(int(win))
    df = pl.DataFrame(rows).sort("match_id", "minute")
    for k in (3, 5):
        df = df.with_columns(
            (pl.col("nw_lead") - pl.col("nw_lead").shift(k).over("match_id")).alias(f"d_nw_{k}"),
            (pl.col("xp_lead") - pl.col("xp_lead").shift(k).over("match_id")).alias(f"d_xp_{k}"),
            (pl.col("kill_diff") - pl.col("kill_diff").shift(k).over("match_id")).alias(
                f"d_kills_{k}"
            ),
        )
    return df.select(["match_id", *BASE_FEATURES]), np.array(ys)


def test_models_learn_and_evaluate():
    df, y = synthetic()
    tr = df["match_id"] < 300
    va = (df["match_id"] >= 300) & (df["match_id"] < 350)
    te = df["match_id"] >= 350
    base = Baseline().fit(df.filter(tr), y[tr.to_numpy()])
    gbm = LGBMWinProb(params={"min_child_samples": 20}).fit(
        df.filter(tr), y[tr.to_numpy()], df.filter(va), y[va.to_numpy()]
    )
    mins = df.filter(te)["minute"].to_numpy()
    yt = y[te.to_numpy()]
    pb, pg = base.predict(df.filter(te)), gbm.predict(df.filter(te))
    ev = evaluate(yt, pg, mins, n_boot=50)
    assert ev["40"]["auc"]["value"] > ev["5"]["auc"]["value"]  # later = more certain
    assert ev["40"]["auc"]["value"] > 0.9
    lo, hi = ev["20"]["log_loss"]["ci"]
    assert lo <= ev["20"]["log_loss"]["value"] <= hi
    d = paired_delta(yt, pb, pg, mins, n_boot=50)
    assert set(d) <= {"5", "10", "20", "30", "40"}
    # Monotone: more networth lead never lowers the predicted win chance.
    row = df.filter(te).filter(pl.col("minute") == 20).head(1)
    leads = [-10000, -2000, 0, 2000, 10000]
    ps = [gbm.predict(row.with_columns(pl.lit(float(v)).alias("nw_lead")))[0] for v in leads]
    assert all(a <= b + 1e-9 for a, b in zip(ps, ps[1:], strict=False))


def test_ece_perfect_and_biased():
    from dotawise.winprob import ece

    y = np.array([0, 1] * 50)
    assert ece(y, np.full(100, 0.5)) < 1e-9
    assert abs(ece(y, np.full(100, 0.8)) - 0.3) < 1e-9


def test_out_of_fold_never_predicts_a_match_it_trained_on(monkeypatch):
    import dotawise.winprob as wp

    seen: list[set[int]] = []

    class Fake:
        def __init__(self, features=None, params=None):
            pass

        def fit(self, df, y, val_df=None, val_y=None):
            self.ids = set(df["match_id"].to_list())
            seen.append(self.ids)
            return self

        def predict(self, df):
            assert not self.ids & set(df["match_id"].to_list())
            return np.full(df.height, len(seen), dtype=float)

    monkeypatch.setattr(wp, "LGBMWinProb", Fake)
    df = pl.DataFrame({"match_id": [i for i in range(20) for _ in range(3)], "f": range(60)})
    y = np.zeros(60)
    p = wp.out_of_fold(df, y, df.head(1), y[:1], ["f"], n_folds=4)
    assert len(seen) == 4 and set(p.tolist()) == {1.0, 2.0, 3.0, 4.0}
    # all rows of one match come from the same fold model
    per_match = (
        pl.DataFrame({"m": df["match_id"], "p": p}).group_by("m").agg(pl.col("p").n_unique())
    )
    assert (per_match["p"] == 1).all()


def test_rank_calibrator_fixes_overconfidence_in_one_rank_group():
    from dotawise.winprob import RankCalibrator, calibration_slope

    rng = np.random.default_rng(0)
    n = 40000
    rank = rng.choice([35.0, 75.0], n)
    minute = rng.integers(1, 41, n).astype(float)
    true_z = rng.normal(0, 1.2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-true_z))).astype(int)
    # The model is twice as confident as it should be in the 70s (Divine), right elsewhere.
    pred_z = np.where(rank >= 70, 2.0 * true_z, true_z)
    p = 1 / (1 + np.exp(-pred_z))
    cal = RankCalibrator().fit(p, rank, minute, y)
    q = cal.transform(p, rank, minute)
    div = rank >= 70
    assert calibration_slope(y[div], p[div]) < 0.6
    assert abs(calibration_slope(y[div], q[div]) - 1) < 0.1
    assert abs(calibration_slope(y[~div], q[~div]) - 1) < 0.1
    assert np.allclose(cal.scale(np.array([np.nan]), np.array([10.0])),
                       cal.scale(np.array([30.0]), np.array([10.0])))  # fmt: skip
