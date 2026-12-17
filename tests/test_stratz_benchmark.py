import json

import numpy as np
import polars as pl

from dotawise.pipeline import stratz_benchmark, stratz_rows


def _frames(n=40):
    rng = np.random.default_rng(0)
    wins = rng.integers(0, 2, n)
    matches = pl.DataFrame(
        {
            "match_id": list(range(n)),
            "radiant_win": wins.astype(bool),
            # half the matches have no STRATZ curve; one has a gap at minute 10
            "stratz_win_rates": [json.dumps([0.5] * 41) if i % 2 == 0 else None for i in range(n)],
        }
    )
    matches = matches.with_columns(
        pl.when(pl.col("match_id") == 0)
        .then(pl.lit(json.dumps([0.5] * 10 + [None] + [0.5] * 30)))
        .otherwise(pl.col("stratz_win_rates"))
        .alias("stratz_win_rates")
    )
    te = pl.DataFrame(
        {"match_id": [i for i in range(n) for _ in (5, 10, 20)],
         "minute": [m for _ in range(n) for m in (5, 10, 20)]}
    )  # fmt: skip
    p = np.where(np.repeat(wins, 3) == 1, 0.8, 0.2)  # ours: much better than STRATZ's 0.5
    return matches, te, p


def test_stratz_rows_only_where_stratz_has_the_minute():
    matches, te, p = _frames()
    y, ps, po, mm = stratz_rows(matches, te, p)
    assert (mm == 5).sum() == 20 and (mm == 10).sum() == 19 and (mm == 20).sum() == 20
    assert set(ps) == {0.5}


def test_stratz_benchmark_reports_paired_difference():
    matches, te, p = _frames()
    r = stratz_benchmark(matches, te, p, n_boot=200)
    d = r["lgbm_minus_stratz"]["log_loss"]["20"]
    assert d["delta"] < 0 and d["ci"][1] < 0  # ours clearly better on this fake data
    assert set(r["lgbm_minus_stratz"]) == {"log_loss", "brier", "auc"}
