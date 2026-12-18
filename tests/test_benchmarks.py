"""Benchmarks: shrinkage maths, metric definitions, role heuristic, gap wording."""

import numpy as np
import polars as pl
import pytest

from dotawise.benchmarks import (
    biggest_gap,
    describe_gap,
    game_metrics,
    moments,
    shrink,
)
from dotawise.roles import _assign_team, with_positions


def test_shrink_limits():
    # no games -> prior
    assert shrink(np.array([]), 0.3, 0.5, 1.0) == pytest.approx((0.3, 0.5))
    # many games -> own mean, variance -> 0
    z = np.full(10_000, 1.2)
    m, v = shrink(z, 0.0, 0.5, 1.0)
    assert m == pytest.approx(1.2, abs=1e-3) and v < 1e-3
    # one game: precision-weighted average
    m, v = shrink(np.array([2.0]), 0.0, 1.0, 1.0)
    assert m == pytest.approx(1.0) and v == pytest.approx(0.5)
    # nan games are ignored
    assert shrink(np.array([np.nan, 2.0]), 0.0, 1.0, 1.0)[0] == pytest.approx(1.0)


def test_moments_recovers_simulated_variances():
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(400):
        theta = rng.normal(0, np.sqrt(0.3))
        for _ in range(rng.integers(3, 12)):
            rows.append({"steam_id": pid, "z": theta + rng.normal(0, 1.0)})
    tau2, sigma2 = moments(pl.DataFrame(rows), ["steam_id"])
    assert tau2 == pytest.approx(0.3, abs=0.08)
    assert sigma2 == pytest.approx(1.0, abs=0.08)


def test_assign_team_uses_lanes_and_farm():
    rows = [
        {"slot": 0, "lane": "SAFE_LANE", "lh10": 50},
        {"slot": 1, "lane": "MID_LANE", "lh10": 45},
        {"slot": 2, "lane": "OFF_LANE", "lh10": 30},
        {"slot": 3, "lane": "OFF_LANE", "lh10": 8},
        {"slot": 4, "lane": "SAFE_LANE", "lh10": 3},
    ]
    assert _assign_team(rows) == {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
    # two safe-lane cores: the bigger farmer gets pos 1, the other the free core slot
    rows[2]["lane"] = "SAFE_LANE"
    rows[0]["lh10"], rows[2]["lh10"] = 30, 50
    out = _assign_team(rows)
    assert out[2] == 1 and out[0] == 3


def tables():
    players = pl.DataFrame(
        [
            {
                "match_id": 1, "slot": s, "steam_id": 100 + s, "hero_id": 10 + s,
                "is_radiant": s < 5, "won": s < 5, "position": f"POSITION_{s % 5 + 1}",
                "lane": None, "kills": 2, "assists": 3,
            }
            for s in range(10)
        ]
    )  # fmt: skip
    pm = pl.DataFrame(
        [
            {"match_id": 1, "slot": s, "minute": 10, "lh": 10.0 * s, "xp": 100.0 * s}
            for s in range(10)
        ]
    )
    ev = pl.DataFrame(  # same columns as the real events table
        [
            {
                "match_id": 1,
                "slot": 4,
                "kind": "obs",
                "time_s": 120,
                "item_id": None,
                "is_radiant": True,
                "x": 100.0,
                "y": 100.0,
            },
            {
                "match_id": 1,
                "slot": 4,
                "kind": "obs",
                "time_s": 700,
                "item_id": None,
                "is_radiant": True,
                "x": 100.0,
                "y": 100.0,
            },
            {
                "match_id": 1,
                "slot": 4,
                "kind": "sen",
                "time_s": 30,
                "item_id": None,
                "is_radiant": True,
                "x": 100.0,
                "y": 100.0,
            },
            {
                "match_id": 1,
                "slot": 4,
                "kind": "death",
                "time_s": 600,
                "item_id": None,
                "is_radiant": True,
                "x": 100.0,
                "y": 100.0,
            },
            {
                "match_id": 1,
                "slot": 4,
                "kind": "death",
                "time_s": 601,
                "item_id": None,
                "is_radiant": True,
                "x": 100.0,
                "y": 100.0,
            },
            {
                "match_id": 1,
                "slot": 4,
                "kind": "purchase",
                "time_s": 900,
                "item_id": 1,
                "is_radiant": True,
                "x": 100.0,
                "y": 100.0,
            },
        ]
    )
    return {"players": players, "player_minute": pm, "events": ev}


def test_game_metrics_definitions():
    g, purchases = game_metrics(tables(), pl.Series([1]))
    r = g.filter(pl.col("slot") == 4).row(0, named=True)  # Radiant pos 5
    assert (r["obs_10"], r["obs_20"], r["sen_10"]) == (1, 2, 1)
    assert r["first_obs_min"] == pytest.approx(2.0)
    assert (r["deaths_10"], r["deaths_20"]) == (1, 2)  # 600 s counts, 601 s doesn't
    assert r["kp"] == pytest.approx(100 * 5 / 10)
    # pos 5 lanes against enemy pos 4 (slot 8): lh 40 vs 80
    assert r["lane_lh_diff_10"] == pytest.approx(40 - 80)
    assert r["lane_xp_diff_10"] == pytest.approx(400 - 800)
    no_ward = g.filter(pl.col("slot") == 0).row(0, named=True)
    assert no_ward["first_obs_min"] == 20.0 and no_ward["obs_10"] == 0
    assert purchases.height == 1


def test_with_positions_prefers_stratz_and_flags_estimates():
    t = tables()
    p = t["players"].with_columns(
        pl.when(pl.col("slot") == 0).then(None).otherwise(pl.col("position")).alias("position")
    )
    out = with_positions(p, t["player_minute"])
    assert out.filter(pl.col("slot") == 0)["pos_estimated"][0]
    assert not out.filter(pl.col("slot") == 1)["pos_estimated"][0]
    assert out.filter(pl.col("slot") == 3)["role_group"][0] == "support"


def gap_rows(**over):
    base = {
        "metric": "first_obs_min", "label": "first observer ward", "unit": "min",
        "direction": -1, "n_games": 6, "my_raw": 7.0, "peer": 5.0, "est": 6.5,
        "lo": 5.5, "hi": 7.5, "z_est": 0.6, "z_sd": 0.3, "p_behind": 0.97,
    }  # fmt: skip
    return pl.DataFrame([{**base, **over}])


def test_biggest_gap_and_wording():
    r = biggest_gap(gap_rows())
    assert r is not None
    s = describe_gap(r, "support", "Crystal Maiden")
    assert s == (
        "Your first observer ward comes 1.5 min later than winning Crusader support players "
        "on Crystal Maiden."
    )
    assert "mistake" not in s.lower()
    assert biggest_gap(gap_rows(p_behind=0.6)) is None  # not confident
    assert biggest_gap(gap_rows(my_raw=4.0)) is None  # my own games say I'm ahead


def test_lead_wording():
    r = biggest_gap(
        gap_rows(
            metric="lane_lh_diff_10", label="last-hit lead over your lane opponent at 10:00",
            unit="lead", direction=1, my_raw=-10.0, peer=0.0, est=-7.3, z_est=-0.6,
        )
    )  # fmt: skip
    assert describe_gap(r, "offlane", "Abaddon") == (
        "Your last-hit lead over your lane opponent at 10:00 is 7 smaller than winning "
        "Crusader offlane players on Abaddon."
    )


def _with_matches(medal: int) -> dict:
    t = tables()
    t["matches"] = pl.DataFrame(
        {"match_id": [1], "keep": [True], "is_mine": [False], "medal": [medal],
         "start_time": [1795000000], "duration_s": [2400]}
    )  # fmt: skip
    return t


def test_nearest_medal():
    from dotawise.benchmarks import nearest_medal

    avail = [2, 3, 4, 5, 6, 7, 8]
    assert nearest_medal(7, avail) == 7
    assert nearest_medal(1, avail) == 2  # Herald has too few games: Guardian
    assert nearest_medal(None, avail) == 3  # no ranks shown: Crusader
    assert nearest_medal(5, [3, 7]) == 3  # tie goes to the lower medal


def test_fit_by_medal_uses_each_medals_own_tables(tmp_path):
    from dotawise.benchmarks import Benchmarks, fit_by_medal, medal_counts, rank_medals

    low, high = _with_matches(3), _with_matches(7)
    assert medal_counts(low, high) == {3: 1, 7: 1}
    assert rank_medals({3: 600, 7: 499}) == [3]
    by = fit_by_medal(low, high, min_matches=1)
    assert sorted(by) == [3, 7]
    assert by[7].medal == 7 and by[7].n_matches == 1 and by[3].n_matches == 1
    by[7].save(tmp_path)
    assert Benchmarks.load(tmp_path).medal == 7
