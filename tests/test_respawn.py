"""Respawn remaining and buyback cooldown (D33): nothing after game time 60*m may leak in."""

import polars as pl
import pytest

from dotawise.respawn import BUYBACK_COOLDOWN_S, add_respawn_features, natural_respawn_s

COLS = {
    "match_id": pl.Int64,
    "slot": pl.Int64,
    "hero_id": pl.Int64,
    "is_radiant": pl.Boolean,
    "time_s": pl.Float64,
    "kind": pl.String,
    "level": pl.Int64,
    "time_dead": pl.Float64,
}


def ev(rows: list[tuple]) -> pl.DataFrame:
    """rows: (slot, hero_id, is_radiant, time_s, kind, level, time_dead), all in match 1."""
    return pl.DataFrame([(1, *r) for r in rows], schema=COLS, orient="row")


def grid(minutes: range) -> pl.DataFrame:
    return pl.DataFrame({"match_id": [1] * len(minutes), "minute": list(minutes)})


def at(f: pl.DataFrame, m: int) -> dict:
    return f.filter(pl.col("minute") == m).row(0, named=True)


def test_natural_timer_table():
    lv = pl.DataFrame({"l": [1, 10, 12, 17, 18, 24, 25, 30]})
    got = lv.select(natural_respawn_s(pl.col("l")))["l"].to_list()
    assert got == [12, 34, 44, 54, 65, 95, 100, 100]


def test_respawn_remaining_ignores_a_later_buyback():
    # Level 10 (natural 34 s), dies at 590 s. Normal respawn at 624; or buys back at 610.
    level = (0, 5, True, 300.0, "level", 10, None)
    normal = ev([level, (0, 5, True, 590.0, "death", None, 34.0)])
    bought = ev([level, (0, 5, True, 590.0, "death", None, 20.0)])
    a = add_respawn_features(grid(range(9, 12)), normal)
    b = add_respawn_features(grid(range(9, 12)), bought)
    # At 600 s both are dead with 24 s left on the natural timer: the buyback at 610 is future.
    assert at(a, 10)["rad_respawn_s"] == at(b, 10)["rad_respawn_s"] == pytest.approx(24.0)
    assert at(a, 10)["respawn_diff"] == pytest.approx(24.0)
    assert at(a, 10)["rad_bb_cd"] == at(b, 10)["rad_bb_cd"] == 0
    # At 660 s: alive in both, but only the buyer has buyback on cooldown.
    assert at(b, 11)["rad_respawn_s"] == 0 and at(b, 11)["rad_bb_cd"] == 1
    assert at(a, 11)["rad_bb_cd"] == 0


def test_buyback_counts_only_after_it_happens_and_for_the_cooldown():
    # Level 25 (natural 100 s), dies at 1190 s, buys back after 20 s: back at 1210.
    e = ev([(0, 5, False, 900.0, "level", 25, None), (0, 5, False, 1190.0, "death", None, 20.0)])
    f = add_respawn_features(grid(range(19, 32)), e)
    assert at(f, 20)["dire_bb_cd"] == 0  # 1200 s: still dead, buyback not yet made
    assert at(f, 20)["dire_respawn_s"] == pytest.approx(90.0)
    end = (1210 + BUYBACK_COOLDOWN_S) / 60  # cooldown ends at 1690 s
    assert [at(f, m)["dire_bb_cd"] for m in range(21, 32)] == [
        1 if 60 * m < end * 60 else 0 for m in range(21, 32)
    ]
    assert at(f, 25)["bb_cd_diff"] == -1


def test_death_cut_short_by_game_end_is_never_a_buyback():
    # Game ends at 1500 s with the hero dead (timeDead truncated to 10 s): "back" at 1500.
    e = ev([(0, 5, True, 900.0, "level", 25, None), (0, 5, True, 1490.0, "death", None, 10.0)])
    f = add_respawn_features(grid(range(20, 25)), e)  # rows up to 1440 s < 1500 s
    assert f["rad_bb_cd"].sum() == 0


def test_aegis_and_reincarnation_are_not_buybacks():
    aegis = pl.DataFrame({"match_id": [1], "minute": [19], "rad_aegis": [1], "dire_aegis": [0]})
    e = ev(
        [
            (0, 5, True, 900.0, "level", 25, None),
            (0, 5, True, 1190.0, "death", None, 5.0),  # Radiant holds the Aegis at minute 19
            (5, 42, False, 900.0, "level", 25, None),
            (5, 42, False, 1190.0, "death", None, 3.0),  # Wraith King's Reincarnation
        ]
    )
    f = add_respawn_features(grid(range(19, 25)), e, aegis)
    assert f["rad_bb_cd"].sum() == 0 and f["dire_bb_cd"].sum() == 0


def test_no_death_durations_means_unknown_buybacks():
    e = ev([(0, 5, True, 590.0, "death", None, None)])  # OpenDota-style: no timeDead
    f = add_respawn_features(grid(range(9, 12)), e)
    assert f["rad_bb_cd"].null_count() == 3
    assert at(f, 10)["rad_respawn_s"] > 0  # time-based estimate still says dead
