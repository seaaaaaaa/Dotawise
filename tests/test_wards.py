"""Ward map (D43): stages, squares, winners' spots, busiest squares and the summary."""

from __future__ import annotations

import numpy as np
import polars as pl

from dotawise.benchmarks import Benchmarks
from dotawise.wards import (
    CELL,
    LO,
    MIN_SPOT_WARDS,
    N,
    cell_expr,
    common_mask,
    phase_expr,
    ward_map_figure,
    ward_sentence,
    ward_spots,
    ward_view,
)


def _events(rows: list[tuple[int, int, bool, int, str, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "match_id": pl.Int64,
            "slot": pl.Int64,
            "is_radiant": pl.Boolean,
            "time_s": pl.Int64,
            "kind": pl.String,
            "x": pl.Float64,
            "y": pl.Float64,
        },
        orient="row",
    )


def _winners(rows: list[tuple[int, int, bool, int, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "match_id": pl.Int64,
            "slot": pl.Int64,
            "is_radiant": pl.Boolean,
            "pos": pl.Int64,
            "duration_s": pl.Int64,
        },
        orient="row",
    )


def test_phase_and_square_boundaries():
    df = pl.DataFrame(
        {"t": [-40, 0, 599, 600, 1199, 1200, 3000], "x": [0.0, 56, 59.9, 60, 199, 255, 120]}
    )
    out = df.select(phase_expr(pl.col("t")).alias("p"), cell_expr(pl.col("x")).alias("c"))
    assert out["p"].to_list() == [0, 0, 0, 1, 1, 2, 2]
    assert out["c"].to_list() == [0, 0, 0, 1, N - 1, N - 1, (120 - LO) // CELL]


def test_ward_spots_count_winners_only_and_games_per_stage():
    winners = _winners([(1, 0, True, 5, 3000), (2, 0, True, 5, 1100)])
    ev = _events(
        [
            (1, 0, True, -30, "obs", 100.0, 100.0),
            (1, 0, True, 700, "sen", 101.0, 101.0),
            (1, 1, True, 100, "obs", 100.0, 100.0),  # slot 1 isn't a winner here
            (2, 0, True, 50, "obs", 102.0, 103.0),  # same square as the first observer
            (2, 0, True, 60, "death", 102.0, 103.0),  # not a ward
        ]
    )
    spots, games = ward_spots(ev, winners)
    obs = spots.filter(pl.col("kind") == "obs")
    assert obs["n"].to_list() == [2] and obs["phase"].to_list() == [0]
    assert spots.filter(pl.col("kind") == "sen")["phase"].to_list() == [1]
    g = dict(zip(games["phase"].to_list(), games["games"].to_list(), strict=True))
    assert g == {0: 2, 1: 2, 2: 1}  # match 2 ended at 18:20, before the last stage


def test_common_mask_takes_fewest_squares_for_half():
    share = np.zeros((4, 4))
    share[0, 0], share[1, 1], share[2, 2], share[3, 3] = 0.4, 0.3, 0.2, 0.1
    m = common_mask(share)
    assert m.sum() == 2 and m[0, 0] and m[1, 1]
    assert not common_mask(np.zeros((3, 3))).any()


def _spots_at(x: float, y: float, n: int, pos: int, is_radiant: bool = True) -> pl.DataFrame:
    cx, cy = int((x - LO) // CELL), int((y - LO) // CELL)
    return pl.DataFrame(
        {
            "is_radiant": [is_radiant],
            "pos": [pos],
            "kind": ["obs"],
            "phase": pl.Series([0], dtype=pl.Int8),
            "cx": pl.Series([cx], dtype=pl.Int16),
            "cy": pl.Series([cy], dtype=pl.Int16),
            "n": pl.Series([n], dtype=pl.Int32),
        }
    )


def test_ward_view_marks_busy_wards_and_falls_back_to_all_positions():
    spots = pl.concat([_spots_at(100, 100, 400, 5), _spots_at(160, 160, 50, 4)])
    games = pl.DataFrame(
        {
            "is_radiant": [True, True],
            "pos": [5, 4],
            "games": pl.Series([200, 200], dtype=pl.Int32),
            "phase": pl.Series([0, 0], dtype=pl.Int8),
        }
    )
    mine = _events(
        [
            (9, 3, True, 30, "obs", 101.0, 99.0),  # winners' busiest square
            (9, 3, True, 200, "obs", 70.0, 180.0),  # far away
            (9, 3, True, 900, "obs", 101.0, 99.0),  # later stage: not in this view
            (9, 3, True, 100, "sen", 101.0, 99.0),  # sentry: not in this view
        ]
    )
    v = ward_view(spots, games, mine, True, 5, "obs", 0)
    assert not v.all_positions and v.winner_wards == 400 and v.per_game == 2.0
    assert v.n_mine == 2 and v.mine["busy"].to_list() == [True, False]
    assert abs(v.share.sum() - 1) < 1e-9
    # position 4 has fewer than MIN_SPOT_WARDS: every position on the side is used instead
    assert MIN_SPOT_WARDS > 50
    v4 = ward_view(spots, games, mine, True, 4, "obs", 0)
    assert v4.all_positions and v4.winner_wards == 450 and v4.per_game is None
    # the other side has no winners' wards at all
    vd = ward_view(spots, games, mine.clear(), False, 5, "obs", 0)
    assert vd.winner_wards == 0 and vd.n_mine == 0 and not vd.busy.any()
    fig = ward_map_figure(v, "obs", True)
    assert len(fig.data) == 3  # heat layer, outline of the busiest spots, the player's wards


def test_ward_sentence_is_neutral_and_counts():
    spots = _spots_at(100, 100, 400, 5)
    games = pl.DataFrame(
        {
            "is_radiant": [True],
            "pos": [5],
            "games": pl.Series([200], dtype=pl.Int32),
            "phase": pl.Series([0], dtype=pl.Int8),
        }
    )
    one = _events([(9, 3, True, 30, "obs", 101.0, 99.0)])
    two = _events([(9, 3, True, 30, "obs", 70.0, 180.0), (9, 3, True, 40, "obs", 72.0, 180.0)])
    s1 = ward_sentence(ward_view(spots, games, one, True, 5, "obs", 0), "obs", 0, "Archon", 5)
    assert s1.startswith("You placed 1 observer before 10:00; winning Archon position 5")
    assert "2.0 on average" in s1 and "It was in their busiest spots" in s1
    s2 = ward_sentence(ward_view(spots, games, two, True, 5, "obs", 0), "obs", 0, "Archon", 5)
    assert "None of them were in their busiest spots" in s2
    s0 = ward_sentence(ward_view(spots, games, one.clear(), True, 5, "obs", 0), "obs", 0, "A", 5)
    assert s0.startswith("You placed 0 observers") and "busiest" not in s0
    for s in (s1, s2, s0):
        assert "mistake" not in s.lower() and "should" not in s.lower()


def test_benchmark_saves_and_loads_ward_spots(tmp_path):
    b = Benchmarks(
        peers=pl.DataFrame({"a": [1]}),
        pos_peers=pl.DataFrame({"a": [1]}),
        items=pl.DataFrame({"a": [1]}),
        ward_spots=_spots_at(100, 100, 3, 5),
        ward_games=pl.DataFrame({"is_radiant": [True], "pos": [5], "games": [1], "phase": [0]}),
    )
    b.save(tmp_path / "b")
    back = Benchmarks.load(tmp_path / "b")
    assert back.ward_spots.equals(b.ward_spots) and back.ward_games.equals(b.ward_games)
    (tmp_path / "b" / "ward_spots.parquet").unlink()  # a bundle from before D43
    (tmp_path / "b" / "ward_games.parquet").unlink()
    assert Benchmarks.load(tmp_path / "b").ward_spots.height == 0
