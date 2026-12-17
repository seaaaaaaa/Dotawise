import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dotawise.normalize import stratz_to_canonical
from dotawise.pipeline import features_for
from dotawise.source_check import input_gaps, opendota_tables, without_inventory
from dotawise.tables import TABLE_NAMES

FIX = Path(__file__).parent / "fixtures"
MID = 9101296315


def _load(name: str) -> dict:
    with gzip.open(FIX / name, "rt") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def both():
    s = stratz_to_canonical(_load(f"both_{MID}_stratz.json.gz"))
    sz = {k: pl.DataFrame(s[k], infer_schema_length=None) for k in TABLE_NAMES}
    # The fixture predates death timers and level-up events (D32); add them as the live schema has.
    for c, dt in (("time_dead", pl.Float64), ("level", pl.Int64)):
        if c not in sz["events"].columns:
            sz["events"] = sz["events"].with_columns(pl.lit(None, dtype=dt).alias(c))
    od = opendota_tables([_load(f"both_{MID}_opendota.json.gz")], {MID: 191}, like=sz)
    return sz, od


def test_opendota_tables_take_the_stratz_schema(both):
    sz, od = both
    assert "aegis_minute" not in od
    for k in TABLE_NAMES:
        assert set(sz[k].columns) <= set(od[k].columns), k
    assert od["events"]["time_dead"].null_count() == od["events"].height


def test_without_inventory_drops_only_aegis():
    t = {"matches": pl.DataFrame({"a": [1]}), "aegis_minute": pl.DataFrame({"b": [1]})}
    assert list(without_inventory(t)) == ["matches"]


def test_same_match_gives_close_model_inputs(both):
    sz, od = both
    a = features_for(sz, [MID], False, None)
    b = features_for(od, [MID], False, None)
    feats = ["nw_lead", "xp_lead", "kill_diff"]
    g = {r["feature"]: r for r in input_gaps(a, b, feats).to_dicts()}
    # Networth and XP leads agree to a few percent of their spread (D7); counts nearly always.
    assert g["nw_lead"]["mean_abs_diff"] < 0.1 * g["nw_lead"]["ref_scale"]
    assert g["xp_lead"]["mean_abs_diff"] < 0.1 * g["xp_lead"]["ref_scale"]
    # OpenDota's kill log misses kills (2 of 93 here, D7) and a missed kill stays missing in every
    # later minute: 1.9 on average on this match. Guard against it getting worse.
    assert g["kill_diff"]["mean_abs_diff"] <= 2.5
    # Buildings are not compared here: this STRATZ fixture predates building events (D20).


def test_input_gaps_counts_one_side_missing_as_a_difference():
    a = pl.DataFrame({"match_id": [1, 1], "minute": [5, 10], "x": [1.0, 2.0]})
    b = pl.DataFrame({"match_id": [1, 1], "minute": [5, 10], "x": [1.0, None]})
    r = input_gaps(a, b, ["x"]).row(0, named=True)
    assert r["mean_abs_diff"] == 0.0
    assert r["share_differ"] == 0.5
    assert np.isclose(r["ref_scale"], 0.5)


def test_levels_from_xp_crosses_each_threshold_once():
    from dotawise.normalize import LEVEL_XP, levels_from_xp

    xp = [0, 150, 600, None, 2500, 2500, 3300]
    assert levels_from_xp(xp) == [(120, 2), (120, 3), (240, 4), (240, 5), (240, 6), (360, 7)]
    assert levels_from_xp([LEVEL_XP[30] + 1]) == [(0, lv) for lv in range(2, 31)]


def test_opendota_match_gets_level_six(both):
    sz, od = both
    a = features_for(sz, [MID], False, None)
    b = features_for(od, [MID], False, None)
    assert b["lvl6_diff"].null_count() == 0
    g = input_gaps(a, b, ["lvl6_diff"]).row(0, named=True)
    if g["mean_abs_diff"] is not None:  # the fixture may predate level events
        assert g["mean_abs_diff"] < 0.5
