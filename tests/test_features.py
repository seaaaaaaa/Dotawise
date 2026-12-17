"""Leakage tests: features at minute t must not change when the future is removed."""

import gzip
import json
from pathlib import Path

import polars as pl
import pytest

from dotawise.features import ALL_STATE_FEATURES, build_features
from dotawise.normalize import stratz_to_canonical

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def canon():
    with gzip.open(FIX / "both_9101296315_stratz.json.gz", "rt") as f:
        t = stratz_to_canonical(json.load(f))
    return {k: pl.DataFrame(v, infer_schema_length=None) for k, v in t.items()}


def truncate(c: dict[str, pl.DataFrame], t: int) -> dict[str, pl.DataFrame]:
    """Everything we would know at game time 60*t."""
    return {
        "team_minute": c["team_minute"].filter(pl.col("minute") <= t),
        "player_minute": c["player_minute"].filter(pl.col("minute") <= t),
        "events": c["events"].filter(pl.col("time_s") <= 60 * t),
        "players": c["players"],
    }


def feats(c, **kw):
    return build_features(c["team_minute"], c["player_minute"], c["events"], c["players"], **kw)


@pytest.mark.parametrize("t", [0, 1, 3, 5, 10, 17, 30, 52])
def test_features_at_t_use_only_past(canon, t):
    full = feats(canon, with_heroes=True).filter(pl.col("minute") == t)
    cut = feats(truncate(canon, t), with_heroes=True).filter(pl.col("minute") == t)
    assert full.height == cut.height == 1
    assert full.equals(cut), (full.to_dicts(), cut.to_dicts())


def test_future_events_do_not_leak(canon):
    """Inject a fake tower kill at 20:30 and check minutes <= 20 are untouched."""
    ev = canon["events"]
    fake = pl.DataFrame(
        [
            {
                "match_id": ev["match_id"][0],
                "time_s": 20 * 60 + 30,
                "kind": "tower_lost",
                "is_radiant": True,
            }
        ],
        schema={k: ev.schema[k] for k in ("match_id", "time_s", "kind", "is_radiant")},
    )
    c2 = {**canon, "events": pl.concat([ev, fake], how="diagonal")}
    a = feats(canon).filter(pl.col("minute") <= 20)
    b = feats(c2).filter(pl.col("minute") <= 20)
    assert a.equals(b)
    a21 = feats(canon).filter(pl.col("minute") == 21)
    b21 = feats(c2).filter(pl.col("minute") == 21)
    assert not a21.equals(b21)  # ...and the event does show up from minute 21


def test_feature_columns_and_lags(canon):
    f = feats(canon)
    assert f.columns == ["match_id", *ALL_STATE_FEATURES]
    assert f.filter(pl.col("minute") < 3)["d_nw_3"].is_null().all()
    r = f.filter(pl.col("minute") == 10).row(0, named=True)
    r7 = f.filter(pl.col("minute") == 7).row(0, named=True)
    assert r["d_nw_3"] == r["nw_lead"] - r7["nw_lead"]


def test_hero_encoding(canon):
    f = feats(canon, with_heroes=True)
    hcols = [c for c in f.columns if c.startswith("h") and c[1:].isdigit()]
    assert len(hcols) == 10
    row = f.row(0, named=True)
    assert sum(row[c] for c in hcols) == 0  # five +1 (Radiant) and five -1 (Dire)


def test_every_feature_list_is_registered():
    from dotawise.pipeline import FEATURE_SETS, feature_list

    for fs in FEATURE_SETS:
        assert feature_list(fs)
    assert "v5" in FEATURE_SETS
