"""STRATZ <-> OpenDota conversion, tested on match 9101296315, parsed in both sources.

The STRATZ fixture comes from the feasibility run's detail query, which didn't request
durationSeconds/didRadiantWin; those two values are copied from OpenDota (they're match facts,
not per-minute data, so this doesn't weaken the test).
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from dotawise.normalize import opendota_to_canonical, stratz_to_canonical

FIX = Path(__file__).parent / "fixtures"


def load(name: str) -> dict:
    with gzip.open(FIX / name, "rt") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def both():
    s = stratz_to_canonical(load("both_9101296315_stratz.json.gz"))
    o = opendota_to_canonical(load("both_9101296315_opendota.json.gz"), game_version_id=191)
    return s, o


def per_hero(t: dict, col: str) -> dict[int, np.ndarray]:
    slot_hero = {p["slot"]: p["hero_id"] for p in t["players"]}
    out: dict[int, list] = {}
    for r in sorted(t["player_minute"], key=lambda r: (r["slot"], r["minute"])):
        out.setdefault(slot_hero[r["slot"]], []).append(r[col])
    return {h: np.array(v, dtype=float) for h, v in out.items()}


def team(t: dict, col: str) -> np.ndarray:
    return np.array(
        [r[col] for r in sorted(t["team_minute"], key=lambda r: r["minute"])], dtype=float
    )


def test_same_minute_grid(both):
    s, o = both
    assert s["matches"][0]["n_minutes"] == o["matches"][0]["n_minutes"] == 54
    assert len(s["team_minute"]) == len(o["team_minute"]) == 54
    assert {p["hero_id"] for p in s["players"]} == {p["hero_id"] for p in o["players"]}
    assert [p["is_radiant"] for p in sorted(s["players"], key=lambda p: p["slot"])] == [
        True
    ] * 5 + [False] * 5


def test_player_networth_matches(both):
    s, o = both
    sn, on = per_hero(s, "networth"), per_hero(o, "networth")
    for h in sn:
        assert np.nanmean(np.abs(sn[h] - on[h])) < 20, h  # measured: 2-13 gold


def test_team_networth_lead_matches(both):
    s, o = both
    d = np.abs(team(s, "nw_lead") - team(o, "nw_lead"))
    assert np.nanmean(d) < 60  # measured: 38 gold
    # One tick-alignment spike (minute 28: 1,369 gold); every other minute is within 130.
    assert np.sum(d > 200) <= 1


def test_team_xp_lead_matches(both):
    s, o = both
    d = np.abs(team(s, "xp_lead") - team(o, "xp_lead"))
    assert np.nanmean(d) < 200  # measured: 115 XP; a one-minute misalignment gives ~3000


def test_xp_trickle_removed(both):
    s, o = both
    sx, ox = per_hero(s, "xp"), per_hero(o, "xp")
    for h in sx:
        rel = np.nanmean(np.abs(sx[h] - ox[h])[1:] / (np.abs(sx[h][1:]) + 100))
        assert rel < 0.02, h  # without the correction this is 6-12%


def test_last_hits_match_early_and_roughly_late(both):
    s, o = both
    sl, ol = per_hero(s, "lh"), per_hero(o, "lh")
    for h in sl:
        assert np.max(np.abs(sl[h][:11] - ol[h][:11])) <= 1, h  # minutes 0-10
        assert np.nanmean(np.abs(sl[h] - ol[h])) / (np.nanmax(ol[h]) + 1) < 0.05, h


def test_events_align(both):
    s, o = both

    def times(t, kind):
        return sorted((e["hero_id"], e["time_s"]) for e in t["events"] if e["kind"] == kind)

    a, b = times(s, "obs"), times(o, "obs")
    assert len(a) == len(b) > 0
    assert all(ha == hb and abs(ta - tb) <= 2 for (ha, ta), (hb, tb) in zip(a, b, strict=True))

    # Kills: STRATZ matches the scoreboard exactly; OpenDota's kills_log misses 2 of 93.
    scoreboard = {p["hero_id"]: p["kills"] for p in o["players"]}
    for h, k in scoreboard.items():
        assert sum(1 for e in s["events"] if e["kind"] == "kill" and e["hero_id"] == h) == k
    sk, ok = times(s, "kill"), times(o, "kill")
    matched = sum(any(h == h2 and abs(t - t2) <= 2 for h2, t2 in sk) for h, t in ok)
    assert matched == len(ok) and len(ok) >= 0.97 * len(sk)
    assert abs(team(s, "radiant_kills")[-1] - team(o, "radiant_kills")[-1]) <= 2


def test_purchases_map_to_same_items(both):
    s, o = both

    def items(t):
        return sorted((e["hero_id"], e["item_id"]) for e in t["events"] if e["kind"] == "purchase")

    a, b = items(s), items(o)
    common = len(set(a) & set(b)) / max(len(set(a)), 1)
    assert common > 0.95


def test_states_not_deltas(both):
    s, _ = both
    for h, v in per_hero(s, "lh").items():
        assert np.all(np.diff(v[~np.isnan(v)]) >= 0), h  # running totals never decrease


def test_opendota_rank_is_mean_tier_on_stratz_scale():
    from dotawise.normalize import opendota_rank

    players = [{"rank_tier": t} for t in (31, 33, 35, None, 85)]
    assert opendota_rank({"players": players}) == round((31 + 33 + 35 + 80) / 4)
    assert opendota_rank({"players": [{"rank_tier": None}]}) is None
    assert opendota_rank({}) is None
