"""Leakage and correctness tests for the in-game state and draft features (DECISIONS D18)."""

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dotawise.draft import DraftStats, out_of_fold
from dotawise.features import ALL_STATE_FEATURES, bkb_id, build_features
from dotawise.normalize import stratz_to_canonical
from dotawise.pipeline import match_weights

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def canon():
    with gzip.open(FIX / "stratz_full_sample.json.gz", "rt") as f:
        t = stratz_to_canonical(json.load(f))
    return {k: pl.DataFrame(v, infer_schema_length=None) for k, v in t.items()}


def feats(c):
    return build_features(c["team_minute"], c["player_minute"], c["events"], c["players"])


def truncate(c, t):
    return {
        "team_minute": c["team_minute"].filter(pl.col("minute") <= t),
        "player_minute": c["player_minute"].filter(pl.col("minute") <= t),
        "events": c["events"].filter(pl.col("time_s") <= 60 * t),
        "players": c["players"],
    }


def test_columns(canon):
    assert feats(canon).columns == ["match_id", *ALL_STATE_FEATURES]


@pytest.mark.parametrize("t", [0, 1, 4, 9, 15, 22, 31, 39])
def test_state_features_use_only_past(canon, t):
    full = feats(canon).filter(pl.col("minute") == t)
    cut = feats(truncate(canon, t)).filter(pl.col("minute") == t)
    assert full.equals(cut), (full.to_dicts(), cut.to_dicts())


def test_dead_count_matches_definition(canon):
    """Dead at 60m iff death time s <= 60m < s + time_dead, recomputed by brute force."""
    f = feats(canon)
    d = canon["events"].filter(pl.col("kind") == "death")
    assert d["time_dead"].null_count() == 0
    for row in f.iter_rows(named=True):
        g = 60 * row["minute"]
        alive_mask = [s <= g < s + td for s, td in zip(d["time_s"], d["time_dead"], strict=True)]
        dead = d.filter(pl.Series(alive_mask))
        assert row["rad_dead"] == min(5, int(dead["is_radiant"].sum()))
        assert row["dire_dead"] == min(5, int((~dead["is_radiant"]).sum()))
    assert f["rad_dead"].max() > 0 and f["dire_dead"].max() > 0


def test_future_death_and_item_do_not_leak(canon):
    ev = canon["events"]
    mid = ev["match_id"][0]
    fake = pl.DataFrame(
        [
            {"match_id": mid, "time_s": 1230, "kind": "death", "is_radiant": True, "time_dead": 40},
            {
                "match_id": mid,
                "time_s": 1230,
                "kind": "purchase",
                "is_radiant": False,
                "item_id": bkb_id(),
            },
            {"match_id": mid, "time_s": 1230, "kind": "level", "is_radiant": True, "level": 6},
        ],
        schema={
            k: ev.schema[k]
            for k in ("match_id", "time_s", "kind", "is_radiant", "time_dead", "item_id", "level")
        },
    )
    c2 = {**canon, "events": pl.concat([ev, fake], how="diagonal")}
    a, b = feats(canon), feats(c2)
    assert a.filter(pl.col("minute") <= 20).equals(b.filter(pl.col("minute") <= 20))
    r_a = a.filter(pl.col("minute") == 21).row(0, named=True)
    r_b = b.filter(pl.col("minute") == 21).row(0, named=True)
    assert r_b["rad_dead"] == min(5, r_a["rad_dead"] + 1)
    assert r_b["bkb_diff"] == r_a["bkb_diff"] - 1
    assert r_b["lvl6_diff"] == r_a["lvl6_diff"] + 1


def test_networth_spread(canon):
    f = feats(canon).filter(pl.col("minute") == 20).row(0, named=True)
    pm = (
        canon["player_minute"]
        .filter(pl.col("minute") == 20)
        .join(canon["players"].select("slot", "is_radiant"), on="slot")
    )
    r = sorted(pm.filter(pl.col("is_radiant"))["networth"].to_list(), reverse=True)
    d = sorted(pm.filter(~pl.col("is_radiant"))["networth"].to_list(), reverse=True)
    assert f["max_nw_diff"] == r[0] - d[0]
    assert f["core_nw_diff"] == r[0] + r[1] - d[0] - d[1]


def test_level6_unknown_without_level_times(canon):
    ev = canon["events"].filter(pl.col("kind") != "level")
    f = build_features(canon["team_minute"], canon["player_minute"], ev, canon["players"])
    assert f["lvl6_diff"].is_null().all()


def _toy(n_matches: int, seed: int = 0):
    """Hero 1 always wins; others are coin flips."""
    rng = np.random.default_rng(seed)
    players, matches = [], []
    for mid in range(n_matches):
        rad_win = bool(rng.integers(0, 2))
        heroes = rng.choice(np.arange(2, 40), size=10, replace=False)
        if mid % 2 == 0:  # hero 1 plays on the winning side in half the games
            heroes[0 if rad_win else 5] = 1
        for i, h in enumerate(heroes):
            is_rad = i < 5
            players.append(
                {"match_id": mid, "hero_id": int(h), "is_radiant": is_rad, "won": is_rad == rad_win}
            )
        matches.append({"match_id": mid, "duration_s": 1800 + 60 * int(rng.integers(0, 30))})
    return pl.DataFrame(players), pl.DataFrame(matches)


def test_draft_stats_shrink_and_sign():
    p, m = _toy(400)
    st = DraftStats(k=30).fit(p, m)
    assert st.wr[1] > 0.8  # many games, all won
    rare = DraftStats(k=30).fit(p.filter(pl.col("match_id") < 2), m.filter(pl.col("match_id") < 2))
    assert 0.5 < rare.wr[1] < 0.55  # one game: shrunk close to 50%
    d = st.transform(p).join(
        p.filter(pl.col("hero_id") == 1).select("match_id", "is_radiant"), on="match_id"
    )
    assert (d.filter(pl.col("is_radiant"))["draft_wr"] > 0).mean() > 0.9
    assert (d.filter(~pl.col("is_radiant"))["draft_wr"] < 0).mean() > 0.9


def test_out_of_fold_never_uses_own_match():
    """A hero seen in only one match gets no signal from that match's result."""
    p, m = _toy(200)
    lone = pl.DataFrame([{"match_id": 0, "hero_id": 999, "is_radiant": True, "won": True}])
    p2 = pl.concat(
        [p.filter(~((pl.col("match_id") == 0) & (pl.col("hero_id") == p["hero_id"][0]))), lone],
        how="vertical_relaxed",
    )
    oof = out_of_fold(p2, m).filter(pl.col("match_id") == 0)
    full = DraftStats().fit(p2, m).transform(p2.filter(pl.col("match_id") == 0))
    # In-sample, hero 999 looks like a winner; out-of-fold it is unknown (50%, logit 0).
    assert DraftStats().fit(p2, m).wr[999] > 0.5
    assert oof["draft_wr"][0] != full["draft_wr"][0]


def test_match_weights_sum_to_one_per_match():
    df = pl.DataFrame({"match_id": [1, 1, 1, 2, 2], "minute": [1, 2, 3, 1, 2]})
    w = match_weights(df)
    assert np.allclose(w, [1 / 3] * 3 + [1 / 2] * 2)


def _toy_pairs(n_matches: int, seed: int = 1):
    """Heroes 1+2 on one team always win; hero 3 always beats hero 4 head-to-head.
    Each hero alone is otherwise a coin flip, so only the pair statistics can explain it."""
    rng = np.random.default_rng(seed)
    players, matches = [], []
    pool = np.arange(10, 60)
    for mid in range(n_matches):
        heroes = list(rng.choice(pool, size=10, replace=False))
        kind = mid % 4
        if kind == 0:  # synergy pair together on a random side: that side wins
            side = int(rng.integers(0, 2))
            heroes[5 * side], heroes[5 * side + 1] = 1, 2
            rad_win = side == 0
        elif kind == 1:  # 1 and 2 split up: coin flip
            heroes[0], heroes[5] = 1, 2
            rad_win = bool(rng.integers(0, 2))
        elif kind == 2:  # 3 vs 4: 3's side wins
            side = int(rng.integers(0, 2))
            heroes[5 * side], heroes[5 * (1 - side)] = 3, 4
            rad_win = side == 0
        else:  # 3 and 4 together on a team: coin flip, balances their solo win rates
            side = int(rng.integers(0, 2))
            heroes[5 * side], heroes[5 * side + 1] = 3, 4
            rad_win = bool(rng.integers(0, 2))
        for i, h in enumerate(heroes):
            is_rad = i < 5
            players.append(
                {"match_id": mid, "hero_id": int(h), "is_radiant": is_rad, "won": is_rad == rad_win}
            )
        matches.append({"match_id": mid, "duration_s": 2000})
    return pl.DataFrame(players), pl.DataFrame(matches)


def test_synergy_and_counter_signs():
    p, m = _toy_pairs(800)
    st = DraftStats().fit(p, m)
    syn = {(a, b): v for a, b, v in st.syn.iter_rows()}
    ctr = {(a, b): v for a, b, v in st.ctr.iter_rows()}
    # Solo win rates absorb part of it (1 and 2 each win 75%, so the additive model already
    # expects ~90% together); the pair term holds the rest, ~0.1, far above pairs of noise heroes.
    assert syn[(1, 2)] > 0.07
    assert ctr[(3, 4)] > 0.07
    noise = [abs(v) for (a, b), v in syn.items() if a >= 10]
    assert np.median(noise) < 0.05

    # Features from Radiant's side flip with the side the pair is on.
    def one(rad, dire):
        rows = [{"match_id": 0, "hero_id": h, "is_radiant": True} for h in rad]
        rows += [{"match_id": 0, "hero_id": h, "is_radiant": False} for h in dire]
        return st.transform(pl.DataFrame(rows)).row(0, named=True)

    fill_r, fill_d = [20, 21, 22], [30, 31, 32]
    assert one([1, 2, *fill_r], [5, 6, *fill_d])["draft_syn"] > 0.07
    assert one([5, 6, *fill_r], [1, 2, *fill_d])["draft_syn"] < -0.07
    assert one([3, 7, *fill_r], [4, 8, *fill_d])["draft_counter"] > 0.07
    assert one([4, 7, *fill_r], [3, 8, *fill_d])["draft_counter"] < -0.07


def test_unseen_pairs_are_neutral():
    p, m = _toy_pairs(40)
    st = DraftStats().fit(p, m)
    rows = [
        {"match_id": 7, "hero_id": h, "is_radiant": i < 5} for i, h in enumerate(range(900, 910))
    ]
    r = st.transform(pl.DataFrame(rows)).row(0, named=True)
    assert r["draft_syn"] == 0 and r["draft_counter"] == 0 and r["draft_wr"] == 0


def test_pair_stats_out_of_fold():
    """A pair that appears in only one match must look neutral to that match's own row."""
    p, m = _toy_pairs(200)
    lone = pl.DataFrame(
        [
            {"match_id": 3, "hero_id": 901, "is_radiant": True, "won": True},
            {"match_id": 3, "hero_id": 902, "is_radiant": True, "won": True},
        ]
    )
    p3 = p.filter(~((pl.col("match_id") == 3) & pl.col("is_radiant") & (pl.col("hero_id") >= 10)))
    p3 = pl.concat([p3, lone], how="vertical_relaxed")
    in_sample = DraftStats().fit(p3, m)
    assert in_sample.syn.filter((pl.col("a") == 901) & (pl.col("b") == 902))["v"][0] > 0
    oof = out_of_fold(p3, m).filter(pl.col("match_id") == 3).row(0, named=True)
    fold_fit = DraftStats().fit(
        p3.filter(pl.col("match_id") % 5 != 3), m.filter(pl.col("match_id") % 5 != 3)
    )
    assert fold_fit.syn.filter((pl.col("a") == 901) & (pl.col("b") == 902)).height == 0
    assert oof == fold_fit.transform(p3.filter(pl.col("match_id") == 3)).row(0, named=True)


def test_od_building_keys_map_to_stratz_ids():
    from dotawise.normalize import od_building_npc

    assert od_building_npc("npc_dota_goodguys_tower1_top") == 16
    assert od_building_npc("npc_dota_goodguys_tower3_bot") == 24
    assert od_building_npc("npc_dota_goodguys_tower4") == 25
    assert od_building_npc("npc_dota_badguys_tower2_mid") == 30
    assert od_building_npc("npc_dota_badguys_tower4") == 35
    assert 38 <= od_building_npc("npc_dota_goodguys_range_rax_mid") <= 43
    assert 44 <= od_building_npc("npc_dota_badguys_melee_rax_bot") <= 49
    assert od_building_npc("npc_dota_badguys_fort") == 51


def test_building_counts_match_raw_tower_deaths(canon):
    """Final building counts equal a direct count of STRATZ towerDeaths by npcId range."""
    with gzip.open(FIX / "stratz_full_sample.json.gz", "rt") as fh:
        raw = json.load(fh)["towerDeaths"]
    last = feats(canon).sort("minute").row(-1, named=True)

    def n(rad, lo, hi, extra=()):
        return sum(
            1
            for d in raw
            if bool(d["isRadiant"]) == rad and (lo <= d["npcId"] <= hi or d["npcId"] in extra)
        )

    assert last["rad_t_lost"] == n(True, 16, 24) + n(True, 26, 34)
    assert last["dire_t_lost"] == n(False, 16, 24) + n(False, 26, 34)
    assert last["rad_rax_lost"] == n(True, 38, 49)
    assert last["dire_rax_lost"] == n(False, 38, 49)
    assert last["rad_t4_lost"] == n(True, 25, 25, (35,))
    assert last["rad_t_lost"] + last["dire_t_lost"] > 0


def test_dead_networth_matches_definition(canon):
    """Sum of networth (row m) of heroes with s <= 60m < s + time_dead, per side."""
    f = feats(canon)
    d = canon["events"].filter(pl.col("kind") == "death")
    pm = canon["player_minute"]
    for m in (5, 12, 20, 27, 35):
        g = 60 * m
        dead = d.filter((pl.col("time_s") <= g) & (pl.col("time_s") + pl.col("time_dead") > g))
        dead = dead.unique("slot")
        nw = pm.filter(pl.col("minute") == m).select("slot", "networth")
        j = dead.join(nw, on="slot")
        rad = j.filter(pl.col("is_radiant"))["networth"].sum()
        dire = j.filter(~pl.col("is_radiant"))["networth"].sum()
        r = f.filter(pl.col("minute") == m).row(0, named=True)
        assert (r["rad_dead_nw"], r["dire_dead_nw"]) == (rad, dire), m
        assert r["dead_nw_diff"] == rad - dire


def test_trajectory_features(canon):
    f = feats(canon).sort("minute")
    lead = f["nw_lead"].to_list()
    for m in (1, 10, 25):
        r = f.row(m, named=True)
        assert r["nw_lead_max"] == max(lead[: m + 1])
        assert r["nw_lead_min"] == min(lead[: m + 1])
        assert r["d_nw_1"] == lead[m] - lead[m - 1]
    assert f.filter(pl.col("minute") < 10)["d_nw_10"].is_null().all()


def test_draft_reach_rates_and_minute_selection():
    """Hero 1 wins only games that go past 40 minutes: reach-40 rate high, reach-0 near 50%."""
    from dotawise.draft import draft_wr_at_minute

    rng = np.random.default_rng(3)
    players, matches = [], []
    for mid in range(600):
        heroes = rng.choice(np.arange(2, 60), size=10, replace=False)
        long_game = mid % 2 == 0
        side = int(rng.integers(0, 2))
        heroes[5 * side] = 1
        rad_win = (side == 0) if long_game else (side == 1)
        for i, h in enumerate(heroes):
            players.append(
                {"match_id": mid, "hero_id": int(h), "is_radiant": i < 5, "won": (i < 5) == rad_win}
            )
        matches.append({"match_id": mid, "duration_s": 50 * 60 if long_game else 25 * 60})
    p, m = pl.DataFrame(players), pl.DataFrame(matches)
    st = DraftStats().fit(p, m)
    assert abs(st.wr[1] - 0.5) < 0.05
    assert st.wr_reach[40][1] > 0.9 and st.wr_reach[0][1] < 0.55
    one = pl.DataFrame(
        [
            {"match_id": 0, "hero_id": h, "is_radiant": i < 5}
            for i, h in enumerate([1, *range(70, 79)])
        ]
    )
    tr = st.transform(one)
    f = pl.DataFrame({"match_id": [0, 0, 0], "minute": [5, 25, 45]}).join(tr, on="match_id")
    f = draft_wr_at_minute(f).sort("minute")
    assert f["draft_wr_t"][0] == f["draft_wr_r0"][0]
    assert f["draft_wr_t"][1] == f["draft_wr_r20"][1]
    assert f["draft_wr_t"][2] == f["draft_wr_r40"][2] > 2.0
