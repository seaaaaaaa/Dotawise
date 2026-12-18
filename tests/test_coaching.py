import numpy as np
import polars as pl

from dotawise.coaching import (
    curve_facts,
    focus_from_gap,
    game_story,
    game_vs_winners,
    mmss,
    settled_from,
    suggestions,
    this_game_notes,
    verdict,
    why_it_moved,
)
from dotawise.moments import KeyMoment


def test_mmss():
    assert mmss(4.5) == "4:30"
    assert mmss(21.999) == "22:00"


def test_why_it_moved_uses_swing_direction_and_offset():
    drivers = [("Gold lead", -19.0), ("Kills", 3.0), ("XP and levels", -5.0), ("Draft", 0.4)]
    s = why_it_moved(drivers, -27.0)
    assert s == (
        "Mostly the gold lead (-19 of -27 points), then XP and levels (-5); "
        "kills pulled the other way (+3)."
    )


def test_why_it_moved_none_when_nothing_big_enough():
    assert why_it_moved([("Gold lead", 0.4)], 6.0) is None
    assert why_it_moved([("Gold lead", -3.0)], 6.0) is None


def test_settled_from():
    m = np.arange(6)
    assert settled_from(m, np.array([0.5, 0.6, 0.4, 0.45, 0.6, 0.7])) == 4
    assert settled_from(m, np.full(6, 0.7)) is None


def test_curve_facts_ignores_minute_zero():
    m = np.arange(12)
    p = np.array([0.1] + [0.6] * 10 + [0.8])
    f = curve_facts(m, p)
    assert f.low == 0.6 and f.low_min == 1
    assert f.high == 0.8 and f.high_min == 11
    assert f.at_10 == 0.6


def test_game_story_comeback_and_turning_point():
    m = np.arange(41)
    p = np.concatenate([np.linspace(0.5, 0.2, 31), np.linspace(0.3, 0.8, 10)])
    km = KeyMoment(35, 0.4, 0.6, drivers=[("Buildings", 15.0), ("Gold lead", 5.0)])
    story = game_story(curve_facts(m, p), [km], won=True, end_min=40)
    text = " ".join(story)
    assert "comeback" in text
    assert "35:00 (+20 points); the model reacted mostly to buildings." in text
    assert "mistake" not in text.lower()


def test_game_story_no_moments():
    m = np.arange(20)
    story = game_story(curve_facts(m, np.full(20, 0.4)), [], won=False, end_min=19)
    assert story[-1] == "No single minute swung the game: it moved gradually."
    assert "behind for the whole game" in story[-2]


def _gap(**kw):
    r = {
        "metric": "first_obs_min",
        "label": "first observer ward",
        "unit": "min",
        "direction": -1,
        "n_games": 5,
        "peer": 5.5,
        "est": 7.25,
        "p_behind": 0.9,
    }
    return r | kw


def test_focus_minutes_and_counts():
    f = focus_from_gap(_gap(), "support", "Lion")
    assert f.title == "Place your first observer ward earlier"
    assert "by 5:30" in f.target and "7:15" in f.target and "on Lion" in f.target
    assert "5 of your games" in f.evidence and "90%" in f.evidence
    w = focus_from_gap(
        _gap(metric="obs_10", label="observer wards by 10:00", unit="wards", direction=1,
             peer=1.5, est=1.1),
        "support",
    )  # fmt: skip
    assert "at least 1.5" in w.target
    k = focus_from_gap(_gap(metric="key_item_min", label="Glimmer Cape"), "support", "Lion")
    assert k.title == "Finish your Glimmer Cape sooner"


def test_verdict_respects_direction():
    assert verdict(1.0, +1) == "Above average"
    assert verdict(1.0, -1) == "Below average"
    assert verdict(0.2, -1) == "About average"
    assert verdict(None, 1) == "No data"


def test_game_vs_winners_one_row_per_role_measure():
    rows = pl.DataFrame(
        {
            "metric": ["deaths_10", "kp"],
            "x": [3.0, 70.0],
            "mu": [1.2, 60.0],
            "z": [1.8, 0.7],
        }
    )
    t = game_vs_winners(rows, "offlane", {"key_item_min": "Blink Dagger"})
    assert t.height == 6
    d = {r["Measure"]: r for r in t.iter_rows(named=True)}
    assert d["Deaths before 10:00"]["Compared"] == "Below average"
    assert d["Kill participation"]["This game"] == "70%"
    assert d["Blink Dagger"]["This game"] == "—"
    assert d["Blink Dagger"]["Compared"] == "No data"


def test_count_formatting():
    t = game_vs_winners(
        pl.DataFrame({"metric": ["deaths_10", "lh_10"], "x": [1.0, 43.0], "mu": [0.8, 44.3],
                      "z": [0.2, -0.1]}),
        "mid",
    )  # fmt: skip
    d = {r["Measure"]: r for r in t.iter_rows(named=True)}
    assert d["Deaths before 10:00"]["This game"] == "1"
    assert d["Deaths before 10:00"]["Winners' average"] == "0.8"
    assert d["Last hits at 10:00"]["Winners' average"] == "44"


def test_focus_wording_edge_cases():
    f = focus_from_gap(
        _gap(metric="lane_lh_diff_10", label="last-hit lead", unit="lead", direction=1,
             peer=-0.3, est=-7.0, n_games=1),
        "offlane",
    )  # fmt: skip
    assert "at least +0," in f.target and "-7" in f.target
    assert "your one game" in f.evidence


def _gaps_frame():
    base = {"unit": "deaths", "n_games": 6, "peer": 2.0}
    rows = [  # direction -1: fewer is better; z_est > 0 means worse
        {"metric": "deaths_10", "label": "deaths before 10:00", "direction": -1, "z_est": 0.9,
         "p_behind": 0.95, "my_raw": 3.0, "est": 2.6},
        {"metric": "deaths_20", "label": "deaths before 20:00", "direction": -1, "z_est": 0.5,
         "p_behind": 0.85, "my_raw": 2.8, "est": 2.4},
        {"metric": "kp", "label": "kill participation", "direction": 1, "z_est": -0.3,
         "p_behind": 0.70, "my_raw": 55.0, "est": 57.0, "unit": "%", "peer": 60.0},
        # likely behind on the estimate, but my own games are on the better side: never shown
        {"metric": "obs_10", "label": "observer wards by 10:00", "direction": 1, "z_est": -0.4,
         "p_behind": 0.9, "my_raw": 2.5, "est": 1.8, "unit": "wards"},
        {"metric": "first_obs_min", "label": "first observer ward", "direction": -1,
         "z_est": -0.8, "p_behind": 0.05, "my_raw": 3.5, "est": 4.0, "unit": "min",
         "peer": 5.5},
    ]  # fmt: skip
    return pl.DataFrame([base | r for r in rows])


def test_suggestions_tiers():
    s = suggestions(_gaps_frame(), "support")
    assert [f.title for f in s["focus"]] == [
        "Die less often before 10:00",
        "Die less often before 20:00",
    ]
    assert [f.title for f in s["watch"]] == ["Be part of more of your team's kills"]
    assert [f.title for f in s["keep"]] == ["First observer ward"]
    assert "4:00" in s["keep"][0].target and "95%" in s["keep"][0].evidence
    all_titles = " ".join(f.title for v in s.values() for f in v)
    assert "observer wards by 10:00" not in all_titles.lower()


def test_suggestions_respect_k_and_empty():
    assert len(suggestions(_gaps_frame(), "support", k=1)["focus"]) == 1
    empty = suggestions(_gaps_frame().head(0), "support")
    assert empty == {"focus": [], "watch": [], "keep": []}


def test_this_game_notes_only_clear_misses():
    rows = pl.DataFrame(
        {
            "metric": ["deaths_10", "kp", "lane_xp_diff_10", "key_item_min"],
            "x": [4.0, 50.0, -900.0, 30.0],
            "mu": [1.2, 60.0, 100.0, 22.0],
            "z": [2.5, -0.7, -1.2, 1.6],  # kp only 0.7 spreads worse: not a note
        }
    )
    notes = this_game_notes(rows, "offlane", {"key_item_min": "Blink Dagger"})
    assert [n.title for n in notes] == [
        "Die less often before 10:00",
        "Finish your Blink Dagger sooner",
        "Come out of lane with a better XP lead",
    ]
    assert notes[1].target == "This game: 30:00; winners' average: 22:00."
    assert this_game_notes(rows, "offlane", k=1)[0].title == "Die less often before 10:00"


def test_suggestions_order_by_estimated_gain():
    from dotawise.coaching import suggestions

    gaps = pl.DataFrame(
        {
            "metric": ["obs_10", "deaths_10", "sen_10"],
            "label": ["observer wards by 10:00", "deaths before 10:00", "sentry wards by 10:00"],
            "unit": ["wards", "deaths", "wards"],
            "direction": [1, -1, 1],
            "est": [1.0, 3.0, 1.0],
            "peer": [3.0, 2.0, 2.0],
            "my_raw": [1.0, 3.2, 0.8],
            "z_est": [-2.0, 0.5, -1.5],
            "p_behind": [0.95, 0.9, 0.93],
            "n_games": [10, 10, 10],
        }
    )
    plain = suggestions(gaps, "support")["focus"]
    assert [f.title.split()[1] for f in plain][:1] == ["more"]  # biggest z gap first
    eff = {
        ("support", "deaths_10"): {"effect": 3.6, "clear": True, "late": False},
        ("support", "obs_10"): {"effect": 0.2, "clear": True, "late": False},
    }
    ranked = suggestions(gaps, "support", effects=eff)["focus"]
    assert ranked[0].title == "Die less often before 10:00" and ranked[0].gain == 3.6
    assert "+3.6 points of win chance" in ranked[0].evidence
    assert ranked[1].gain == 0.4 and "points of win chance" not in ranked[1].evidence  # < 0.5
    assert ranked[2].gain is None


def test_suggestions_leave_out_contradicted_goals():
    from dotawise.coaching import suggestions

    gaps = pl.DataFrame(
        {
            "metric": ["kp", "deaths_10"],
            "label": ["kill participation", "deaths before 10:00"],
            "unit": ["%", "deaths"],
            "direction": [1, -1],
            "est": [50.0, 3.0],
            "peer": [60.0, 2.0],
            "my_raw": [48.0, 3.2],
            "z_est": [-2.0, 0.6],
            "p_behind": [0.95, 0.9],
            "n_games": [10, 10],
        }
    )
    eff = {("support", "kp"): {"effect": -1.9, "clear": True, "late": True}}
    titles = [f.title for f in suggestions(gaps, "support", effects=eff)["focus"]]
    assert titles == ["Die less often before 10:00"]
    assert len(suggestions(gaps, "support")["focus"]) == 2  # without estimates: unchanged
