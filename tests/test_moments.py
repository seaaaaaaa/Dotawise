import numpy as np
import polars as pl

from dotawise.moments import describe, find_swings, key_moments, my_team_curve, team_fight


def test_find_swings_largest_and_spaced():
    p = np.array([0.5, 0.5, 0.52, 0.30, 0.28, 0.27, 0.45, 0.47, 0.48, 0.80, 0.81])
    assert find_swings(p, k=3, early_minutes=0) == [3, 6, 9]
    # Adjacent big swings: the second-largest within 3 minutes is skipped.
    q = np.array([0.5, 0.2, 0.6, 0.6, 0.6, 0.7])
    assert find_swings(q, k=2, min_gap=3, early_minutes=0) == [2, 5]
    assert find_swings(np.array([0.5])) == []


def test_early_swings_need_15_points_and_are_replaced_by_later_ones():
    p = np.full(30, 0.5)
    p[3:] -= 0.12  # 12-point drop at minute 3: too small that early
    p[8:] += 0.20  # 20-point rise at minute 8: big enough
    p[11:] -= 0.11  # 11-point drop at minute 11: counts (after minute 10)
    p[20:] += 0.06  # 6-point rise at minute 20: counts
    assert find_swings(p, k=3) == [8, 11, 20]
    p[10:] += 0.14  # 14 points exactly at minute 10 is still "early"
    assert 10 not in find_swings(p, k=3)
    assert find_swings(p, k=3, early_minutes=0)[:2] == [3, 8]  # the old rule


def test_find_swings_ignores_small_moves():
    p = np.array([0.50, 0.51, 0.49, 0.50, 0.60, 0.61, 0.60, 0.62])
    assert find_swings(p, k=3, early_minutes=0) == [4]  # only the 10-point move counts
    assert find_swings(np.full(20, 0.5) + np.arange(20) * 0.01) == []


def test_curve_flips_for_dire():
    p = np.array([0.6, 0.7])
    assert np.allclose(my_team_curve(p, False), [0.4, 0.3])


def players():
    return pl.DataFrame(
        {
            "slot": list(range(10)),
            "hero_id": [29, 86, 88, 102, 5, 1, 2, 3, 4, 6],
            "is_radiant": [True] * 5 + [False] * 5,
        }
    )


def events():
    rows = [
        # Team fight at ~22:40: me (slot 0) + one ally die, two enemies die.
        {"time_s": 1355, "kind": "death", "slot": 0, "hero_id": 29, "is_radiant": True},
        {"time_s": 1360, "kind": "death", "slot": 1, "hero_id": 86, "is_radiant": True},
        {"time_s": 1362, "kind": "death", "slot": 6, "hero_id": 2, "is_radiant": False},
        {"time_s": 1366, "kind": "death", "slot": 7, "hero_id": 3, "is_radiant": False},
        {"time_s": 1370, "kind": "tower_lost", "slot": None, "hero_id": None, "is_radiant": True},
        {
            "time_s": 1375,
            "kind": "purchase",
            "slot": 5,
            "hero_id": 1,
            "is_radiant": False,
            "item_id": 1,
        },  # Blink Dagger (2250)
        {"time_s": 300, "kind": "death", "slot": 2, "hero_id": 88, "is_radiant": True},
    ]
    return pl.DataFrame(rows, infer_schema_length=None)


def test_describe_window_and_wording():
    notes = describe(23, events(), players(), my_slot=0)
    text = " ".join(notes)
    assert "Team fight around 22:35" in text
    assert "2 enemy deaths" in text and "2 allied deaths" in text
    assert "You were among the allied deaths." in text
    assert "Your team lost 1 tower." in text
    assert "Enemy Anti-Mage completed Blink Dagger." in text
    assert "mistake" not in text.lower()
    # The minute-5 death is outside the window.
    assert "5:00" not in text


def test_quiet_window_note():
    notes = describe(40, events(), players(), my_slot=0)
    assert notes[0].startswith("No fight or objective")


def test_key_moments_end_to_end():
    p = np.full(30, 0.5)
    p[23:] = 0.3
    km = key_moments(p, events(), players(), my_slot=0, k=1)
    assert km[0].minute == 23
    assert round(km[0].delta, 2) == -0.2
    assert "fell from 50% to 30%" in km[0].headline()


def test_roshan_and_building_notes():
    import polars as pl

    from dotawise.moments import describe

    ps = pl.DataFrame(
        [{"match_id": 1, "slot": i, "hero_id": 1 + i, "is_radiant": i < 5} for i in range(10)]
    )
    ev = pl.DataFrame(
        [
            {
                "match_id": 1,
                "time_s": 1190,
                "kind": "tower_lost",
                "is_radiant": False,
                "npc_id": 27,
            },
            {
                "match_id": 1,
                "time_s": 1195,
                "kind": "tower_lost",
                "is_radiant": False,
                "npc_id": 44,
            },
            {
                "match_id": 1,
                "time_s": 1196,
                "kind": "tower_lost",
                "is_radiant": False,
                "npc_id": 37,
            },
            {"match_id": 1, "time_s": 1197, "kind": "tower_lost", "is_radiant": True, "npc_id": 16},
        ]
    )
    aegis = pl.DataFrame(
        {"match_id": [1, 1], "minute": [19, 20], "rad_rosh": [0, 0], "dire_rosh": [0, 1]}
    )
    notes = describe(20, ev, ps, my_slot=0, aegis=aegis)
    assert "The enemy took Roshan (Aegis)." in notes
    assert "Your team destroyed 1 tower." in notes
    assert "Your team destroyed 1 barracks." in notes
    assert "Your team lost 1 tower." in notes
    assert not any("filler" in n or "2 towers" in n for n in notes)
    # From the Dire player's side the same Roshan is "Your team".
    assert "Your team took Roshan (Aegis)." in describe(20, ev, ps, my_slot=7, aegis=aegis)


def test_swings_without_a_team_fight_need_20_points():
    p = np.full(40, 0.5)
    p[15:] += 0.12  # 12-point rise at 15: pick-offs only, too small
    p[23:] -= 0.15  # 15-point drop at 23: a team fight, counts
    p[30:] += 0.25  # 25-point rise at 30: no fight, but big enough
    p[35:] -= 0.07  # 7-point drop at 35: no fight, too small
    fights = {23}
    assert find_swings(p, k=3, is_fight=lambda m: m in fights) == [23, 30]
    assert find_swings(p, k=3) == [15, 23, 30]  # without fight information: the old rule
    fights.add(15)
    assert find_swings(p, k=3, is_fight=lambda m: m in fights) == [15, 23, 30]


def test_team_fight_matches_the_note():
    ev = events()
    assert team_fight(23, ev)  # 4 deaths within 11 s
    assert "Team fight" in describe(23, ev, players(), my_slot=0)[0]
    assert not team_fight(6, ev)  # one death at 5:00
    assert describe(6, ev, players(), my_slot=0)[0].startswith("Pick-offs")
    assert not team_fight(40, ev)


def test_key_moments_skip_small_pick_offs():
    p = np.full(30, 0.5)
    p[6:] = 0.35  # 15-point drop at minute 6 with one death: early and no fight
    p[23:] = 0.20  # 15-point drop at minute 23 with the team fight
    km = key_moments(p, events(), players(), my_slot=0, k=3)
    assert [m.minute for m in km] == [23]
