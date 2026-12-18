"""Key moments: the largest win-probability swings in one of my games (SPEC §6.2).

Wording rule: these are "key moments", never "mistakes". A swing can come from any of the ten
players; the description lists what happened nearby without assigning blame.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from .normalize import constants

BIG_ITEM_COST = 2000
WINDOW_BEFORE_S = 30  # events slightly before the minute window often drive the swing
FIGHT_WINDOW_S = 20
FIGHT_MIN_DEATHS = 3


@dataclass
class KeyMoment:
    minute: int
    p_before: float
    p_after: float
    notes: list[str] = field(default_factory=list)
    # What moved the model (D28): [(feature group, win-chance points)], sums to the swing.
    drivers: list[tuple[str, float]] = field(default_factory=list)

    @property
    def delta(self) -> float:
        return self.p_after - self.p_before

    def headline(self) -> str:
        arrow = "rose" if self.delta > 0 else "fell"
        return (
            f"{self.minute}:00 — win chance {arrow} from {self.p_before:.0%} to "
            f"{self.p_after:.0%} ({self.delta * 100:+.0f} pts)"
        )


def my_team_curve(p_radiant: np.ndarray, my_is_radiant: bool) -> np.ndarray:
    return p_radiant if my_is_radiant else 1.0 - p_radiant


MIN_SWING = 0.05  # 5 points; smaller one-minute moves are noise, not moments (DEFINITIONS)
# Early game (minute <= EARLY_MINUTES) needs a bigger swing (DECISIONS D27): in the 10-game
# review 5 of 6 early moments were "not useful" (small pick-offs, and the model moving off its
# draft-only estimate at minute 1), against 22 of 24 useful later.
EARLY_MINUTES = 10
EARLY_MIN_SWING = 0.15
# A swing with no team fight in its window (pick-offs, or no deaths at all) needs 20 points
# (DECISIONS D49, set 2026-12-19 before the last 6 review games). In the 14 reviewed games team
# fights were 23 of 25 useful and pick-offs 5 of 10; the misses were small (median 14 points).
NO_FIGHT_MIN_SWING = 0.20


def find_swings(
    p: np.ndarray,
    k: int = 3,
    min_gap: int = 3,
    min_swing: float = MIN_SWING,
    early_minutes: int = EARLY_MINUTES,
    early_min_swing: float = EARLY_MIN_SWING,
    is_fight: Callable[[int], bool] | None = None,
    no_fight_min_swing: float = NO_FIGHT_MIN_SWING,
) -> list[int]:
    """Minutes t (>= 1) with the largest |p[t] - p[t-1]|, at least `min_gap` minutes apart.

    Only moves of at least `min_swing` count (`early_min_swing` up to minute `early_minutes`),
    so a quiet game can have fewer than k moments. With `is_fight` (minute -> was there a team
    fight in its window), a swing without one needs `no_fight_min_swing`. A swing that falls
    short of its threshold is skipped and the next-largest one takes its place.
    """
    if len(p) < 2:
        return []
    d = np.abs(np.diff(p))
    order = np.argsort(-d, kind="stable")
    chosen: list[int] = []
    for i in order:
        if d[i] < min_swing - 1e-9:
            break
        t = int(i) + 1
        if t <= early_minutes and d[i] < early_min_swing - 1e-9:
            continue
        if is_fight is not None and d[i] < no_fight_min_swing - 1e-9 and not is_fight(t):
            continue
        if all(abs(t - c) >= min_gap for c in chosen):
            chosen.append(t)
        if len(chosen) == k:
            break
    return sorted(chosen)


def _hero(hid: Any) -> str:
    if hid is None:
        return "a hero"
    return constants()["hero_dname"].get(int(hid), str(hid))


def _building(npc_id: int | None) -> str | None:
    """Category of a STRATZ building npcId (DECISIONS D20); None = not worth a note."""
    if npc_id is None:
        return "tower"  # OpenDota rows built before D20 carried no id; they were towers only
    if 16 <= npc_id <= 35:
        return "tower"
    if 38 <= npc_id <= 49:
        return "barracks"
    return None  # fillers (36/37) and the Ancients (50/51, the game ending)


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if word == "barracks" or n == 1 else f"{n} {word}s"


def _window(minute: int, events: pl.DataFrame) -> pl.DataFrame:
    lo, hi = 60 * (minute - 1) - WINDOW_BEFORE_S, 60 * minute
    return events.filter((pl.col("time_s") > lo) & (pl.col("time_s") <= hi))


def _is_fight(times: list[int]) -> bool:
    """At least FIGHT_MIN_DEATHS deaths within FIGHT_WINDOW_S seconds of each other."""
    return any(
        sum(1 for u in times if 0 <= u - t <= FIGHT_WINDOW_S) >= FIGHT_MIN_DEATHS for t in times
    )


def team_fight(minute: int, events: pl.DataFrame) -> bool:
    """Whether the swing window of `minute` holds a team fight (the "Team fight" note)."""
    deaths = _window(minute, events).filter(pl.col("kind") == "death")
    return _is_fight(deaths["time_s"].to_list())


def describe(
    minute: int,
    events: pl.DataFrame,
    players: pl.DataFrame,
    my_slot: int,
    aegis: pl.DataFrame | None = None,
) -> list[str]:
    """Plain-language notes on what happened around a swing at `minute` (from my side)."""
    c = constants()
    me = players.filter(pl.col("slot") == my_slot).row(0, named=True)
    my_rad = bool(me["is_radiant"])
    ev = _window(minute, events)
    notes: list[str] = []

    deaths = ev.filter(pl.col("kind") == "death").sort("time_s")
    if deaths.height:
        ally = deaths.filter(pl.col("is_radiant") == my_rad)
        enemy = deaths.filter(pl.col("is_radiant") != my_rad)
        label = "Team fight" if _is_fight(deaths["time_s"].to_list()) else "Pick-offs"
        parts = []
        if enemy.height:
            parts.append(f"{enemy.height} enemy death{'s' * (enemy.height > 1)}")
        if ally.height:
            parts.append(f"{ally.height} allied death{'s' * (ally.height > 1)}")
        start = int(deaths["time_s"].min())
        notes.append(f"{label} around {start // 60}:{start % 60:02d}: " + ", ".join(parts) + ".")
        if ally.filter(pl.col("slot") == my_slot).height:
            notes.append("You were among the allied deaths.")

    # Roshan: an Aegis pickup detected at this minute (DECISIONS D21).
    if aegis is not None and aegis.height:
        now = aegis.filter(pl.col("minute") == minute)
        before = aegis.filter(pl.col("minute") == minute - 1)
        if now.height and before.height:
            r, b = now.row(0, named=True), before.row(0, named=True)
            for rad in (True, False):
                col = "rad_rosh" if rad else "dire_rosh"
                if r[col] > b[col]:
                    who = "Your team" if rad == my_rad else "The enemy"
                    notes.append(f"{who} took Roshan (Aegis).")

    blds = ev.filter(pl.col("kind") == "tower_lost")
    if blds.height:
        npc = blds["npc_id"].to_list() if "npc_id" in blds.columns else [None] * blds.height
        counts: dict[tuple[bool, str], int] = {}
        for is_rad, nid in zip(blds["is_radiant"].to_list(), npc, strict=True):
            cat = _building(nid)
            if cat:
                key = (bool(is_rad) == my_rad, cat)
                counts[key] = counts.get(key, 0) + 1
        for cat in ("tower", "barracks"):
            if counts.get((False, cat)):
                notes.append(f"Your team destroyed {_count(counts[(False, cat)], cat)}.")
            if counts.get((True, cat)):
                notes.append(f"Your team lost {_count(counts[(True, cat)], cat)}.")

    buys = ev.filter(pl.col("kind") == "purchase")
    if buys.height and "item_id" in buys.columns:
        for r in buys.iter_rows(named=True):
            key = c["item_name"].get(r["item_id"])
            cost = c["item_cost"].get(key, 0) if key else 0
            if key and cost and cost >= BIG_ITEM_COST and not key.startswith("recipe"):
                who = "Ally" if r["is_radiant"] == my_rad else "Enemy"
                you = r["slot"] == my_slot
                name = c["item_dname"].get(key, key)
                notes.append(
                    f"{'You' if you else who + ' ' + _hero(r['hero_id'])} completed {name}."
                )

    if not notes:
        notes.append(
            "No fight or objective in this window: the change comes from networth/XP shifting "
            "(farm, a stacked camp, or a fight just before)."
        )
    return notes


def key_moments(
    p_my: np.ndarray,
    events: pl.DataFrame,
    players: pl.DataFrame,
    my_slot: int,
    k: int = 3,
    aegis: pl.DataFrame | None = None,
    shap: np.ndarray | None = None,
    features: list[str] | None = None,
) -> list[KeyMoment]:
    """`shap` (optional): per-minute SHAP rows aligned with `p_my` (explain.contributions)."""
    from .explain import swing_drivers

    me = players.filter(pl.col("slot") == my_slot).row(0, named=True)
    out = []
    for t in find_swings(p_my, k=k, is_fight=lambda m: team_fight(m, events)):
        drivers: list[tuple[str, float]] = []
        if shap is not None and features is not None:
            drivers = swing_drivers(
                shap[t - 1], shap[t], features, float(p_my[t] - p_my[t - 1]), bool(me["is_radiant"])
            )
        out.append(
            KeyMoment(
                minute=t,
                p_before=float(p_my[t - 1]),
                p_after=float(p_my[t]),
                notes=describe(t, events, players, my_slot, aegis),
                drivers=drivers,
            )
        )
    return out
