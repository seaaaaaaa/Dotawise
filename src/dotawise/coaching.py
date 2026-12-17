"""Plain-language coaching text for the Coach page (D34).

Turns the model's outputs (win-chance curve, key moments, SHAP drivers, benchmark gaps) into
short sentences a player can read in a few seconds. Wording rules (SPEC §6.2): swings are
"turning points" or "key moments", never mistakes; driver sentences describe what the model
reacted to, not who caused it; habit targets come from winning Crusader players on the same
hero and position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from .benchmarks import METRICS, ROLE_METRICS, rank_gaps, rank_strengths
from .explain import MIN_DRIVER_PTS

# Feature group -> phrase that reads inside a sentence ("mostly from the gold lead").
PLAIN: dict[str, str] = {
    "Gold lead": "the gold lead",
    "XP and levels": "XP and levels",
    "Kills": "kills",
    "Heroes dead right now": "heroes dead at that moment",
    "Buildings": "buildings",
    "Big items": "big items",
    "Roshan": "Roshan and Aegis",
    "Draft": "the draft",
    "Game time": "the game clock",
    "Buyback": "buyback availability",
}

SAME_BAND_Z = 0.5  # within half a winners' spread counts as "about the same"
FOCUS_P = 0.8  # "focus": at least this likely to be behind (the D23 benchmark rule)
WATCH_P = 0.65  # "worth watching": likely behind, but not sure enough to call it a focus
MAX_SUGGESTIONS = 3
THIS_GAME_Z = 1.0  # "from this game": a full winners' spread worse in this one game


def plain(group: str) -> str:
    return PLAIN.get(group, group.lower())


def mmss(minutes: float) -> str:
    s = int(round(minutes * 60))
    return f"{s // 60}:{s % 60:02d}"


def why_it_moved(drivers: list[tuple[str, float]], delta_pts: float) -> str | None:
    """'Mostly the gold lead (-19 of -27 points), then XP and levels (-5).'

    Only groups that pushed in the swing's direction explain it; the largest group that pushed
    the other way is mentioned as an offset when it is big enough to notice.
    """
    sign = 1.0 if delta_pts >= 0 else -1.0
    big = [(g, v) for g, v in drivers if abs(v) >= MIN_DRIVER_PTS]
    along = sorted((d for d in big if d[1] * sign > 0), key=lambda d: -abs(d[1]))
    against = sorted((d for d in big if d[1] * sign < 0), key=lambda d: -abs(d[1]))
    if not along:
        return None
    g0, v0 = along[0]
    text = f"Mostly {plain(g0)} ({v0:+.0f} of {delta_pts:+.0f} points)"
    if len(along) > 1:
        g1, v1 = along[1]
        text += f", then {plain(g1)} ({v1:+.0f})"
    if against:
        g2, v2 = against[0]
        text += f"; {plain(g2)} pulled the other way ({v2:+.0f})"
    return text[0].upper() + text[1:] + "."


def _at(minutes: np.ndarray, p: np.ndarray, m: int) -> float | None:
    hit = np.flatnonzero(minutes == m)
    return float(p[hit[0]]) if hit.size else None


def settled_from(minutes: np.ndarray, p: np.ndarray) -> int | None:
    """First minute after which the curve never crossed 50% again (None if it never crossed)."""
    side = p >= 0.5
    flips = np.flatnonzero(side[1:] != side[:-1])
    if flips.size == 0:
        return None
    return int(minutes[flips[-1] + 1])


@dataclass
class CurveFacts:
    at_10: float | None
    low: float
    low_min: int
    high: float
    high_min: int
    settled: int | None


def curve_facts(minutes: np.ndarray, p: np.ndarray) -> CurveFacts:
    """Facts about the win-chance curve, ignoring minute 0 (draft only, no game state)."""
    keep = minutes >= 1 if (minutes >= 1).any() else np.ones_like(minutes, dtype=bool)
    m, q = minutes[keep], p[keep]
    lo, hi = int(np.argmin(q)), int(np.argmax(q))
    return CurveFacts(
        at_10=_at(m, q, 10),
        low=float(q[lo]),
        low_min=int(m[lo]),
        high=float(q[hi]),
        high_min=int(m[hi]),
        settled=settled_from(m, q),
    )


def game_story(facts: CurveFacts, moments: list[Any], won: bool, end_min: int) -> list[str]:
    """Three or four sentences that say how the game went, in the order a coach would."""
    out: list[str] = []
    if facts.at_10 is not None:
        lean = (
            "an even start"
            if abs(facts.at_10 - 0.5) < 0.08
            else ("ahead early" if facts.at_10 > 0.5 else "behind early")
        )
        out.append(f"At 10:00 your team's win chance was {facts.at_10:.0%}: {lean}.")
    if won and facts.low < 0.3:
        out.append(
            f"A comeback: your team won from as low as {facts.low:.0%} at {facts.low_min}:00."
        )
    elif not won and facts.high > 0.7:
        out.append(
            f"The game slipped away from as high as {facts.high:.0%} at {facts.high_min}:00."
        )
    if facts.settled is None:
        side = "ahead" if facts.high >= 0.5 else "behind"
        out.append(f"By the model's estimate your team was {side} for the whole game.")
    else:
        side = "above" if won else "below"
        out.append(
            f"The win chance crossed 50% for the last time at {facts.settled}:00 and stayed "
            f"{side} it until the end ({end_min}:00)."
        )
    if moments:
        km = max(moments, key=lambda k: abs(k.delta))
        pts = km.delta * 100
        why = why_it_moved(km.drivers, pts)
        lead = f"The biggest turning point was at {km.minute}:00 ({pts:+.0f} points)"
        if why:
            first = why.split(" (")[0].removeprefix("Mostly ")
            lead += f"; the model reacted mostly to {first}"
        out.append(lead + ".")
    else:
        out.append("No single minute swung the game: it moved gradually.")
    return out


# ---------------------------------------------------------------- habit focus


@dataclass
class Focus:
    title: str
    target: str
    evidence: str


def _fmt(unit: str, v: float) -> str:
    if unit == "min":
        return mmss(v)
    if unit == "%":
        return f"{v:.0f}%"
    if unit == "lead":
        return f"{round(v) + 0:+,d}"  # + 0 turns -0 into 0
    if unit == "last hits":
        return f"{v:.0f}"
    return f"{v:.1f}".removesuffix(".0")  # counts: "1" for one game, "1.4" for an average


_TITLES: dict[str, str] = {
    "obs_10": "Place more observer wards before 10:00",
    "obs_20": "Place more observer wards before 20:00",
    "sen_10": "Place more sentry wards before 10:00",
    "first_obs_min": "Place your first observer ward earlier",
    "deaths_10": "Die less often before 10:00",
    "deaths_20": "Die less often before 20:00",
    "kp": "Be part of more of your team's kills",
    "lh_10": "Get more last hits by 10:00",
    "lane_lh_diff_10": "Come out of lane with a better last-hit lead",
    "lane_xp_diff_10": "Come out of lane with a better XP lead",
}


def _peers(role: str, hero: str | None) -> str:
    # Across heroes the reference is the winners' average on each hero I played, averaged over my
    # games (Benchmarks.gaps with hero_id=None), so the hero mix is the same on both sides.
    return f"winning Crusader {role} players" + (
        f" on {hero}" if hero else " on the heroes you played"
    )


def focus_from_gap(r: dict[str, Any], role: str, hero: str | None = None) -> Focus:
    """One practice goal from a benchmark gap row (see Benchmarks.gaps / biggest_gap)."""
    met, unit = r["metric"], r["unit"]
    title = _TITLES.get(met, f"Improve your {r['label']}")
    if met == "key_item_min":
        title = f"Finish your {r['label']} sooner"
    peers = _peers(role, hero)
    verb = "by" if unit == "min" else ("at most" if r["direction"] < 0 else "at least")
    target = (
        f"Target: {verb} {_fmt(unit, r['peer'])}, the average of {peers}. "
        f"Your estimate is {_fmt(unit, r['est'])}."
    )
    if met == "key_item_min" and r["label"] == METRICS[met][0]:
        target += " Key item: the big item winners on each hero most often finish first."
    n = int(r["n_games"])
    games = {0: "your games in this role", 1: "your one game"}.get(n, f"{n} of your games")
    evidence = (
        f"Based on {games}, about {r['p_behind']:.0%} likely to be a real gap rather than "
        "noise. A habit to practise, not a verdict on any one game."
    )
    return Focus(title, target, evidence)


def strength_from_row(r: dict[str, Any], role: str, hero: str | None = None) -> Focus:
    """A measure where I am clearly ahead of winning peers: something to keep doing."""
    unit = r["unit"]
    label = r["label"][0].upper() + r["label"][1:]
    if r["metric"] == "key_item_min":
        label = f"{label} timing"
    peers = _peers(role, hero)
    return Focus(
        title=label,
        target=f"Yours: {_fmt(unit, r['est'])}; {peers}: {_fmt(unit, r['peer'])}.",
        evidence=f"About {1 - r['p_behind']:.0%} likely you're ahead. Keep doing this.",
    )


def suggestions(
    gaps: pl.DataFrame, role: str, hero: str | None = None, k: int = MAX_SUGGESTIONS
) -> dict[str, list[Focus]]:
    """Up to k practice goals per tier from Benchmarks.gaps rows.

    "focus": >= FOCUS_P likely behind; "watch": WATCH_P to FOCUS_P; "keep": >= FOCUS_P likely
    ahead. All three use the shrunk estimates, so one unusual game can't create an entry.
    """
    return {
        "focus": [
            focus_from_gap(r, role, hero) for r in rank_gaps(gaps, FOCUS_P).head(k).to_dicts()
        ],
        "watch": [
            focus_from_gap(r, role, hero)
            for r in rank_gaps(gaps, WATCH_P, FOCUS_P).head(k).to_dicts()
        ],
        "keep": [
            strength_from_row(r, role, hero)
            for r in rank_strengths(gaps, FOCUS_P).head(k).to_dicts()
        ],
    }


# ---------------------------------------------------------------- this game vs winners


def this_game_notes(
    game_rows: pl.DataFrame,
    role: str,
    labels: dict[str, str] | None = None,
    k: int = MAX_SUGGESTIONS,
) -> list[Focus]:
    """Role measures where this one game was clearly worse than winners (>= THIS_GAME_Z spreads).

    A single game is noisy, so these are notes for the next game, not habits; habits come from the
    shrunk estimates in `suggestions`.
    """
    labels = labels or {}
    by = {r["metric"]: r for r in game_rows.iter_rows(named=True)}
    found = []
    for met in ROLE_METRICS.get(role, []):
        r = by.get(met)
        if r is None or r["x"] is None or r["z"] is None or np.isnan(r["z"]):
            continue
        label, unit, direction = METRICS[met]
        worse = -direction * r["z"]
        if worse < THIS_GAME_Z:
            continue
        title = _TITLES.get(met, f"Improve your {label}")
        if met == "key_item_min":
            title = f"Finish your {labels.get(met, label)} sooner"
        target = f"This game: {_fmt(unit, r['x'])}; winners' average: {_fmt(unit, r['mu'])}."
        found.append((worse, Focus(title, target, "")))
    found.sort(key=lambda f: -f[0])
    return [f for _, f in found[:k]]


def verdict(z: float | None, direction: int) -> str:
    if z is None or np.isnan(z):
        return "No data"
    better = z * direction
    if better >= SAME_BAND_Z:
        return "Above average"
    if better <= -SAME_BAND_Z:
        return "Below average"
    return "About average"


def game_vs_winners(
    game_rows: pl.DataFrame, role: str, labels: dict[str, str] | None = None
) -> pl.DataFrame:
    """One row per role measure for one game: this game vs the winners' average.

    game_rows: Benchmarks.my_games(...) filtered to one match (columns metric, x, mu, z).
    Returns string columns Measure, This game, Winners' average, Compared.
    """
    labels = labels or {}
    by = {r["metric"]: r for r in game_rows.iter_rows(named=True)}
    rows = []
    for met in ROLE_METRICS.get(role, []):
        label, unit, direction = METRICS[met]
        label = labels.get(met, label)
        r = by.get(met)
        x = None if r is None else r["x"]
        mu = None if r is None else r["mu"]
        z = None if r is None or x is None else r["z"]
        rows.append(
            {
                "Measure": label[0].upper() + label[1:],
                "This game": "—" if x is None else _fmt(unit, x),
                "Winners' average": "—" if mu is None else _fmt(unit, mu),
                "Compared": verdict(z, direction),
            }
        )
    return pl.DataFrame(
        rows,
        schema={"Measure": pl.String, "This game": pl.String, "Winners' average": pl.String,
                "Compared": pl.String},
    )  # fmt: skip
