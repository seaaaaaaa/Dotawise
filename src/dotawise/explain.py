"""Why the model's win chance moved at a key moment: TreeSHAP over feature groups (D28).

LightGBM's `pred_contrib=True` gives exact SHAP values in log-odds: for each row, the feature
contributions plus a bias add up to the model's raw score. For a swing from minute t-1 to t,
the change in each feature's contribution adds up exactly to the change in log-odds, so we
group features into game concepts ("Gold lead", "Heroes dead right now", ...) and share the
swing's win-chance points among groups in proportion to their log-odds change. The parts
therefore add up exactly to the swing shown on the page.

This explains the model, not the game: "Gold lead +9 pts" means the model's estimate moved
because of the gold lead, which is not a claim about who caused it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

DRIVER_GROUPS: dict[str, list[str]] = {
    "Gold lead": [
        "nw_lead", "nw_lead_rel", "total_nw", "d_nw_1", "d_nw_3", "d_nw_5", "d_nw_10",
        "nw_lead_max", "nw_lead_min", "core_nw_diff", "max_nw_diff",
    ],
    "XP and levels": ["xp_lead", "d_xp_3", "d_xp_5", "lvl6_diff"],
    "Kills": ["kill_diff", "d_kills_1", "d_kills_3", "d_kills_5"],
    "Heroes dead right now": [
        "rad_dead", "dire_dead", "dead_diff", "rad_dead_nw", "dire_dead_nw", "dead_nw_diff",
        "rad_respawn_s", "dire_respawn_s", "respawn_diff",
    ],
    "Buyback": ["rad_bb_cd", "dire_bb_cd", "bb_cd_diff"],
    "Buildings": [
        "rad_towers_lost", "dire_towers_lost", "rad_t_lost", "dire_t_lost", "rad_t4_lost",
        "dire_t4_lost", "rad_rax_lost", "dire_rax_lost",
    ],
    "Big items": ["bkb_diff", "big_items_diff", "cheese_diff", "rapier_diff", "gem_diff"],
    "Roshan": ["rad_aegis", "dire_aegis", "aegis_diff", "rad_rosh", "dire_rosh", "rosh_diff"],
    "Draft": ["draft_wr", "draft_late", "draft_wr_t", "draft_syn", "draft_counter"],
    "Game time": ["minute", "match_rank"],
}  # fmt: skip
_GROUP_OF = {f: g for g, fs in DRIVER_GROUPS.items() for f in fs}
MIN_DRIVER_PTS = 1.0  # smaller shares are not worth a line


def group_of(feature: str) -> str:
    if feature.startswith("h") and feature[1:].isdigit():
        return "Draft"
    return _GROUP_OF.get(feature, "Other")


def contributions(model: Any, frame: pl.DataFrame) -> np.ndarray:
    """SHAP values (rows x features) in Radiant log-odds; the bias column is dropped."""
    x = frame.select(model.features).to_numpy().astype(np.float64)
    booster = model.booster
    c = booster.predict(x, pred_contrib=True, num_iteration=booster.best_iteration or None)
    return np.asarray(c)[:, :-1]


def swing_drivers(
    before: np.ndarray,
    after: np.ndarray,
    features: list[str],
    delta_p: float,
    my_is_radiant: bool,
) -> list[tuple[str, float]]:
    """[(group, win-chance points for my team)], largest first; parts sum to delta_p * 100.

    `before`/`after` are one row of `contributions` each (Radiant log-odds).
    """
    d = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if not my_is_radiant:
        d = -d
    total = float(d.sum())
    if abs(total) < 1e-9:
        return []
    groups: dict[str, float] = {}
    for f, v in zip(features, d, strict=True):
        g = group_of(f)
        groups[g] = groups.get(g, 0.0) + float(v)
    pts = {g: 100.0 * delta_p * v / total for g, v in groups.items()}
    return sorted(pts.items(), key=lambda kv: -abs(kv[1]))


def describe_drivers(drivers: list[tuple[str, float]], k: int = 3) -> str | None:
    """'Gold lead +9 pts, Heroes dead right now +5 pts, XP and levels -2 pts' (top k)."""
    top = [(g, v) for g, v in drivers if abs(v) >= MIN_DRIVER_PTS][:k]
    if not top:
        return None
    return ", ".join(f"{g} {v:+.0f} pts" for g, v in top)


def reliance_by_minute(
    model: Any, frame: pl.DataFrame, minutes: tuple[int, ...] = (5, 10, 20, 30, 40)
) -> pl.DataFrame:
    """Share of the model's attention per feature group at each minute: mean |SHAP| of the
    group's summed contribution, normalised to 100% per minute. Columns: minute, group, share."""
    rows = []
    for m in minutes:
        f = frame.filter(pl.col("minute") == m)
        if f.height == 0:
            continue
        c = contributions(model, f)
        by_group: dict[str, np.ndarray] = {}
        for j, feat in enumerate(model.features):
            g = group_of(feat)
            by_group[g] = by_group.get(g, 0) + c[:, j]
        mag = {g: float(np.abs(v).mean()) for g, v in by_group.items()}
        tot = sum(mag.values()) or 1.0
        rows += [{"minute": m, "group": g, "share": 100 * v / tot} for g, v in mag.items()]
    return pl.DataFrame(rows)
