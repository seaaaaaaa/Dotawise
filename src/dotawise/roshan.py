"""Aegis and Roshan features from STRATZ per-minute inventory snapshots (DECISIONS D21).

`stats.inventoryReport` has ceil(duration/60) + 2 snapshots per player. Snapshot i is the state at
game minute i - 1: of 1,576 one-time item purchases at time s, the item first appears at snapshot
ceil(s/60) + 1 in 86% of cases and one later (courier delivery) in 14%, never earlier. So minute m
uses snapshot m + 1 only, i.e. nothing after game time 60*m.

Per (match, minute), per side:
- `*_aegis`: 1 if a hero on that side has the Aegis in inventory/backpack at minute m;
- `*_rosh`: Roshan kills so far, counted as Aegis pickups (Aegis absent at m-1, present at m).
  A kill whose Aegis is never seen in a snapshot (picked up and used within a minute) is missed.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import polars as pl

AEGIS_ID = 117
ROSHAN_FEATURES = ["rad_aegis", "dire_aegis", "aegis_diff", "rad_rosh", "dire_rosh", "rosh_diff"]
SNAPSHOT_OFFSET = 1  # snapshot index = minute + 1

# Heroes per side carrying these at minute m (D22): Cheese = an extra life, Divine Rapier = huge
# damage dropped on death, Gem = vision that wins high-ground fights.
HELD_ITEMS = {"cheese": 33, "rapier": 133, "gem": 30}
INVENTORY_FEATURES = [f"{k}_diff" for k in HELD_ITEMS]

_SCHEMA = {
    "match_id": pl.Int64,
    "minute": pl.Int64,
    "rad_aegis": pl.Int8,
    "dire_aegis": pl.Int8,
    "rad_rosh": pl.Int32,
    "dire_rosh": pl.Int32,
    **{f"{side}_{k}": pl.Int8 for k in HELD_ITEMS for side in ("rad", "dire")},
}


def _has(snap: dict[str, Any] | None, item: int) -> bool:
    return bool(snap) and any((v or {}).get("itemId") == item for v in snap.values())


def match_rows(m: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-minute Aegis/Roshan state for one enriched match (minute m from snapshot m + 1)."""
    players = m.get("players") or []
    n_snap = max(
        (len((p.get("stats") or {}).get("inventoryReport") or []) for p in players), default=0
    )
    n_min = n_snap - SNAPSHOT_OFFSET
    if n_min <= 0:
        return []
    held = {True: [0] * n_min, False: [0] * n_min}
    items = {(k, side): [0] * n_min for k in HELD_ITEMS for side in (True, False)}
    for p in players:
        snaps = (p.get("stats") or {}).get("inventoryReport") or []
        side = bool(p.get("isRadiant"))
        for mm in range(n_min):
            i = mm + SNAPSHOT_OFFSET
            if i >= len(snaps):
                continue
            if _has(snaps[i], AEGIS_ID):
                held[side][mm] = 1
            for k, item in HELD_ITEMS.items():
                if _has(snaps[i], item):
                    items[(k, side)][mm] += 1
    rows = []
    kills = {True: 0, False: 0}
    for mm in range(n_min):
        for side in (True, False):
            if held[side][mm] and (mm == 0 or not held[side][mm - 1]):
                kills[side] += 1
        rows.append(
            {
                "match_id": int(m["id"]),
                "minute": mm,
                "rad_aegis": held[True][mm],
                "dire_aegis": held[False][mm],
                "rad_rosh": kills[True],
                "dire_rosh": kills[False],
                **{
                    f"{'rad' if side else 'dire'}_{k}": items[(k, side)][mm]
                    for k in HELD_ITEMS
                    for side in (True, False)
                },
            }
        )
    return rows


def aegis_table(matches: Iterable[dict[str, Any]]) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    for m in matches:
        mid = int(m["id"])
        if mid in seen:
            continue
        seen.add(mid)
        rows += match_rows(m)
    return pl.DataFrame(rows, schema=_SCHEMA)


def add_roshan_features(f: pl.DataFrame, aegis: pl.DataFrame | None) -> pl.DataFrame:
    """Join onto feature rows. Matches without inventory data get nulls (unknown, not zero);
    minutes past the last snapshot carry the last known state forward within the match."""
    cols = ROSHAN_FEATURES + [c for c in INVENTORY_FEATURES]
    if aegis is None or aegis.height == 0:
        return f.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in cols])
    have = set(aegis.columns)
    a = aegis.with_columns(
        (pl.col("rad_aegis") - pl.col("dire_aegis")).alias("aegis_diff"),
        (pl.col("rad_rosh") - pl.col("dire_rosh")).alias("rosh_diff"),
        *[
            (pl.col(f"rad_{k}") - pl.col(f"dire_{k}")).alias(f"{k}_diff")
            if f"rad_{k}" in have
            else pl.lit(None, dtype=pl.Float64).alias(f"{k}_diff")
            for k in HELD_ITEMS
        ],
    ).select("match_id", "minute", *cols)
    return f.join(a, on=["match_id", "minute"], how="left").with_columns(
        [pl.col(c).cast(pl.Float64).forward_fill().over("match_id") for c in cols]
    )
