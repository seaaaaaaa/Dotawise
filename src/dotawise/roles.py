"""Positions 1-5 per player-game (DEFINITIONS.md "Role").

STRATZ gives `position` (POSITION_1..5) for parsed matches. Where it is missing (OpenDota
fallback games) we estimate it: per team, the three heroes with the most last hits at minute 10
are cores (safe lane -> 1, mid -> 2, off lane -> 3), the other two supports (off lane -> 4,
safe lane -> 5); ties and odd lanes are resolved by last hits. Estimated rows are flagged.
"""

from __future__ import annotations

import polars as pl

ROLE_GROUP = {1: "carry", 2: "mid", 3: "offlane", 4: "support", 5: "support"}
LANE_OPPONENT = {1: 3, 2: 2, 3: 1, 4: 5, 5: 4}  # enemy position you lane against

_CORE_LANE = {"SAFE_LANE": 1, "MID_LANE": 2, "OFF_LANE": 3}
_SUP_LANE = {"OFF_LANE": 4, "SAFE_LANE": 5}


def _assign_team(rows: list[dict]) -> dict[int, int]:
    """rows: one team's players with slot, lane, lh10. Returns slot -> position 1..5."""
    order = sorted(rows, key=lambda r: r["lh10"] if r["lh10"] is not None else -1, reverse=True)
    cores, sups = order[:3], order[3:]
    out: dict[int, int] = {}
    for group, lanes, free in ((cores, _CORE_LANE, [1, 2, 3]), (sups, _SUP_LANE, [4, 5])):
        pending = []
        for r in group:  # most last hits first, so a contested lane goes to the bigger farmer
            pos = lanes.get(r["lane"] or "")
            if pos in free:
                out[r["slot"]] = pos
                free.remove(pos)
            else:
                pending.append(r)
        for r in pending:
            out[r["slot"]] = free.pop(0)
    return out


def estimate_positions(players: pl.DataFrame, player_minute: pl.DataFrame) -> pl.DataFrame:
    """Return match_id, slot, est_position (1..5) for every player in `players`."""
    lh10 = player_minute.filter(pl.col("minute") == 10).select("match_id", "slot", lh10="lh")
    p = players.select("match_id", "slot", "is_radiant", "lane").join(
        lh10, on=["match_id", "slot"], how="left"
    )
    out = []
    for (_mid, _side), g in p.group_by("match_id", "is_radiant"):
        rows = g.to_dicts()
        for slot, pos in _assign_team(rows).items():
            out.append({"match_id": rows[0]["match_id"], "slot": slot, "est_position": pos})
    schema = {"match_id": pl.Int64, "slot": pl.Int64, "est_position": pl.Int64}
    return pl.DataFrame(out, schema=schema)


def with_positions(players: pl.DataFrame, player_minute: pl.DataFrame) -> pl.DataFrame:
    """Add `pos` (1..5), `pos_estimated` and `role_group`; STRATZ position wins when present."""
    stratz = pl.col("position").str.extract(r"POSITION_(\d)").cast(pl.Int64)
    p = players.with_columns(stratz.alias("_pos"))
    missing = p.filter(pl.col("_pos").is_null())
    if missing.height:
        mids = missing["match_id"].unique()
        est = estimate_positions(
            players.filter(pl.col("match_id").is_in(mids.implode())),
            player_minute.filter(pl.col("match_id").is_in(mids.implode())),
        )
        p = p.join(est, on=["match_id", "slot"], how="left")
    else:
        p = p.with_columns(pl.lit(None, dtype=pl.Int64).alias("est_position"))
    return (
        p.with_columns(
            pl.coalesce("_pos", "est_position").alias("pos"),
            pl.col("_pos").is_null().alias("pos_estimated"),
        )
        .with_columns(
            pl.col("pos")
            .replace_strict(ROLE_GROUP, default=None, return_dtype=pl.String)
            .alias("role_group")
        )
        .drop("_pos", "est_position")
    )
