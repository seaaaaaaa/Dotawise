"""Win-probability features, one row per (match, minute). See FEATURES.md.

Leakage rule: the row for minute t may use only data with game time <= 60*t. Every feature
here is either a state at minute t (team_minute / player_minute row t), a backward difference
(row t minus row t-k), or a count of events with time_s <= 60*t. Draft picks are known before
minute 0. tests/test_features.py checks this by truncating matches and recomputing.
"""

from __future__ import annotations

import polars as pl

LAGS = (3, 5)
N_HEROES = 160  # ids go up to ~150; spare room for new heroes

BASE_FEATURES = [
    "minute",
    "nw_lead",
    "xp_lead",
    "kill_diff",
    "nw_lead_rel",
    "total_nw",
    "rad_towers_lost",
    "dire_towers_lost",
    *[f"d_nw_{k}" for k in LAGS],
    *[f"d_xp_{k}" for k in LAGS],
    *[f"d_kills_{k}" for k in LAGS],
]


def _event_counts(
    events: pl.DataFrame, kind: str, name_rad: str, name_dire: str, grid: pl.DataFrame
) -> pl.DataFrame:
    """Cumulative count of `kind` events per side at each minute (event at s counts from
    minute ceil(s/60), i.e. only once game time 60*m >= s)."""
    if events.height == 0 or "kind" not in events.columns:
        return grid.with_columns(pl.lit(0).alias(name_rad), pl.lit(0).alias(name_dire))
    ev = (
        events.filter(pl.col("kind") == kind)
        .with_columns(
            ((pl.col("time_s") + 59) // 60).clip(lower_bound=0).alias("minute"),
        )
        .group_by("match_id", "minute")
        .agg(
            pl.col("is_radiant").cast(pl.Int32).sum().alias("_rad"),
            (~pl.col("is_radiant")).cast(pl.Int32).sum().alias("_dire"),
        )
    )
    out = (
        grid.join(ev, on=["match_id", "minute"], how="left")
        .with_columns(pl.col("_rad").fill_null(0), pl.col("_dire").fill_null(0))
        .sort("match_id", "minute")
        .with_columns(
            pl.col("_rad").cum_sum().over("match_id").alias(name_rad),
            pl.col("_dire").cum_sum().over("match_id").alias(name_dire),
        )
        .drop("_rad", "_dire")
    )
    return out


def build_features(
    team_minute: pl.DataFrame,
    player_minute: pl.DataFrame,
    events: pl.DataFrame,
    players: pl.DataFrame | None = None,
    with_heroes: bool = False,
) -> pl.DataFrame:
    tm = team_minute.sort("match_id", "minute").with_columns(
        (pl.col("radiant_kills") - pl.col("dire_kills")).alias("kill_diff")
    )
    total = player_minute.group_by("match_id", "minute").agg(
        pl.col("networth").sum().alias("total_nw")
    )
    df = tm.join(total, on=["match_id", "minute"], how="left")
    df = df.with_columns(
        (pl.col("nw_lead") / pl.col("total_nw").clip(lower_bound=1)).alias("nw_lead_rel")
    )
    lagged = []
    for k in LAGS:
        lagged += [
            (pl.col("nw_lead") - pl.col("nw_lead").shift(k).over("match_id")).alias(f"d_nw_{k}"),
            (pl.col("xp_lead") - pl.col("xp_lead").shift(k).over("match_id")).alias(f"d_xp_{k}"),
            (pl.col("kill_diff") - pl.col("kill_diff").shift(k).over("match_id")).alias(
                f"d_kills_{k}"
            ),
        ]
    df = df.with_columns(lagged)
    grid = df.select("match_id", "minute")
    towers = _event_counts(events, "tower_lost", "rad_towers_lost", "dire_towers_lost", grid)
    df = df.join(towers, on=["match_id", "minute"], how="left")
    cols = ["match_id", *BASE_FEATURES]
    if with_heroes and players is not None:
        hero = players.select(
            "match_id",
            pl.format("h{}", pl.col("hero_id")).alias("h"),
            pl.when(pl.col("is_radiant")).then(1).otherwise(-1).alias("v"),
        ).pivot(on="h", index="match_id", values="v")
        df = df.join(hero, on="match_id", how="left")
        hcols = [c for c in hero.columns if c != "match_id"]
        df = df.with_columns([pl.col(c).fill_null(0).cast(pl.Int8) for c in hcols])
        cols += sorted(hcols)
    return df.select(cols).sort("match_id", "minute")


def hero_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("h") and c[1:].isdigit()]
