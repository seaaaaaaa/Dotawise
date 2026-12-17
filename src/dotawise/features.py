"""Win-probability features, one row per (match, minute). See FEATURES.md.

Leakage rule: the row for minute t may use only data with game time <= 60*t. Every feature
here is either a state at minute t (team_minute / player_minute row t), a backward difference
(row t minus row t-k), or a count of events with time_s <= 60*t. "Dead at minute t" uses a
death's actual duration, which only reveals whether the hero is dead at 60*t (true state), never
when they will respawn. Draft picks are known before minute 0. tests/test_features.py checks this
by truncating matches and recomputing.
"""

from __future__ import annotations

from functools import cache

import polars as pl

from .normalize import constants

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

# Added 2026-12-17 (DECISIONS D18). All are Radiant-minus-Dire unless named per side.
STATE_FEATURES = [
    "rad_dead",
    "dire_dead",
    "dead_diff",
    "max_nw_diff",
    "core_nw_diff",
    "lvl6_diff",
    "bkb_diff",
    "big_items_diff",
]
# Buildings by type (D20). STRATZ npcId ranges: towers tier 1-3 = 16-24 / 26-34, tier 4 = 25 / 35,
# barracks = 38-43 / 44-49 (Radiant / Dire). The base `*_towers_lost` count every building.
BUILDING_FEATURES = [
    "rad_t_lost",
    "dire_t_lost",
    "rad_t4_lost",
    "dire_t4_lost",
    "rad_rax_lost",
    "dire_rax_lost",
]
# D22: networth of heroes dead right now, and the shape of the lead so far.
DEAD_NW_FEATURES = ["rad_dead_nw", "dire_dead_nw", "dead_nw_diff"]
TRAJ_FEATURES = ["nw_lead_max", "nw_lead_min", "d_nw_1", "d_nw_10", "d_kills_1"]
ALL_STATE_FEATURES = [
    *BASE_FEATURES,
    *STATE_FEATURES,
    *BUILDING_FEATURES,
    *DEAD_NW_FEATURES,
    *TRAJ_FEATURES,
]

_NPC = pl.col("npc_id")
BUILDING_KINDS = {
    "t": ((_NPC >= 16) & (_NPC <= 24)) | ((_NPC >= 26) & (_NPC <= 34)),
    "t4": (_NPC == 25) | (_NPC == 35),
    "rax": (_NPC >= 38) & (_NPC <= 49),
}

BIG_ITEM_COST = 3500


@cache
def big_item_ids() -> frozenset[int]:
    """Finished items costing >= 3500 gold (no recipes, no Roshan drops)."""
    c = constants()
    return frozenset(
        int(c["item_id"][k])
        for k, v in c["item_cost"].items()
        if (v or 0) >= BIG_ITEM_COST
        and "recipe" not in k
        and "roshan" not in k
        and k in c["item_id"]
    )


def bkb_id() -> int:
    return int(constants()["item_id"]["black_king_bar"])


def respawn_estimate_s(death_time_s: pl.Expr) -> pl.Expr:
    """Fallback respawn time when the source has no death duration (OpenDota): median STRATZ
    timeDead by game minute is ~21 s at 5 min, 30 at 15, 46 at 25, 65 at 35, 85 at 45."""
    return (14 + 1.5 * death_time_s / 60).clip(6, 100)


def _event_counts(
    events: pl.DataFrame,
    kind: str | pl.Expr,
    name_rad: str,
    name_dire: str,
    grid: pl.DataFrame,
) -> pl.DataFrame:
    """Cumulative count of matching events per side at each minute (event at s counts from
    minute ceil(s/60), i.e. only once game time 60*m >= s). `kind` is a kind name or a filter."""
    if events.height == 0 or "kind" not in events.columns:
        return grid.with_columns(pl.lit(0).alias(name_rad), pl.lit(0).alias(name_dire))
    cond = (pl.col("kind") == kind) if isinstance(kind, str) else kind
    ev = (
        events.filter(cond)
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


def _dead_minutes(events: pl.DataFrame) -> pl.DataFrame | None:
    """One row per (death, minute m) with s <= 60m < s + time_dead: the hero is dead at 60m."""
    if events.height == 0 or "kind" not in events.columns:
        return None
    d = events.filter(pl.col("kind") == "death")
    if d.height == 0:
        return None
    td = pl.col("time_dead") if "time_dead" in d.columns else pl.lit(None, dtype=pl.Float64)
    d = d.with_columns(
        pl.coalesce(td.cast(pl.Float64), respawn_estimate_s(pl.col("time_s"))).alias("_td")
    ).with_columns(
        ((pl.col("time_s") + 59) // 60).clip(lower_bound=0).cast(pl.Int64).alias("_m0"),
        ((pl.col("time_s") + pl.col("_td")) / 60).ceil().cast(pl.Int64).alias("_m1"),
    )
    return (
        d.filter(pl.col("_m1") > pl.col("_m0"))
        .with_columns(pl.int_ranges("_m0", "_m1").alias("minute"))
        .explode("minute")
        .select("match_id", "minute", "slot", "is_radiant")
        .unique(["match_id", "minute", "slot"])
    )


def _dead_counts(events: pl.DataFrame, grid: pl.DataFrame) -> pl.DataFrame:
    """Heroes dead at game time 60*m per side: deaths with s <= 60m < s + time_dead."""
    zero = grid.with_columns(pl.lit(0).alias("rad_dead"), pl.lit(0).alias("dire_dead"))
    d = _dead_minutes(events)
    if d is None:
        return zero
    d = d.group_by("match_id", "minute").agg(
        pl.col("is_radiant").cast(pl.Int32).sum().alias("rad_dead"),
        (~pl.col("is_radiant")).cast(pl.Int32).sum().alias("dire_dead"),
    )
    return grid.join(d, on=["match_id", "minute"], how="left").with_columns(
        pl.col("rad_dead").fill_null(0).clip(0, 5),
        pl.col("dire_dead").fill_null(0).clip(0, 5),
    )


def _dead_networth(
    events: pl.DataFrame, player_minute: pl.DataFrame, grid: pl.DataFrame
) -> pl.DataFrame:
    """Networth (row m) of the heroes dead at 60m, per side: a dead carry costs more than a
    dead support."""
    zero = grid.with_columns(pl.lit(0.0).alias("rad_dead_nw"), pl.lit(0.0).alias("dire_dead_nw"))
    d = _dead_minutes(events)
    if d is None or "slot" not in d.columns:
        return zero.with_columns(
            (pl.col("rad_dead_nw") - pl.col("dire_dead_nw")).alias("dead_nw_diff")
        )
    d = (
        d.join(
            player_minute.select("match_id", "slot", "minute", "networth"),
            on=["match_id", "slot", "minute"],
            how="left",
        )
        .group_by("match_id", "minute")
        .agg(
            pl.when(pl.col("is_radiant"))
            .then(pl.col("networth"))
            .otherwise(0)
            .sum()
            .cast(pl.Float64)
            .alias("rad_dead_nw"),
            pl.when(~pl.col("is_radiant"))
            .then(pl.col("networth"))
            .otherwise(0)
            .sum()
            .cast(pl.Float64)
            .alias("dire_dead_nw"),
        )
    )
    return (
        grid.join(d, on=["match_id", "minute"], how="left")
        .with_columns(pl.col("rad_dead_nw").fill_null(0.0), pl.col("dire_dead_nw").fill_null(0.0))
        .with_columns((pl.col("rad_dead_nw") - pl.col("dire_dead_nw")).alias("dead_nw_diff"))
    )


def _side_networth(
    player_minute: pl.DataFrame, players: pl.DataFrame, grid: pl.DataFrame
) -> pl.DataFrame:
    """Richest hero and top-two ("cores") networth per side, Radiant minus Dire."""
    pm = player_minute.join(
        players.select("match_id", "slot", "is_radiant"), on=["match_id", "slot"], how="inner"
    )
    agg = pm.group_by("match_id", "minute", "is_radiant").agg(
        pl.col("networth").max().alias("_max"),
        pl.col("networth").top_k(2).sum().alias("_core"),
        pl.col("networth").null_count().alias("_nulls"),
    )
    agg = agg.with_columns(
        pl.when(pl.col("_nulls") > 0).then(None).otherwise(pl.col("_max")).alias("_max"),
        pl.when(pl.col("_nulls") > 0).then(None).otherwise(pl.col("_core")).alias("_core"),
    )
    r = agg.filter(pl.col("is_radiant")).drop("is_radiant", "_nulls")
    d = agg.filter(~pl.col("is_radiant")).drop("is_radiant", "_nulls")
    both = r.join(d, on=["match_id", "minute"], how="inner", suffix="_d")
    both = both.select(
        "match_id",
        "minute",
        (pl.col("_max") - pl.col("_max_d")).alias("max_nw_diff"),
        (pl.col("_core") - pl.col("_core_d")).alias("core_nw_diff"),
    )
    return grid.join(both, on=["match_id", "minute"], how="left")


def _state_features(
    df: pl.DataFrame, player_minute: pl.DataFrame, events: pl.DataFrame, players: pl.DataFrame
) -> pl.DataFrame:
    grid = df.select("match_id", "minute")
    dead = _dead_counts(events, grid).with_columns(
        (pl.col("rad_dead") - pl.col("dire_dead")).alias("dead_diff")
    )
    df = df.join(dead, on=["match_id", "minute"], how="left")
    df = df.join(
        _side_networth(player_minute, players, grid), on=["match_id", "minute"], how="left"
    )

    has = events.height > 0 and "kind" in events.columns
    lvl = (
        (pl.col("kind") == "level") & (pl.col("level") == 6)
        if has and "level" in events.columns
        else pl.lit(False)
    )
    item = pl.col("item_id") if has and "item_id" in events.columns else pl.lit(None, pl.Int64)
    big = (pl.col("kind") == "purchase") & item.is_in(list(big_item_ids()))
    bkb = (pl.col("kind") == "purchase") & (item == bkb_id())
    if has and "npc_id" in events.columns:
        for name, cond in BUILDING_KINDS.items():
            c = _event_counts(
                events,
                (pl.col("kind") == "tower_lost") & cond,
                f"rad_{name}_lost",
                f"dire_{name}_lost",
                grid,
            )
            df = df.join(c, on=["match_id", "minute"], how="left")
    else:
        df = df.with_columns(
            [
                pl.lit(0).alias(f"{side}_{n}_lost")
                for n in BUILDING_KINDS
                for side in ("rad", "dire")
            ]
        )
    for name, cond in (("lvl6", lvl), ("bkb", bkb), ("big_items", big)):
        c = _event_counts(events, cond, "_r", "_d", grid).with_columns(
            (pl.col("_r") - pl.col("_d")).alias(f"{name}_diff")
        )
        df = df.join(c.drop("_r", "_d"), on=["match_id", "minute"], how="left")
    # Sources without level times (OpenDota): unknown, not zero.
    if has and "level" in events.columns:
        with_levels = events.filter(pl.col("kind") == "level").select("match_id").unique()
    else:
        with_levels = pl.DataFrame({"match_id": []}, schema={"match_id": pl.Int64})
    df = df.with_columns(
        pl.when(pl.col("match_id").is_in(with_levels["match_id"].implode()))
        .then(pl.col("lvl6_diff"))
        .otherwise(None)
        .alias("lvl6_diff")
    )
    return df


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
    df = df.with_columns(
        pl.col("nw_lead").cum_max().over("match_id").alias("nw_lead_max"),
        pl.col("nw_lead").cum_min().over("match_id").alias("nw_lead_min"),
        (pl.col("nw_lead") - pl.col("nw_lead").shift(1).over("match_id")).alias("d_nw_1"),
        (pl.col("nw_lead") - pl.col("nw_lead").shift(10).over("match_id")).alias("d_nw_10"),
        (pl.col("kill_diff") - pl.col("kill_diff").shift(1).over("match_id")).alias("d_kills_1"),
    )
    grid = df.select("match_id", "minute")
    towers = _event_counts(events, "tower_lost", "rad_towers_lost", "dire_towers_lost", grid)
    df = df.join(towers, on=["match_id", "minute"], how="left")
    cols = ["match_id", *BASE_FEATURES]
    if players is not None:
        df = _state_features(df, player_minute, events, players)
        df = df.join(
            _dead_networth(events, player_minute, grid), on=["match_id", "minute"], how="left"
        )
        cols += STATE_FEATURES + BUILDING_FEATURES + DEAD_NW_FEATURES + TRAJ_FEATURES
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
