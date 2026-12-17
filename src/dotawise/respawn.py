"""Respawn time remaining and buyback cooldowns, from death events only (DECISIONS D33).

STRATZ `timeDead` is the time a hero actually spent dead: a buyback, the Aegis or the game ending
cuts it short. Two consequences, both enforced here and tested:

- Respawn time remaining at game time 60*m uses the *natural* timer for the hero's level at
  death (`RESPAWN_BY_LEVEL`), never `timeDead`: `timeDead` would reveal a buyback made after
  60*m. Whether a hero is dead at 60*m (s <= 60m < s + timeDead) is a fact at 60*m and stays.
- A buyback is a death that ended well before its natural timer (< `BUYBACK_FRACTION`), with no
  Aegis on that side at the minute of death and not Wraith King (Reincarnation). It counts from
  the moment the hero came back (s + timeDead <= 60*m) for `BUYBACK_COOLDOWN_S`. A death cut
  short by the game ending "comes back" at the end, after every minute row, so it never counts.

Both constants were learned from 1.29M deaths in the training data (D33). Checked against the
real buyback events of two replay-parsed matches: 17 of 19 found, none falsely.
"""

from __future__ import annotations

import polars as pl

from .features import respawn_estimate_s

# Most common death duration by hero level; 83-93% of deaths at levels 2-17 sit exactly on it.
RESPAWN_BY_LEVEL = {
    1: 12, 2: 15, 3: 18, 4: 21, 5: 24, 6: 26, 7: 28, 8: 30, 9: 32, 10: 34, 11: 36, 12: 44,
    13: 46, 14: 48, 15: 50, 16: 52, 17: 54, 18: 65, 19: 70, 20: 75, 21: 80, 22: 85, 23: 90,
    24: 95,
}  # fmt: skip
RESPAWN_MAX_S = 100  # level 25 and above
BUYBACK_COOLDOWN_S = 480  # gaps between one player's detected buybacks: 1st percentile 480 s
BUYBACK_FRACTION = 0.75
WRAITH_KING_ID = 42

RESPAWN_FEATURES = ["rad_respawn_s", "dire_respawn_s", "respawn_diff"]
BUYBACK_FEATURES = ["rad_bb_cd", "dire_bb_cd", "bb_cd_diff"]


def natural_respawn_s(level: pl.Expr) -> pl.Expr:
    return level.replace_strict(RESPAWN_BY_LEVEL, default=RESPAWN_MAX_S).cast(pl.Float64)


def deaths(events: pl.DataFrame) -> pl.DataFrame:
    """Deaths with the hero's level at that moment and the natural respawn timer."""
    d = events.filter(pl.col("kind") == "death").select(
        "match_id", "slot", "hero_id", "is_radiant", "time_s", "time_dead"
    )
    lv = (
        events.filter(pl.col("kind") == "level")
        .select("match_id", "slot", pl.col("time_s").alias("_lt"), "level")
        .sort("_lt")
    )
    d = d.sort("time_s").join_asof(
        lv,
        left_on="time_s",
        right_on="_lt",
        by=["match_id", "slot"],
        strategy="backward",
        check_sortedness=False,  # both sides sorted by time above, so sorted within each group
    )
    # No level event yet: level 1 if the source has level times, else estimate by game time.
    has_levels = lv.select("match_id").unique()
    known = pl.col("match_id").is_in(has_levels["match_id"].implode())
    return d.with_columns(
        pl.when(pl.col("level").is_not_null())
        .then(natural_respawn_s(pl.col("level")))
        .when(known)
        .then(pl.lit(float(RESPAWN_BY_LEVEL[1])))
        .otherwise(respawn_estimate_s(pl.col("time_s")))
        .alias("natural_s")
    ).drop("_lt")


def buybacks(d: pl.DataFrame, aegis: pl.DataFrame | None) -> pl.DataFrame:
    """Detected buybacks: (match_id, slot, is_radiant, back_s) with back_s = s + timeDead."""
    d = d.filter(pl.col("time_dead").is_not_null()).with_columns(
        (pl.col("time_s") // 60).cast(pl.Int64).alias("minute")
    )
    if aegis is not None and aegis.height:
        a = aegis.select("match_id", "minute", "rad_aegis", "dire_aegis")
        d = d.join(a, on=["match_id", "minute"], how="left").with_columns(
            pl.when(pl.col("is_radiant"))
            .then(pl.col("rad_aegis"))
            .otherwise(pl.col("dire_aegis"))
            .fill_null(0)
            .alias("_own_aegis")
        )
    else:
        d = d.with_columns(pl.lit(0).alias("_own_aegis"))
    return d.filter(
        (pl.col("time_dead") < BUYBACK_FRACTION * pl.col("natural_s"))
        & (pl.col("_own_aegis") == 0)
        & (pl.col("hero_id") != WRAITH_KING_ID)
    ).select(
        "match_id", "slot", "is_radiant", (pl.col("time_s") + pl.col("time_dead")).alias("back_s")
    )


def _per_side(rows: pl.DataFrame, value: str, rad: str, dire: str) -> pl.DataFrame:
    return rows.group_by("match_id", "minute").agg(
        pl.when(pl.col("is_radiant")).then(pl.col(value)).otherwise(0).sum().alias(rad),
        pl.when(~pl.col("is_radiant")).then(pl.col(value)).otherwise(0).sum().alias(dire),
    )


def add_respawn_features(
    f: pl.DataFrame, events: pl.DataFrame, aegis: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Per (match, minute) and side: seconds until the dead heroes respawn on their natural timers
    (`*_respawn_s`), and heroes whose buyback is on cooldown (`*_bb_cd`); diffs Radiant - Dire.
    Matches whose source has no death durations (OpenDota) get null buyback features."""
    grid = f.select("match_id", "minute")
    if events.height == 0 or "kind" not in events.columns:
        cols = [pl.lit(0.0).alias(c) for c in RESPAWN_FEATURES]
        return f.with_columns(cols + [pl.lit(None, pl.Float64).alias(c) for c in BUYBACK_FEATURES])
    d = deaths(events)

    # Heroes dead at 60m: s <= 60m < s + timeDead (actual; a fact at 60m). Remaining: natural.
    td = pl.coalesce(pl.col("time_dead").cast(pl.Float64), respawn_estimate_s(pl.col("time_s")))
    dead = (
        d.with_columns(
            ((pl.col("time_s") + 59) // 60).clip(lower_bound=0).cast(pl.Int64).alias("_m0"),
            ((pl.col("time_s") + td) / 60).ceil().cast(pl.Int64).alias("_m1"),
        )
        .filter(pl.col("_m1") > pl.col("_m0"))
        .with_columns(pl.int_ranges("_m0", "_m1").alias("minute"))
        .explode("minute")
        .with_columns(
            (pl.col("time_s") + pl.col("natural_s") - 60 * pl.col("minute"))
            .clip(lower_bound=0)
            .alias("_left")
        )
        .unique(["match_id", "minute", "slot"], keep="last")
    )
    resp = _per_side(dead, "_left", "rad_respawn_s", "dire_respawn_s")

    # Buyback on cooldown at 60m: back_s <= 60m < back_s + cooldown.
    bb = (
        buybacks(d, aegis)
        .with_columns(
            ((pl.col("back_s") + 59) // 60).cast(pl.Int64).alias("_m0"),
            ((pl.col("back_s") + BUYBACK_COOLDOWN_S) / 60).ceil().cast(pl.Int64).alias("_m1"),
        )
        .with_columns(pl.int_ranges("_m0", "_m1").alias("minute"))
        .explode("minute")
        .unique(["match_id", "minute", "slot"])
        .with_columns(pl.lit(1).alias("_one"))
    )
    cd = _per_side(bb, "_one", "rad_bb_cd", "dire_bb_cd")

    with_td = d.filter(pl.col("time_dead").is_not_null()).select("match_id").unique()
    known = pl.col("match_id").is_in(with_td["match_id"].implode())
    out = (
        grid.join(resp, on=["match_id", "minute"], how="left")
        .join(cd, on=["match_id", "minute"], how="left")
        .with_columns(
            pl.col("rad_respawn_s").fill_null(0.0),
            pl.col("dire_respawn_s").fill_null(0.0),
            pl.when(known).then(pl.col("rad_bb_cd").fill_null(0)).cast(pl.Float64),
            pl.when(known).then(pl.col("dire_bb_cd").fill_null(0)).cast(pl.Float64),
        )
        .with_columns(
            (pl.col("rad_respawn_s") - pl.col("dire_respawn_s")).alias("respawn_diff"),
            (pl.col("rad_bb_cd") - pl.col("dire_bb_cd")).alias("bb_cd_diff"),
        )
    )
    return f.drop([c for c in RESPAWN_FEATURES + BUYBACK_FEATURES if c in f.columns]).join(
        out, on=["match_id", "minute"], how="left"
    )
