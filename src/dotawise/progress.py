"""Weekly habit tracking (SPEC 6.4) and the key-moment review log (SPEC checkpoint: 20-game review).

Habits are shown in peer-standardised units ("0 = a typical winning Crusader player on that hero
and position; positive = better"), so weeks on different heroes are comparable. This tracks
habits; it is not evidence that the coach caused any change in results.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import polars as pl

from .benchmarks import METRICS, Benchmarks
from .config import DATA_DIR

TZ = "Asia/Bangkok"
REVIEW_FILE = DATA_DIR / "reviews" / "key_moments.csv"


COACHED_ROLES = ("support", "offlane")  # SPEC 3


def top_habit_gaps(
    b: Benchmarks, mine: pl.DataFrame, k: int = 3, roles: tuple[str, ...] = COACHED_ROLES
) -> list[tuple[str, str]]:
    """(role_group, metric) pairs where my shrunk habit estimate is furthest behind peers."""
    scored = []
    for role in [r for r in roles if r in set(mine["role_group"].drop_nulls().to_list())]:
        g = b.gaps(mine, role)
        for r in g.iter_rows(named=True):
            if r["n_games"] >= 2:
                scored.append((-r["direction"] * r["z_est"], role, r["metric"]))
    scored.sort(reverse=True)
    return [(role, met) for _, role, met in scored[:k]]


def weekly(mine: pl.DataFrame, habits: list[tuple[str, str]]) -> pl.DataFrame:
    """One row per week (Monday, Bangkok time): games, win rate and each habit's mean score."""
    week = (
        pl.from_epoch("start_time", time_unit="s")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(TZ)
        .dt.truncate("1w")
        .dt.date()
        .alias("week")
    )
    games = (
        mine.select("match_id", "start_time", "won")
        .unique("match_id")
        .with_columns(week)
        .group_by("week")
        .agg(
            pl.len().alias("games"), (100 * pl.col("won").cast(pl.Float64).mean()).alias("win_rate")
        )
    )
    out = games
    for role, met in habits:
        direction = METRICS[met][2]
        col = f"{role}: {METRICS[met][0]}"
        h = (
            mine.filter((pl.col("role_group") == role) & (pl.col("metric") == met))
            .drop_nulls("z")
            .with_columns(week)
            .group_by("week")
            .agg((direction * pl.col("z")).mean().alias(col))
        )
        out = out.join(h, on="week", how="left")
    return out.sort("week")


# ---------------------------------------------------------------- key-moment review log


def save_review(match_id: int, minute: int, useful: bool, path: Path = REVIEW_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["match_id", "minute", "useful", "ts"])
        w.writerow([match_id, minute, int(useful), int(time.time())])


def load_reviews(path: Path = REVIEW_FILE) -> pl.DataFrame:
    """Latest verdict per (match, minute)."""
    schema = {"match_id": pl.Int64, "minute": pl.Int64, "useful": pl.Int64, "ts": pl.Int64}
    if not path.exists():
        return pl.DataFrame(schema=schema)
    df = pl.read_csv(path, schema=schema)
    return df.sort("ts").group_by("match_id", "minute").last()


def review_summary(path: Path = REVIEW_FILE) -> dict[str, float | int]:
    r = load_reviews(path)
    n = r.height
    return {
        "games": r["match_id"].n_unique() if n else 0,
        "moments": n,
        "useful": int(r["useful"].sum()) if n else 0,
        "hit_rate": float(r["useful"].mean()) if n else float("nan"),
    }
