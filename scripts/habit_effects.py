"""Which habits move the win chance, by role (DECISIONS D47).

    uv run python scripts/habit_effects.py

Double machine learning (src/dotawise/impact.py) on every kept player-game except mine, Herald to
Immortal, adjusting for rank, hero, position, side, patch and draft strength. Prints, per role and
measure, the adjusted effect per step with a 95% interval (clustered by match), the unadjusted
slope, a placebo (measure shuffled: should be about 0), and the same estimate on the older and
newer half of the games (time stability). Saves data/reports/habit_effects.parquet, which the app
uses to rank practice goals.
"""

from __future__ import annotations

import logging

import polars as pl

from dotawise.config import DATA_DIR
from dotawise.impact import STEP_WORDS, effects_frame, estimate_effects, habit_frame
from dotawise.pipeline import load_all_tables


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    f = habit_frame(load_all_tables())
    cut = f["start_time"].median()
    full = effects_frame(estimate_effects(f))
    halves = [
        effects_frame(estimate_effects(f.filter(part))).select(
            "role", "metric", pl.col("effect").alias(name)
        )
        for name, part in (
            ("effect_older", pl.col("start_time") <= cut),
            ("effect_newer", pl.col("start_time") > cut),
        )
    ]
    out = full.join(halves[0], on=["role", "metric"], how="left").join(
        halves[1], on=["role", "metric"], how="left"
    )
    dest = DATA_DIR / "reports" / "habit_effects.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(dest)
    print(f"{f.height:,} player-games, {f['match_id'].n_unique():,} matches")
    print("| role | change | adjusted [95% CI] | unadjusted | placebo | older / newer half |")
    print("|---|---|---|---|---|---|")
    for r in out.sort("role", "effect", descending=[False, True]).iter_rows(named=True):
        print(
            f"| {r['role']} | {STEP_WORDS[r['metric']]}{' *' if r['late'] else ''} | "
            f"{r['effect']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['naive']:+.2f} | "
            f"{r['placebo']:+.2f} | {r['effect_older']:+.2f} / {r['effect_newer']:+.2f} |"
        )
    print("Points of win chance per change. * measured after 10:00 (partly a result of winning).")
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
