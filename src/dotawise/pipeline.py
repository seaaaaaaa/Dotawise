"""Glue: tables -> features -> train/evaluate -> score my games. Used by scripts and the app."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .config import MODELS_DIR, TABLES_DIR
from .features import BASE_FEATURES, build_features, hero_columns
from .winprob import (
    BUCKETS,
    Baseline,
    LGBMWinProb,
    assert_disjoint,
    evaluate,
    paired_delta,
    reliability,
    save,
    time_split,
)

log = logging.getLogger(__name__)


def load_tables(tables_dir: Path = TABLES_DIR) -> dict[str, pl.DataFrame]:
    return {
        n: pl.read_parquet(tables_dir / f"{n}.parquet")
        for n in ("matches", "players", "team_minute", "player_minute", "events")
    }


def features_for(t: dict[str, pl.DataFrame], match_ids: list[int], heroes: bool) -> pl.DataFrame:
    ids = pl.Series(match_ids, dtype=pl.Int64)

    def sub(df: pl.DataFrame) -> pl.DataFrame:
        return df.filter(pl.col("match_id").is_in(ids)) if df.height else df

    f = build_features(
        sub(t["team_minute"]),
        sub(t["player_minute"]),
        sub(t["events"]),
        sub(t["players"]),
        with_heroes=heroes,
    )
    y = t["matches"].select("match_id", pl.col("radiant_win").cast(pl.Int8).alias("y"))
    return f.join(y, on="match_id", how="left")


def train(
    t: dict[str, pl.DataFrame],
    heroes: bool = False,
    out_root: Path = MODELS_DIR,
    n_boot: int = 500,
) -> dict[str, Any]:
    m = t["matches"]
    split = time_split(m)
    mine = set(m.filter(pl.col("is_mine"))["match_id"].to_list())
    assert_disjoint(split, mine)
    all_ids = split.train + split.val + split.test
    f = features_for(t, all_ids, heroes)
    feats = list(BASE_FEATURES) + (hero_columns(f) if heroes else [])

    def part(ids: list[int]) -> tuple[pl.DataFrame, np.ndarray]:
        d = f.filter(pl.col("match_id").is_in(pl.Series(ids, dtype=pl.Int64)))
        d = d.filter(pl.col("minute") >= 1)
        return d, d["y"].to_numpy()

    (tr, ytr), (va, yva), (te, yte) = part(split.train), part(split.val), part(split.test)
    base = Baseline().fit(tr, ytr)
    gbm = LGBMWinProb(features=feats).fit(tr, ytr, va, yva)
    mins = te["minute"].to_numpy()
    pb, pg = base.predict(te), gbm.predict(te)

    # My held-out games: every parsed game that passes the quality filters.
    my_ids = m.filter(pl.col("is_mine") & pl.col("keep"))["match_id"].to_list()
    fm = features_for(t, my_ids, heroes).filter(pl.col("minute") >= 1) if my_ids else None
    if fm is not None and heroes:
        for c in feats:
            if c not in fm.columns:
                fm = fm.with_columns(pl.lit(0).cast(pl.Int8).alias(c))
    mine_eval = {}
    if fm is not None and fm.height:
        ym, mm = fm["y"].to_numpy(), fm["minute"].to_numpy()
        mine_eval = {
            "n_matches": len(my_ids),
            "baseline": evaluate(ym, base.predict(fm), mm, n_boot=n_boot),
            "lightgbm": evaluate(ym, gbm.predict(fm), mm, n_boot=n_boot),
        }

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out = out_root / f"winprob_{stamp}"
    meta: dict[str, Any] = {
        "created": stamp,
        "features": feats,
        "heroes": heroes,
        "n_matches": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
        "n_rows": {"train": tr.height, "val": va.height, "test": te.height},
        "boundaries": split.boundaries,
        "best_iteration": gbm.booster.best_iteration if gbm.booster else None,
        "test": {
            "baseline": evaluate(yte, pb, mins, n_boot=n_boot),
            "lightgbm": evaluate(yte, pg, mins, n_boot=n_boot),
            "lgbm_minus_baseline_logloss": paired_delta(yte, pb, pg, mins, n_boot=n_boot),
            "stratz_winrates": stratz_benchmark(m, te, pg, n_boot=n_boot),
            "reliability_lightgbm": {
                str(b): reliability(yte[mins == b], pg[mins == b]) for b in (5, 10, 20, 30, 40)
            },
        },
        "mine": mine_eval,
        "importance": gbm.importance(),
    }
    save({"baseline": base, "lightgbm": gbm}, meta, out)
    (out_root / "LATEST").write_text(out.name)
    log.info("saved %s", out)
    return meta


def stratz_benchmark(
    matches: pl.DataFrame, te: pl.DataFrame, p_ours: np.ndarray, n_boot: int = 500
) -> dict[str, Any]:
    """STRATZ's own per-minute `winRates` (index m = minute m) vs ours, on the same test rows.

    External reference only (DECISIONS D8): STRATZ's model and inputs are unknown to us, and it
    has `winRates` for only part of the test matches, so both are scored on that subset.
    """
    ours = {
        (mid, mn): p
        for mid, mn, p in zip(te["match_id"].to_list(), te["minute"].to_list(), p_ours, strict=True)
    }
    d = matches.filter(pl.col("match_id").is_in(te["match_id"].unique().implode()))
    ys, ps, po, ms = [], [], [], []
    for mid, raw, win in d.select("match_id", "stratz_win_rates", "radiant_win").iter_rows():
        wr = json.loads(raw) if raw else None
        for b in BUCKETS:
            if wr and b < len(wr) and wr[b] is not None and (mid, b) in ours:
                ys.append(int(win))
                ps.append(float(wr[b]))
                po.append(float(ours[(mid, b)]))
                ms.append(b)
    if not ys:
        return {}
    y, mm = np.array(ys), np.array(ms)
    return {
        "n_matches": d.height,
        "stratz": evaluate(y, np.array(ps), mm, n_boot=n_boot),
        "lightgbm": evaluate(y, np.array(po), mm, n_boot=n_boot),
    }


def latest_model_dir(root: Path = MODELS_DIR) -> Path | None:
    p = root / "LATEST"
    return root / p.read_text().strip() if p.exists() else None


def score_matches(
    t: dict[str, pl.DataFrame], model: LGBMWinProb, match_ids: list[int]
) -> pl.DataFrame:
    """Per-minute P(Radiant win) for the given matches."""
    heroes = any(c.startswith("h") and c[1:].isdigit() for c in model.features)
    f = features_for(t, match_ids, heroes)
    for c in model.features:
        if c not in f.columns:
            f = f.with_columns(pl.lit(0).cast(pl.Int8).alias(c))
    return f.select("match_id", "minute").with_columns(pl.Series("p_radiant", model.predict(f)))


def summary_table(meta: dict[str, Any]) -> str:
    rows = [
        "| minute | n | baseline log loss | LightGBM log loss | LightGBM AUC | LightGBM ECE "
        "| STRATZ vs LightGBM log loss, same matches |",
        "|---|---|---|---|---|---|---|",
    ]
    bench = meta["test"].get("stratz_winrates") or {}
    sz, so = bench.get("stratz", {}), bench.get("lightgbm", {})
    for b, r in meta["test"]["lightgbm"].items():
        if "log_loss" not in r:
            continue
        bl = meta["test"]["baseline"][b]["log_loss"]
        rows.append(
            f"| {b} | {r['n']} | {bl['value']:.3f} | {r['log_loss']['value']:.3f} "
            f"[{r['log_loss']['ci'][0]:.3f}, {r['log_loss']['ci'][1]:.3f}] | "
            f"{r['auc']['value']:.3f} | {r['ece']['value']:.3f} | "
            + (
                f"{sz[b]['log_loss']['value']:.3f} vs {so[b]['log_loss']['value']:.3f} "
                f"(n={sz[b]['n']})"
                if "log_loss" in sz.get(b, {})
                else "–"
            )
            + " |"
        )
    return "\n".join(rows)


def dump(meta: dict[str, Any]) -> str:
    return json.dumps(meta, indent=2, default=str)
