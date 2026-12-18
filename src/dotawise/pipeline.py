"""Glue: tables -> features -> train/evaluate -> score my games. Used by scripts and the app."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .config import HIGH_TABLES_DIR, MODELS_DIR, PATCH_IDS, TABLES_DIR
from .draft import (
    DRAFT_FEATURES,
    DRAFT_T_FEATURES,
    PAIR_FEATURES,
    DraftStats,
    draft_wr_at_minute,
    out_of_fold,
)
from .features import (
    BASE_FEATURES,
    BUILDING_FEATURES,
    DEAD_NW_FEATURES,
    STATE_FEATURES,
    TRAJ_FEATURES,
    build_features,
    hero_columns,
)
from .respawn import BUYBACK_FEATURES, RESPAWN_FEATURES, add_respawn_features
from .roshan import INVENTORY_FEATURES, ROSHAN_FEATURES, add_roshan_features
from .winprob import (
    BUCKETS,
    Baseline,
    LGBMWinProb,
    Split,
    assert_disjoint,
    evaluate,
    paired_delta,
    reliability,
    save,
    time_split,
)

log = logging.getLogger(__name__)


def load_tables(tables_dir: Path = TABLES_DIR) -> dict[str, pl.DataFrame]:
    t = {
        n: pl.read_parquet(tables_dir / f"{n}.parquet")
        for n in ("matches", "players", "team_minute", "player_minute", "events")
    }
    aegis = tables_dir / "aegis_minute.parquet"
    if aegis.exists():
        t["aegis_minute"] = pl.read_parquet(aegis)
    return t


def combine_tables(*sets: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """One table set from several collections (the main crawl and the Legend..Immortal one,
    D46). Columns missing from one set are null there; a match may be in only one set."""
    names = {n for s in sets for n in s}
    out = {
        n: pl.concat([s[n] for s in sets if n in s], how="diagonal_relaxed") for n in sorted(names)
    }
    ids = out["matches"]["match_id"]
    if ids.n_unique() != ids.len():
        raise AssertionError("a match is in more than one table set")
    return out


def load_all_tables() -> dict[str, pl.DataFrame]:
    """Main tables plus the Legend..Immortal tables when they exist (D46)."""
    t = load_tables()
    if (HIGH_TABLES_DIR / "matches.parquet").exists():
        t = combine_tables(t, load_tables(HIGH_TABLES_DIR))
    return t


RANK_FEATURES = ["match_rank"]  # STRATZ average rank of the lobby (e.g. 32 = Crusader 2); pre-game
_ALL_BUILDINGS = {"rad_towers_lost", "dire_towers_lost"}


def feature_list(feature_set: str) -> list[str]:
    """Named feature sets (DECISIONS D18-D20). Hero one-hots are added separately."""
    base = list(BASE_FEATURES)
    full = [*base, *STATE_FEATURES, *DRAFT_FEATURES]
    # v3: buildings split by type instead of "all buildings lost", plus match rank.
    v3_nr = [f for f in base if f not in _ALL_BUILDINGS] + [
        *BUILDING_FEATURES,
        *STATE_FEATURES,
        *DRAFT_FEATURES,
    ]
    sets = {
        "base": base,
        "state": [*base, *STATE_FEATURES],
        "full": full,
        "pairs": [*full, *PAIR_FEATURES],
        "buildings": [*full, *BUILDING_FEATURES],
        "v3_norank": v3_nr,
        "v3": [*v3_nr, *RANK_FEATURES],
        "v4": [*v3_nr, *ROSHAN_FEATURES],  # + Aegis held / Roshan kills (D21)
        # D22 candidates, each added to v3 alone, then together.
        "v5_inv": [*v3_nr, *INVENTORY_FEATURES],
        "v5_deadnw": [*v3_nr, *DEAD_NW_FEATURES],
        "v5_traj": [*v3_nr, *TRAJ_FEATURES],
        "v5_draftt": [*v3_nr, *DRAFT_T_FEATURES],
        # D22 default: lead trajectory + held Cheese/Rapier/Gem + dead-hero networth.
        "v5": [*v3_nr, *TRAJ_FEATURES, *INVENTORY_FEATURES, *DEAD_NW_FEATURES],
        # D46: v5 plus the lobby's average rank, trained on every rank Herald..Immortal.
        "v5_rank": [*v3_nr, *TRAJ_FEATURES, *INVENTORY_FEATURES, *DEAD_NW_FEATURES, *RANK_FEATURES],
        # D33 candidates: natural respawn time remaining, buyback on cooldown.
        "v6_respawn": [
            *v3_nr,
            *TRAJ_FEATURES,
            *INVENTORY_FEATURES,
            *DEAD_NW_FEATURES,
            *RESPAWN_FEATURES,
        ],
        "v6_bb": [
            *v3_nr,
            *TRAJ_FEATURES,
            *INVENTORY_FEATURES,
            *DEAD_NW_FEATURES,
            *BUYBACK_FEATURES,
        ],
        "v6": [
            *v3_nr,
            *TRAJ_FEATURES,
            *INVENTORY_FEATURES,
            *DEAD_NW_FEATURES,
            *RESPAWN_FEATURES,
            *BUYBACK_FEATURES,
        ],
        "v5_all": [
            *v3_nr,
            *INVENTORY_FEATURES,
            *DEAD_NW_FEATURES,
            *TRAJ_FEATURES,
            *DRAFT_T_FEATURES,
        ],
    }
    return sets[feature_set]


FEATURE_SETS = (
    "base",
    "state",
    "full",
    "pairs",
    "buildings",
    "v3_norank",
    "v3",
    "v4",
    "v5",
    "v5_rank",
    "v5_inv",
    "v5_deadnw",
    "v5_traj",
    "v5_draftt",
    "v5_all",
    "v6_respawn",
    "v6_bb",
    "v6",
)


def features_for(
    t: dict[str, pl.DataFrame],
    match_ids: list[int],
    heroes: bool,
    draft: pl.DataFrame | None = None,
) -> pl.DataFrame:
    ids = pl.Series(match_ids, dtype=pl.Int64)

    def sub(df: pl.DataFrame) -> pl.DataFrame:
        return df.filter(pl.col("match_id").is_in(ids.implode())) if df.height else df

    f = build_features(
        sub(t["team_minute"]),
        sub(t["player_minute"]),
        sub(t["events"]),
        sub(t["players"]),
        with_heroes=heroes,
    )
    y = t["matches"].select("match_id", pl.col("radiant_win").cast(pl.Int8).alias("y"))
    f = f.join(y, on="match_id", how="left")
    if draft is not None:
        f = f.join(draft, on="match_id", how="left")
    f = draft_wr_at_minute(f)
    rank = t["matches"].select("match_id", pl.col("rank").cast(pl.Float64).alias("match_rank"))
    f = f.join(rank, on="match_id", how="left")
    a = t.get("aegis_minute")
    if a is not None:
        a = a.filter(pl.col("match_id").is_in(ids.implode()))
    f = add_roshan_features(f, a)
    return add_respawn_features(f, sub(t["events"]), a)


def match_weights(df: pl.DataFrame) -> np.ndarray:
    """1 / rows per match, so a 60-minute game counts as much as a 30-minute one."""
    return (1.0 / df.select(pl.len().over("match_id"))["len"].cast(pl.Float64)).to_numpy()


def _players_of(t: dict[str, pl.DataFrame], ids: list[int]) -> pl.DataFrame:
    return t["players"].filter(pl.col("match_id").is_in(pl.Series(ids, dtype=pl.Int64).implode()))


@dataclass
class Prepared:
    """Features and labels for one time split, ready to fit (shared by train and tuning)."""

    matches: pl.DataFrame
    split: Split
    feats: list[str]
    draft_stats: DraftStats | None
    draft_frame: pl.DataFrame | None
    my_ids: list[int]
    tr: pl.DataFrame
    ytr: np.ndarray
    va: pl.DataFrame
    yva: np.ndarray
    te: pl.DataFrame
    yte: np.ndarray


def prepare(
    t: dict[str, pl.DataFrame],
    heroes: bool = False,
    feature_set: str = "v3_norank",
    draft_patch: str = "all",
) -> Prepared:
    assert feature_set in FEATURE_SETS, feature_set
    m = t["matches"]
    split = time_split(m)
    mine = set(m.filter(pl.col("is_mine"))["match_id"].to_list())
    assert_disjoint(split, mine)
    all_ids = split.train + split.val + split.test
    my_ids = m.filter(pl.col("is_mine") & pl.col("keep"))["match_id"].to_list()

    assert draft_patch in ("all", "latest"), draft_patch
    feats = feature_list(feature_set)
    draft_stats: DraftStats | None = None
    draft_frame: pl.DataFrame | None = None
    if any(c in feats for c in DRAFT_FEATURES + DRAFT_T_FEATURES):
        train_m = m.filter(
            pl.col("match_id").is_in(pl.Series(split.train, dtype=pl.Int64).implode())
        )
        # "latest": hero statistics from the newest patch in the training block only, since hero
        # strength shifts between patches (D20). Other training rows still get features from them.
        stat_m = train_m
        if draft_patch == "latest":
            stat_m = train_m.filter(pl.col("game_version_id") == train_m["game_version_id"].max())
        stat_ids = stat_m["match_id"].to_list()
        stat_p = _players_of(t, stat_ids)
        draft_stats = DraftStats().fit(stat_p, stat_m)
        rest = sorted(set(split.train) - set(stat_ids)) + split.val + split.test + my_ids
        draft_frame = pl.concat(
            [
                out_of_fold(stat_p, stat_m),  # a match never sees its own result
                draft_stats.transform(_players_of(t, rest)),
            ]
        )
    f = features_for(t, all_ids, heroes, draft_frame)
    feats += hero_columns(f) if heroes else []

    def part(ids: list[int]) -> tuple[pl.DataFrame, np.ndarray]:
        d = f.filter(pl.col("match_id").is_in(pl.Series(ids, dtype=pl.Int64).implode()))
        d = d.filter(pl.col("minute") >= 1)
        return d, d["y"].to_numpy()

    (tr, ytr), (va, yva), (te, yte) = part(split.train), part(split.val), part(split.test)
    return Prepared(m, split, feats, draft_stats, draft_frame, my_ids, tr, ytr, va, yva, te, yte)


def train(
    t: dict[str, pl.DataFrame],
    heroes: bool = False,
    out_root: Path = MODELS_DIR,
    n_boot: int = 500,
    feature_set: str = "v5",
    weighted: bool = False,
    save_model: bool = True,
    draft_patch: str = "all",
    params: dict[str, Any] | None = None,
    tables: str = "main",
) -> dict[str, Any]:
    """Fit baseline + LightGBM, evaluate, and (by default) save and mark as LATEST.

    `tables` records which table sets `t` came from ("main", or "all" for load_all_tables), so
    the test block can be rebuilt later (test_block).

    The returned meta also carries "_preds" (test-row predictions, not saved) for comparisons.
    """
    d = prepare(t, heroes=heroes, feature_set=feature_set, draft_patch=draft_patch)
    m, split, feats, draft_stats, my_ids = d.matches, d.split, d.feats, d.draft_stats, d.my_ids
    draft_frame = d.draft_frame
    tr, ytr, va, yva, te, yte = d.tr, d.ytr, d.va, d.yva, d.te, d.yte
    wtr = match_weights(tr) if weighted else None
    wva = match_weights(va) if weighted else None
    base = Baseline().fit(tr, ytr, weight=wtr)
    gbm = LGBMWinProb(features=feats, params=params).fit(
        tr, ytr, va, yva, weight=wtr, val_weight=wva
    )
    gbm.draft = draft_stats
    mins = te["minute"].to_numpy()
    pb, pg = base.predict(te), gbm.predict(te)

    # My held-out games: every parsed game that passes the quality filters.
    fm = (
        features_for(t, my_ids, heroes, draft_frame).filter(pl.col("minute") >= 1)
        if my_ids
        else None
    )
    if fm is not None and heroes:
        for c in feats:
            if c not in fm.columns:
                fm = fm.with_columns(pl.lit(0).cast(pl.Int8).alias(c))
    mine_eval: dict[str, Any] = {}
    mine_preds = None
    if fm is not None and fm.height:
        ym, mm = fm["y"].to_numpy(), fm["minute"].to_numpy()
        pm_ = gbm.predict(fm)
        mine_preds = fm.select("match_id", "minute").with_columns(
            pl.Series("y", ym), pl.Series("p", pm_)
        )
        mine_eval = {
            "n_matches": len(my_ids),
            "baseline": evaluate(ym, base.predict(fm), mm, n_boot=n_boot),
            "lightgbm": evaluate(ym, pm_, mm, n_boot=n_boot),
        }

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out = out_root / f"winprob_{stamp}"
    meta: dict[str, Any] = {
        "created": stamp,
        "features": feats,
        "heroes": heroes,
        "feature_set": feature_set,
        "patch_ids": list(PATCH_IDS),  # the page warns when the active patch differs (D24)
        "weighted": weighted,
        "draft_patch": draft_patch,
        "tables": tables,
        "medals": sorted(int(x) for x in m.filter(pl.col("keep"))["medal"].drop_nulls().unique()),
        "params": gbm.params,
        "n_matches": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
        "n_rows": {"train": tr.height, "val": va.height, "test": te.height},
        "boundaries": split.boundaries,
        "best_iteration": gbm.booster.best_iteration if gbm.booster else None,
        # Model selection uses validation only; the test block is reported, never tuned on.
        "val": {"lightgbm": evaluate(yva, gbm.predict(va), va["minute"].to_numpy(), n_boot=0)},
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
    if save_model:
        save({"baseline": base, "lightgbm": gbm}, meta, out)
        (out_root / "LATEST").write_text(out.name)
        log.info("saved %s", out)
    meta["_preds"] = te.select("match_id", "minute").with_columns(
        pl.Series("y", yte), pl.Series("p", pg)
    )
    meta["_preds_mine"] = mine_preds
    return meta


def model_tables(meta: dict[str, Any]) -> dict[str, pl.DataFrame]:
    """The table sets a model was trained on (meta["tables"]; older models: main only)."""
    return load_all_tables() if meta.get("tables") == "all" else load_tables()


def test_block(meta: dict[str, Any]) -> tuple[dict[str, pl.DataFrame], list[int]]:
    """The model's tables and its held-out test matches, rebuilt with the same time split."""
    t = model_tables(meta)
    ids = time_split(t["matches"]).test
    if len(ids) != meta["n_matches"]["test"]:
        log.warning("test block has %d matches, model saw %d", len(ids), meta["n_matches"]["test"])
    return t, ids


def stratz_rows(
    matches: pl.DataFrame, te: pl.DataFrame, p_ours: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(y, p_stratz, p_ours, minute) for report minutes where STRATZ has a `winRates` entry.

    One row per (match, minute), so resampling rows within a minute resamples matches.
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
    return np.array(ys), np.array(ps), np.array(po), np.array(ms)


def stratz_benchmark(
    matches: pl.DataFrame, te: pl.DataFrame, p_ours: np.ndarray, n_boot: int = 500
) -> dict[str, Any]:
    """STRATZ's own per-minute `winRates` (index m = minute m) vs ours, on the same test rows.

    External reference only (DECISIONS D8): STRATZ's model and inputs are unknown to us, and it
    has `winRates` for only part of the test matches, so both are scored on that subset. The
    paired difference (ours minus STRATZ, D36) is what any "better" claim must rest on.
    """
    y, ps, po, mm = stratz_rows(matches, te, p_ours)
    if not len(y):
        return {}
    return {
        "n_matches": int(
            matches.filter(pl.col("match_id").is_in(te["match_id"].unique().implode())).height
        ),
        "stratz": evaluate(y, ps, mm, n_boot=n_boot),
        "lightgbm": evaluate(y, po, mm, n_boot=n_boot),
        "lgbm_minus_stratz": {
            metric: paired_delta(y, ps, po, mm, metric=metric, n_boot=n_boot)
            for metric in ("log_loss", "brier", "auc")
        },
    }


def latest_model_dir(root: Path = MODELS_DIR) -> Path | None:
    p = root / "LATEST"
    return root / p.read_text().strip() if p.exists() else None


def score_matches(
    t: dict[str, pl.DataFrame], model: LGBMWinProb, match_ids: list[int]
) -> pl.DataFrame:
    """Per-minute P(Radiant win) for the given matches."""
    f = model_frame(t, model, match_ids)
    return f.select("match_id", "minute").with_columns(pl.Series("p_radiant", model.predict(f)))


def model_frame(
    t: dict[str, pl.DataFrame], model: LGBMWinProb, match_ids: list[int]
) -> pl.DataFrame:
    """Feature rows (match_id, minute, model features), sorted, exactly as the model sees them."""
    heroes = any(c.startswith("h") and c[1:].isdigit() for c in model.features)
    draft = getattr(model, "draft", None)
    dr = draft.transform(_players_of(t, match_ids)) if draft is not None else None
    f = features_for(t, match_ids, heroes, dr)
    for c in model.features:
        if c not in f.columns:
            f = f.with_columns(pl.lit(0).cast(pl.Int8).alias(c))
    return f.sort("match_id", "minute")


def score_and_explain(
    t: dict[str, pl.DataFrame], model: LGBMWinProb, match_id: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(minutes, P(Radiant win), SHAP rows in Radiant log-odds) for one match, aligned (D28)."""
    from .explain import contributions

    f = model_frame(t, model, [match_id])
    return f["minute"].to_numpy(), model.predict(f), contributions(model, f)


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
