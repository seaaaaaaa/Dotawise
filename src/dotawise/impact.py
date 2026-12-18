"""Which habits move the win chance: double machine learning on player-games (DECISIONS D47).

The benchmark gaps (D23) say how far a player is from winners, but not which gaps matter: winners
die less partly *because* they are winning. For each role and measure this estimates the
partially linear model

    won = theta * measure + g(X) + e,      measure = m(X) + v

with X = what is fixed before the game starts (rank, hero, position, side, patch, draft strength).
g and m are LightGBM models fitted out of fold (5 folds, grouped by match), and theta is the slope
of the result's residual on the measure's residual (Chernozhukov et al. 2018). Standard errors
are clustered by match.

What this is and isn't: an *adjusted* association. It removes differences explained by rank,
hero, role and draft, but not the player's other skills (a careful player also positions better),
and measures from later in the game are partly results of winning. Game state at 10:00 is
deliberately not in X: for "deaths before 10:00" it is partly caused by the deaths themselves.
Effects are reported per STEP of each measure, in win-chance points.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from .benchmarks import METRICS, ROLE_METRICS, Benchmarks, game_metrics, key_items
from .draft import out_of_fold

CONFOUNDERS = ["medal", "pos", "is_radiant", "hero_id", "patch", "draft_wr", "draft_late"]
CATEGORICAL = ["pos", "hero_id", "patch"]
# One step of each measure, for reporting: "per 1 ward", "per 10 last hits", ...
STEP: dict[str, float] = {
    "obs_10": 1, "obs_20": 1, "sen_10": 1, "first_obs_min": 1, "deaths_10": 1, "deaths_20": 1,
    "kp": 10, "lh_10": 10, "lane_lh_diff_10": 10, "lane_xp_diff_10": 500, "key_item_min": 5,
}  # fmt: skip
STEP_WORDS: dict[str, str] = {
    "obs_10": "1 more observer by 10:00", "obs_20": "1 more observer by 20:00",
    "sen_10": "1 more sentry by 10:00", "first_obs_min": "first observer 1 min earlier",
    "deaths_10": "1 fewer death before 10:00", "deaths_20": "1 fewer death before 20:00",
    "kp": "10 points more kill participation", "lh_10": "10 more last hits at 10:00",
    "lane_lh_diff_10": "10 more last hits of lead at 10:00",
    "lane_xp_diff_10": "500 more XP of lead at 10:00", "key_item_min": "key item 5 min sooner",
}  # fmt: skip
# Measures taken after 10:00 are partly results of the game going well (reverse direction).
LATE = frozenset({"obs_20", "deaths_20", "kp", "key_item_min"})
N_FOLDS = 5
LGBM: dict[str, Any] = {
    "n_estimators": 250, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 100,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.9, "verbose": -1,
}  # fmt: skip


def habit_frame(t: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """One row per player-game in kept matches that aren't mine: the METRICS, the result and X.
    Draft strength is out of fold (no match sees its own result) and from the player's side."""
    m = t["matches"].filter(pl.col("keep") & ~pl.col("is_mine"))
    g, purchases = game_metrics(t, m["match_id"])
    items = key_items(purchases, g.filter(pl.col("won")))
    g = Benchmarks(items=items)._add_key_item(g, purchases)
    players = t["players"].filter(pl.col("match_id").is_in(m["match_id"].implode()))
    draft = out_of_fold(players, m)
    side = pl.when(pl.col("is_radiant")).then(1.0).otherwise(-1.0)
    return (
        g.join(
            m.select("match_id", "medal", "start_time", pl.col("game_version_id").alias("patch")),
            on="match_id",
        )
        .join(draft.select("match_id", "draft_wr", "draft_late"), on="match_id", how="left")
        .with_columns(
            (side * pl.col("draft_wr")).alias("draft_wr"),
            (side * pl.col("draft_late")).alias("draft_late"),
            pl.col("is_radiant").cast(pl.Int8),
            pl.col("won").cast(pl.Int8),
        )
        .filter(pl.col("pos").is_not_null())
    )  # fmt: skip


def _folds(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return (perm % k)[np.searchsorted(uniq, groups)]


def _cluster_se(psi: np.ndarray, groups: np.ndarray, denom: float) -> float:
    order = np.argsort(groups, kind="stable")
    g, idx = np.unique(groups[order], return_index=True)
    sums = np.add.reduceat(psi[order], idx)
    return float(np.sqrt(np.sum(sums**2)) / denom)


def dml_plr(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    groups: np.ndarray,
    cat: list[int],
    n_folds: int = N_FOLDS,
    seed: int = 0,
) -> dict[str, float]:
    """Partially linear DML: theta, its match-clustered SE, and the unadjusted slope with SE."""
    fold = _folds(groups, n_folds, seed)
    yhat, dhat = np.zeros(len(y)), np.zeros(len(y))
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        my = lgb.LGBMClassifier(**LGBM, random_state=seed).fit(
            x[tr], y[tr], categorical_feature=cat
        )
        yhat[te] = np.asarray(my.predict_proba(x[te]))[:, 1]
        md = lgb.LGBMRegressor(**LGBM, random_state=seed).fit(x[tr], d[tr], categorical_feature=cat)
        dhat[te] = np.asarray(md.predict(x[te]))
    u, v = y - yhat, d - dhat
    vv = float(v @ v)
    theta = float(v @ u) / vv
    se = _cluster_se((u - theta * v) * v, groups, vv)
    dc, yc = d - d.mean(), y - y.mean()
    dd = float(dc @ dc)
    naive = float(dc @ yc) / dd
    naive_se = _cluster_se((yc - naive * dc) * dc, groups, dd)
    # Share of the measure's variation explained by pre-game facts (high = little left to use).
    r2_d = 1 - vv / dd if dd > 0 else float("nan")
    return {"theta": theta, "se": se, "naive": naive, "naive_se": naive_se, "r2_d": r2_d}


@dataclass
class HabitEffect:
    role: str
    metric: str
    n: int
    n_matches: int
    effect: float  # win-chance points per STEP in the measure's "better" direction
    lo: float
    hi: float
    naive: float  # same, without adjusting for anything
    placebo: float  # same, with the measure shuffled (should be about 0)
    r2_d: float
    late: bool

    @property
    def clear(self) -> bool:
        """The 95% interval excludes zero."""
        return self.lo > 0 or self.hi < 0


def estimate_effects(
    frame: pl.DataFrame,
    roles: dict[str, list[str]] = ROLE_METRICS,
    n_folds: int = N_FOLDS,
    seed: int = 0,
) -> list[HabitEffect]:
    """One HabitEffect per (role, measure). Effects are signed so that positive = doing the
    measure's better direction (more wards, fewer deaths, earlier items) goes with winning more."""
    cat = [CONFOUNDERS.index(c) for c in CATEGORICAL]
    rng = np.random.default_rng(seed)
    out = []
    for role, metrics in roles.items():
        r = frame.filter(pl.col("role_group") == role)
        for met in metrics:
            s = r.filter(pl.col(met).is_not_null())
            if s.height < 1000:
                continue
            x = s.select(CONFOUNDERS).to_numpy().astype(np.float64)
            y = s["won"].to_numpy().astype(np.float64)
            d = s[met].to_numpy().astype(np.float64)
            grp = s["match_id"].to_numpy()
            res = dml_plr(y, d, x, grp, cat, n_folds, seed)
            pla = dml_plr(y, rng.permutation(d), x, grp, cat, n_folds, seed)
            k = 100 * STEP[met] * METRICS[met][2]  # points per step, better direction positive
            lo, hi = sorted(
                (k * (res["theta"] - 1.96 * res["se"]), k * (res["theta"] + 1.96 * res["se"]))
            )
            out.append(
                HabitEffect(
                    role=role,
                    metric=met,
                    n=s.height,
                    n_matches=int(s["match_id"].n_unique()),
                    effect=k * res["theta"],
                    lo=lo,
                    hi=hi,
                    naive=k * res["naive"],
                    placebo=k * pla["theta"],
                    r2_d=res["r2_d"],
                    late=met in LATE,
                )
            )
    return out


def effects_frame(effects: list[HabitEffect]) -> pl.DataFrame:
    return pl.DataFrame([{**e.__dict__, "clear": e.clear} for e in effects])


def gain_points(gap_row: dict[str, Any], effects: dict[tuple[str, str], dict[str, Any]],
                role: str) -> float | None:  # fmt: skip
    """Estimated win-chance points from closing one gap (Benchmarks.gaps row) to the winners'
    average: effect per step x steps of the gap. None without a clear estimate."""
    e = effects.get((role, gap_row["metric"]))
    if e is None or not e["clear"] or gap_row.get("est") is None:
        return None
    steps = (gap_row["peer"] - gap_row["est"]) * gap_row["direction"] / STEP[gap_row["metric"]]
    return float(e["effect"] * steps)
