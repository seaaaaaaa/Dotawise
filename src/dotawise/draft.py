"""Draft strength from hero statistics, fitted on training matches only (DECISIONS D18, D19).

Per hero, from training matches:
- win rate, shrunk toward 50% with `k` pseudo-games (rare heroes stay near 50%);
- "late" score: shrunk win rate in games lasting >= 40 min minus in shorter games, i.e. how
  much the hero's team gains when the game goes long. Duration is a post-game quantity, but it
  is only used as a property of the hero learned from other (training) matches.

Per hero pair, beyond what the two heroes' own win rates predict (an additive logit model):
- synergy(a, b), same team: (wins - expected wins) / (games + k_pair), expected per game
  sigmoid(logit wr_a + logit wr_b). Shrinks to 0 for pairs seen rarely.
- counter(a, b), a against b: same residual from a's side, expected sigmoid(logit wr_a -
  logit wr_b). Antisymmetric: counter(b, a) = -counter(a, b).

Per match (Radiant minus Dire):
- draft_wr = sum of logit(win rate); draft_late = sum of late scores;
- draft_syn = sum of synergy over the 10 same-team pairs on each side, Radiant minus Dire;
- draft_counter = sum of counter(r, d) over the 25 Radiant-vs-Dire pairs.

Target leakage guard: rows of a training match get draft features from statistics fitted on the
other folds (out-of-fold). Validation, test and my games use statistics from all training matches.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

DRAFT_FEATURES = ["draft_wr", "draft_late"]
PAIR_FEATURES = ["draft_syn", "draft_counter"]
# D22: hero win rate among games that reached minute T, for T in REACH; the row at minute t uses
# the largest T <= t (the game has lasted at least t, which is known at t).
REACH = (0, 10, 20, 30, 40, 50)
DRAFT_T_FEATURES = ["draft_wr_t"]
LONG_GAME_S = 40 * 60

_PAIR_SCHEMA = {"a": pl.Int64, "b": pl.Int64, "v": pl.Float64}


def _sigmoid(x: pl.Expr) -> pl.Expr:
    return 1.0 / (1.0 + (-x).exp())


def _same_team_pairs(p: pl.DataFrame) -> pl.DataFrame:
    """(match_id, a, b, is_radiant, ...) for a < b on the same side."""
    return (
        p.join(p, on=["match_id", "is_radiant"], suffix="_b")
        .filter(pl.col("hero_id") < pl.col("hero_id_b"))
        .rename({"hero_id": "a", "hero_id_b": "b"})
    )


def _cross_pairs(p: pl.DataFrame) -> pl.DataFrame:
    """(match_id, a, b, a_is_radiant, ...) for a < b on opposite sides."""
    return (
        p.join(p, on="match_id", suffix="_b")
        .filter(
            (pl.col("is_radiant") != pl.col("is_radiant_b"))
            & (pl.col("hero_id") < pl.col("hero_id_b"))
        )
        .rename({"hero_id": "a", "hero_id_b": "b"})
    )


@dataclass
class DraftStats:
    k: float = 30.0
    k_pair: float = 20.0
    wr: dict[int, float] = field(default_factory=dict)
    late: dict[int, float] = field(default_factory=dict)
    wr_reach: dict[int, dict[int, float]] = field(default_factory=dict)  # T -> hero -> rate
    syn: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_PAIR_SCHEMA))
    ctr: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_PAIR_SCHEMA))
    n_matches: int = 0

    def fit(self, players: pl.DataFrame, matches: pl.DataFrame) -> DraftStats:
        p = players.join(matches.select("match_id", "duration_s"), on="match_id", how="inner")
        p = p.filter(pl.col("won").is_not_null())
        long_ = pl.col("duration_s") >= LONG_GAME_S
        g = p.group_by("hero_id").agg(
            pl.len().alias("n"),
            pl.col("won").cast(pl.Float64).sum().alias("w"),
            long_.cast(pl.Float64).sum().alias("n_long"),
            (pl.col("won") & long_).cast(pl.Float64).sum().alias("w_long"),
        )
        k = self.k
        g = g.with_columns(
            ((pl.col("w") + 0.5 * k) / (pl.col("n") + k)).alias("wr"),
            (
                (pl.col("w_long") + 0.5 * k) / (pl.col("n_long") + k)
                - (pl.col("w") - pl.col("w_long") + 0.5 * k) / (pl.col("n") - pl.col("n_long") + k)
            ).alias("late"),
        )
        self.wr = dict(zip(g["hero_id"].to_list(), g["wr"].to_list(), strict=True))
        self.late = dict(zip(g["hero_id"].to_list(), g["late"].to_list(), strict=True))
        self.n_matches = matches.height
        # Win rate given the game reached minute T, shrunk toward the hero's overall rate.
        self.wr_reach = {}
        for T in REACH:
            gt = (
                p.filter(pl.col("duration_s") > 60 * T)
                .group_by("hero_id")
                .agg(pl.len().alias("n"), pl.col("won").cast(pl.Float64).sum().alias("w"))
            )
            self.wr_reach[T] = {
                h: (w + k * self.wr.get(h, 0.5)) / (n + k)
                for h, n, w in gt.select("hero_id", "n", "w").iter_rows()
            }
        self._fit_pairs(p.select("match_id", "hero_id", "is_radiant", "won"))
        return self

    def _logits(self, p: pl.DataFrame) -> pl.DataFrame:
        lg = pl.DataFrame(
            {
                "hero_id": list(self.wr),
                "l": [float(np.log(w / (1 - w))) for w in self.wr.values()],
            },
            schema={"hero_id": pl.Int64, "l": pl.Float64},
        )
        return p.join(lg, on="hero_id", how="left").with_columns(pl.col("l").fill_null(0.0))

    def _fit_pairs(self, p: pl.DataFrame) -> None:
        kp = self.k_pair
        p = self._logits(p)
        same = _same_team_pairs(p)
        self.syn = (
            same.group_by("a", "b")
            .agg(
                pl.len().alias("n"),
                pl.col("won").cast(pl.Float64).sum().alias("w"),
                _sigmoid(pl.col("l") + pl.col("l_b")).sum().alias("e"),
            )
            .select("a", "b", ((pl.col("w") - pl.col("e")) / (pl.col("n") + kp)).alias("v"))
        )
        cross = _cross_pairs(p)  # `won` is from a's side
        self.ctr = (
            cross.group_by("a", "b")
            .agg(
                pl.len().alias("n"),
                pl.col("won").cast(pl.Float64).sum().alias("w"),
                _sigmoid(pl.col("l") - pl.col("l_b")).sum().alias("e"),
            )
            .select("a", "b", ((pl.col("w") - pl.col("e")) / (pl.col("n") + kp)).alias("v"))
        )

    def transform(self, players: pl.DataFrame) -> pl.DataFrame:
        """One row per match with DRAFT_FEATURES + PAIR_FEATURES, Radiant minus Dire.

        Unknown heroes count as 50% and unseen pairs as 0."""
        wr = np.array([self.wr.get(h, 0.5) for h in players["hero_id"].to_list()], dtype=float)
        late = np.array([self.late.get(h, 0.0) for h in players["hero_id"].to_list()], dtype=float)
        sign = np.where(players["is_radiant"].to_numpy(), 1.0, -1.0)
        logit = np.log(wr / (1 - wr))
        d = players.select("match_id").with_columns(
            pl.Series("_wr", sign * logit), pl.Series("_late", sign * late)
        )
        reach_cols = {}
        heroes = players["hero_id"].to_list()
        for T in REACH:
            r = np.array(
                [self.wr_reach.get(T, {}).get(h, self.wr.get(h, 0.5)) for h in heroes], dtype=float
            )
            reach_cols[f"_r{T}"] = sign * np.log(r / (1 - r))
        d = d.with_columns([pl.Series(k, v) for k, v in reach_cols.items()])
        out = d.group_by("match_id").agg(
            pl.col("_wr").sum().alias("draft_wr"),
            pl.col("_late").sum().alias("draft_late"),
            *[pl.col(f"_r{T}").sum().alias(f"draft_wr_r{T}") for T in REACH],
        )
        p = players.select("match_id", "hero_id", "is_radiant")
        syn = (
            _same_team_pairs(p)
            .join(self.syn, on=["a", "b"], how="left")
            .with_columns(pl.col("v").fill_null(0.0))
            .group_by("match_id")
            .agg(
                pl.when(pl.col("is_radiant"))
                .then(pl.col("v"))
                .otherwise(-pl.col("v"))
                .sum()
                .alias("draft_syn")
            )
        )
        ctr = (
            _cross_pairs(p)
            .join(self.ctr, on=["a", "b"], how="left")
            .with_columns(pl.col("v").fill_null(0.0))
            .group_by("match_id")
            .agg(
                pl.when(pl.col("is_radiant"))
                .then(pl.col("v"))
                .otherwise(-pl.col("v"))
                .sum()
                .alias("draft_counter")
            )
        )
        return (
            out.join(syn, on="match_id", how="left")
            .join(ctr, on="match_id", how="left")
            .with_columns(
                pl.col("draft_syn").fill_null(0.0), pl.col("draft_counter").fill_null(0.0)
            )
        )


def out_of_fold(
    players: pl.DataFrame, matches: pl.DataFrame, n_folds: int = 5, k: float = 30.0
) -> pl.DataFrame:
    """Draft features for `matches`, each fold's from statistics fitted on the other folds."""
    m = matches.with_columns((pl.col("match_id") % n_folds).alias("fold"))  # ids ~ random here
    parts = []
    for f in range(n_folds):
        fit_m = m.filter(pl.col("fold") != f)
        out_ids = m.filter(pl.col("fold") == f)["match_id"]
        fit_p = players.filter(pl.col("match_id").is_in(fit_m["match_id"].implode()))
        st = DraftStats(k=k).fit(fit_p, fit_m)
        parts.append(st.transform(players.filter(pl.col("match_id").is_in(out_ids.implode()))))
    return pl.concat(parts)


def draft_wr_at_minute(f: pl.DataFrame) -> pl.DataFrame:
    """Add draft_wr_t: the reach-T draft score for the largest T in REACH with T <= minute."""
    if f"draft_wr_r{REACH[0]}" not in f.columns:
        return f.with_columns(pl.lit(None, dtype=pl.Float64).alias("draft_wr_t"))
    expr = pl.col(f"draft_wr_r{REACH[0]}")
    for T in REACH[1:]:
        expr = pl.when(pl.col("minute") >= T).then(pl.col(f"draft_wr_r{T}")).otherwise(expr)
    return f.with_columns(expr.alias("draft_wr_t"))
