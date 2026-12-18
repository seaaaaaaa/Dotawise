"""Benchmarks against players who won on the same hero and position (SPEC 6.3).

Crusader for my own coach; any medal with enough matches for the public page (D42).

Per player-game metrics are standardised against the peer group: Crusader winners on the same
hero and position, current patch (fallback: all heroes in that position when fewer than
MIN_PEERS games). z = (x - peer mean) / peer sd, so 0 = a typical winning Crusader.

Bayesian shrinkage, two levels, normal-normal (DECISIONS D23):
  habit (my position group, all heroes):  theta_role ~ N(0, tau2_role)
  hero  (one hero in that group):          theta_hero ~ N(theta_role, tau2_hero)
  my games:                                z_g ~ N(theta, sigma2_within)
tau2 and sigma2 are estimated from Crusader players with several games (method of moments).
With no games my estimate is the peer value; it moves to my own average as games accumulate.
Post-match only: these use whole-game data and never feed the win-probability model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .config import CRUSADER_MEDAL
from .normalize import constants
from .roles import LANE_OPPONENT, with_positions
from .wards import ward_spots as count_ward_spots

MIN_PEERS = 30
MIN_RANK_MATCHES = 500  # a medal needs this many kept matches for its own benchmark (D42)
KEY_ITEM_MIN_COST = 1000
KEY_ITEM_MIN_SHARE = 0.4
FIRST_WARD_CAP_MIN = 20.0
# Hero-level spread is estimated near 0 (z is already standardised per hero), but item timings
# and lanes are hero-specific; this floor keeps a hero's own games from being drowned (D23).
TAU2_HERO_FLOOR = 0.1

# name -> (label, unit, direction: +1 higher is better / -1 lower is better)
METRICS: dict[str, tuple[str, str, int]] = {
    "obs_10": ("observer wards by 10:00", "wards", +1),
    "obs_20": ("observer wards by 20:00", "wards", +1),
    "sen_10": ("sentry wards by 10:00", "wards", +1),
    "first_obs_min": ("first observer ward", "min", -1),
    "deaths_10": ("deaths before 10:00", "deaths", -1),
    "deaths_20": ("deaths before 20:00", "deaths", -1),
    "kp": ("kill participation", "%", +1),
    "lh_10": ("last hits at 10:00", "last hits", +1),
    "lane_lh_diff_10": ("last-hit lead over your lane opponent at 10:00", "lead", +1),
    "lane_xp_diff_10": ("XP lead over your lane opponent at 10:00", "lead", +1),
    "key_item_min": ("key item", "min", -1),
}
ROLE_METRICS: dict[str, list[str]] = {
    "support": ["obs_10", "obs_20", "sen_10", "first_obs_min", "deaths_10", "deaths_20", "kp",
                "key_item_min"],
    "offlane": ["lane_lh_diff_10", "lane_xp_diff_10", "deaths_10", "deaths_20", "kp",
                "key_item_min"],
    "mid": ["lh_10", "lane_lh_diff_10", "lane_xp_diff_10", "deaths_10", "kp", "key_item_min"],
    "carry": ["lh_10", "lane_lh_diff_10", "deaths_10", "kp", "key_item_min"],
}  # fmt: skip


# ---------------------------------------------------------------- per player-game metrics


def key_items(purchases: pl.DataFrame, winners: pl.DataFrame) -> pl.DataFrame:
    """Most common big item per (hero, pos) among winners: hero_id, pos, item_id, share."""
    c = constants()
    big = {
        c["item_id"][k]
        for k, v in c["item_cost"].items()
        if v >= KEY_ITEM_MIN_COST and not k.startswith("recipe") and k in c["item_id"]
    }
    first = (
        purchases.filter(pl.col("item_id").is_in(list(big)))
        .join(winners.select("match_id", "slot", "hero_id", "pos"), on=["match_id", "slot"])
        .group_by("match_id", "slot", "hero_id", "pos", "item_id")
        .agg(pl.col("time_s").min())
    )
    n = winners.group_by("hero_id", "pos").agg(pl.len().alias("n"))
    share = (
        first.group_by("hero_id", "pos", "item_id")
        .agg(pl.len().alias("k"))
        .join(n, on=["hero_id", "pos"])
        .with_columns((pl.col("k") / pl.col("n")).alias("share"))
        .filter(pl.col("share") >= KEY_ITEM_MIN_SHARE)
        .sort("share", descending=True)
        .group_by("hero_id", "pos", maintain_order=True)
        .first()
    )
    return share.select("hero_id", "pos", "item_id", "share")


def game_metrics(
    t: dict[str, pl.DataFrame], match_ids: pl.Series
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(one row per player-game with the METRICS columns, purchases of those games)."""
    ids = match_ids.implode()
    players = t["players"].filter(pl.col("match_id").is_in(ids))
    pm = t["player_minute"].filter(pl.col("match_id").is_in(ids))
    ev = t["events"].filter(pl.col("match_id").is_in(ids))
    p = with_positions(players, pm)
    keys = ["match_id", "slot"]

    def count(kind: str, until_s: int, name: str) -> pl.DataFrame:
        return (
            ev.filter((pl.col("kind") == kind) & (pl.col("time_s") <= until_s))
            .group_by(keys)
            .agg(pl.len().alias(name))
        )

    first_obs = (
        ev.filter(pl.col("kind") == "obs")
        .group_by(keys)
        .agg((pl.col("time_s").min() / 60).alias("first_obs_min"))
    )
    m10 = pm.filter(pl.col("minute") == 10).select(*keys, lh_10="lh", xp_10="xp")
    team_kills = players.group_by("match_id", "is_radiant").agg(pl.col("kills").sum().alias("tk"))
    out = p
    for df in (
        count("obs", 600, "obs_10"),
        count("obs", 1200, "obs_20"),
        count("sen", 600, "sen_10"),
        count("death", 600, "deaths_10"),
        count("death", 1200, "deaths_20"),
    ):
        out = out.join(df, on=keys, how="left")
    out = (
        out.join(first_obs, on=keys, how="left")
        .join(m10, on=keys, how="left")
        .join(team_kills, on=["match_id", "is_radiant"], how="left")
        .with_columns(
            [
                pl.col(c).fill_null(0)
                for c in ("obs_10", "obs_20", "sen_10", "deaths_10", "deaths_20")
            ]
        )
        .with_columns(
            pl.col("first_obs_min")
            .fill_null(FIRST_WARD_CAP_MIN)
            .clip(upper_bound=FIRST_WARD_CAP_MIN),
            (100 * (pl.col("kills") + pl.col("assists")) / pl.col("tk").clip(lower_bound=1)).alias(
                "kp"
            ),
            pl.col("pos").replace_strict(LANE_OPPONENT, default=None).alias("_opp_pos"),
        )
    )
    opp = out.select(
        "match_id",
        (~pl.col("is_radiant")).alias("is_radiant"),
        pl.col("pos").alias("_opp_pos"),
        pl.col("lh_10").alias("_opp_lh"),
        pl.col("xp_10").alias("_opp_xp"),
    )
    out = out.join(opp, on=["match_id", "is_radiant", "_opp_pos"], how="left").with_columns(
        (pl.col("lh_10") - pl.col("_opp_lh")).alias("lane_lh_diff_10"),
        (pl.col("xp_10") - pl.col("_opp_xp")).alias("lane_xp_diff_10"),
    )
    purchases = ev.filter(pl.col("kind") == "purchase").select(*keys, "item_id", "time_s")
    return out.drop("_opp_pos", "_opp_lh", "_opp_xp"), purchases


# ---------------------------------------------------------------- shrinkage


def shrink(
    z: np.ndarray, prior_mean: float, prior_var: float, sigma2: float
) -> tuple[float, float]:
    """Normal-normal posterior of the mean of z given prior N(prior_mean, prior_var)."""
    z = np.asarray(z, dtype=float)
    z = z[~np.isnan(z)]
    n = len(z)
    prec = 1.0 / prior_var + n / sigma2
    mean = (prior_mean / prior_var + z.sum() / sigma2) / prec
    return float(mean), float(1.0 / prec)


def moments(z: pl.DataFrame, group: list[str], min_games: int = 3) -> tuple[float, float]:
    """(tau2, sigma2) from player means: Var(mean_i) = tau2 + sigma2 / n_i."""
    g = (
        z.drop_nulls("z")
        .group_by(group)
        .agg(pl.col("z").mean().alias("m"), pl.col("z").var().alias("v"), pl.len().alias("n"))
        .filter(pl.col("n") >= min_games)
    )
    if g.height < 10:
        return 0.25, 1.0
    sigma2 = float((g["v"] * (g["n"] - 1)).sum() / (g["n"] - 1).sum())
    tau2 = float(g["m"].var() - (sigma2 / g["n"]).mean())
    return max(tau2, 0.01), max(sigma2, 1e-3)


# ---------------------------------------------------------------- the benchmark


@dataclass
class Benchmarks:
    """Fitted on one medal's matches (Crusader by default): peer means/sds per (hero, pos,
    metric) and shrinkage priors."""

    peers: pl.DataFrame = field(default_factory=pl.DataFrame)  # hero_id,pos,metric,mu,sd,n
    pos_peers: pl.DataFrame = field(default_factory=pl.DataFrame)  # pos,metric,mu,sd,n
    items: pl.DataFrame = field(default_factory=pl.DataFrame)  # hero_id,pos,item_id,share
    priors: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)
    n_matches: int = 0
    medal: int = CRUSADER_MEDAL
    # winners' ward counts per side/pos/kind/stage/square and winning games per side/pos (D43)
    ward_spots: pl.DataFrame = field(default_factory=pl.DataFrame)
    ward_games: pl.DataFrame = field(default_factory=pl.DataFrame)

    def fit(self, t: dict[str, pl.DataFrame], medal: int = CRUSADER_MEDAL) -> Benchmarks:
        m = t["matches"].filter(pl.col("keep") & (pl.col("medal") == medal) & ~pl.col("is_mine"))
        self.medal = medal
        self.n_matches = m.height
        g, purchases = game_metrics(t, m["match_id"])
        winners = g.filter(pl.col("won"))
        self.items = key_items(purchases, winners)
        ev = t["events"].filter(pl.col("match_id").is_in(m["match_id"].implode()))
        lasted = winners.join(m.select("match_id", "duration_s"), on="match_id")
        self.ward_spots, self.ward_games = count_ward_spots(ev, lasted)
        g = self._add_key_item(g, purchases)
        long = self._long(g)
        lw = long.filter(pl.col("won"))
        self.peers = lw.group_by("hero_id", "pos", "metric").agg(
            pl.col("x").mean().alias("mu"), pl.col("x").std().alias("sd"), pl.len().alias("n")
        )
        self.pos_peers = lw.group_by("pos", "metric").agg(
            pl.col("x").mean().alias("mu"), pl.col("x").std().alias("sd"), pl.len().alias("n")
        )
        z = self.standardise(long)
        for role, metrics in ROLE_METRICS.items():
            for met in metrics:
                zr = z.filter(
                    (pl.col("role_group") == role)
                    & (pl.col("metric") == met)
                    & (pl.col("steam_id") > 0)  # anonymous players can't be told apart
                )
                tau_r, sig = moments(zr, ["steam_id"])
                # hero level: spread of a player's hero means around their own role mean
                ph = zr.with_columns(pl.col("z").mean().over("steam_id").alias("_rm")).with_columns(
                    (pl.col("z") - pl.col("_rm")).alias("z")
                )
                tau_h, _ = moments(ph, ["steam_id", "hero_id"])
                self.priors[(role, met)] = {
                    "tau2_role": tau_r,
                    "tau2_hero": max(tau_h, TAU2_HERO_FLOOR),
                    "sigma2": sig,
                }
        return self

    def _add_key_item(self, g: pl.DataFrame, purchases: pl.DataFrame) -> pl.DataFrame:
        bought = (
            purchases.join(g.select("match_id", "slot", "hero_id", "pos"), on=["match_id", "slot"])
            .join(self.items.select("hero_id", "pos", "item_id"), on=["hero_id", "pos", "item_id"])
            .group_by("match_id", "slot")
            .agg((pl.col("time_s").min() / 60).alias("key_item_min"))
        )
        return g.join(bought, on=["match_id", "slot"], how="left")

    @staticmethod
    def _long(g: pl.DataFrame) -> pl.DataFrame:
        ids = [
            "match_id",
            "slot",
            "steam_id",
            "hero_id",
            "pos",
            "pos_estimated",
            "role_group",
            "won",
            "start_time",
        ]
        ids = [c for c in ids if c in g.columns]
        mets = [c for c in METRICS if c in g.columns]
        return g.unpivot(index=ids, on=mets, variable_name="metric", value_name="x").with_columns(
            pl.col("x").cast(pl.Float64)
        )

    def standardise(self, long: pl.DataFrame) -> pl.DataFrame:
        """Add mu, sd (hero+pos peers, else position peers) and z."""
        hp = self.peers.filter(pl.col("n") >= MIN_PEERS)
        out = long.join(hp, on=["hero_id", "pos", "metric"], how="left").join(
            self.pos_peers.rename({"mu": "mu_p", "sd": "sd_p", "n": "n_p"}),
            on=["pos", "metric"],
            how="left",
        )
        return out.with_columns(
            pl.col("mu").is_null().alias("peer_fallback"),
            pl.coalesce("mu", "mu_p").alias("mu"),
            pl.coalesce("sd", "sd_p").clip(lower_bound=0.25).alias("sd"),
            pl.coalesce("n", "n_p").alias("n_peers"),
        ).with_columns(((pl.col("x") - pl.col("mu")) / pl.col("sd")).alias("z"))

    # ------------------------------------------------------------ my numbers

    def my_games(self, t: dict[str, pl.DataFrame], steam_id: int) -> pl.DataFrame:
        m = t["matches"].filter(pl.col("is_mine") & pl.col("keep"))
        g, purchases = game_metrics(t, m["match_id"])
        g = g.filter(pl.col("steam_id") == steam_id).join(
            m.select("match_id", "start_time"), on="match_id"
        )
        g = self._add_key_item(g, purchases)
        return self.standardise(self._long(g))

    def match_players(self, t: dict[str, pl.DataFrame], match_id: int) -> pl.DataFrame:
        """All ten players of one match, standardised like `my_games` (for the public page)."""
        g, purchases = game_metrics(t, pl.Series([match_id], dtype=pl.Int64))
        return self.standardise(self._long(self._add_key_item(g, purchases)))

    # ------------------------------------------------------------ persistence (public demo)

    def save(self, d: Path) -> None:
        """Peer statistics only: aggregates over one medal's winners, no match or player rows."""
        d.mkdir(parents=True, exist_ok=True)
        self.peers.write_parquet(d / "peers.parquet")
        self.pos_peers.write_parquet(d / "pos_peers.parquet")
        self.items.write_parquet(d / "items.parquet")
        self.ward_spots.write_parquet(d / "ward_spots.parquet")
        self.ward_games.write_parquet(d / "ward_games.parquet")
        pri = [{"role": r, "metric": m, **v} for (r, m), v in self.priors.items()]
        meta = {"n_matches": self.n_matches, "medal": self.medal, "priors": pri}
        (d / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, d: Path) -> Benchmarks:
        meta = json.loads((d / "meta.json").read_text())
        ws, wg = d / "ward_spots.parquet", d / "ward_games.parquet"
        return cls(
            peers=pl.read_parquet(d / "peers.parquet"),
            pos_peers=pl.read_parquet(d / "pos_peers.parquet"),
            items=pl.read_parquet(d / "items.parquet"),
            priors={(p.pop("role"), p.pop("metric")): p for p in meta["priors"]},
            n_matches=int(meta["n_matches"]),
            medal=int(meta.get("medal", CRUSADER_MEDAL)),
            ward_spots=pl.read_parquet(ws) if ws.exists() else pl.DataFrame(),
            ward_games=pl.read_parquet(wg) if wg.exists() else pl.DataFrame(),
        )

    def gaps(self, mine: pl.DataFrame, role: str, hero_id: int | None = None) -> pl.DataFrame:
        """Shrunk estimate per metric for my role group (and one hero, if given).

        Columns: metric, label, unit, direction, n_games, my_raw, peer, est, lo, hi, z_est,
        p_behind (posterior probability I am on the worse side of the winners' average).
        """
        rows: list[dict[str, Any]] = []
        mr = mine.filter(pl.col("role_group") == role)
        for met in ROLE_METRICS.get(role, []):
            label, unit, direction = METRICS[met]
            pr = self.priors.get((role, met), {"tau2_role": 0.25, "tau2_hero": 0.1, "sigma2": 1.0})
            zr = mr.filter(pl.col("metric") == met).drop_nulls("z")
            mean, var = shrink(zr["z"].to_numpy(), 0.0, pr["tau2_role"], pr["sigma2"])
            sub = zr
            if hero_id is not None:
                sub = zr.filter(pl.col("hero_id") == hero_id)
                mean, var = shrink(sub["z"].to_numpy(), mean, pr["tau2_hero"] + var, pr["sigma2"])
            if hero_id is not None:
                ref = self._ref(hero_id, sub, met, role)
            elif sub.height:  # habit level: the average peer reference over my games
                ref = (float(sub["mu"].mean()), float(sub["sd"].mean()))
            else:
                ref = None
            mu, sd = ref if ref else (None, None)
            if met == "key_item_min" and hero_id is not None:
                label = self.item_label(hero_id, sub)
            sd_z = float(np.sqrt(var))
            worse = -direction * mean
            p_behind = float(0.5 * (1 + _erf(worse / (sd_z * np.sqrt(2)))))
            rows.append(
                {
                    "metric": met,
                    "label": label,
                    "unit": unit,
                    "direction": direction,
                    "n_games": sub.height,
                    "my_raw": float(sub["x"].mean()) if sub.height else None,
                    "peer": mu,
                    "est": mu + sd * mean if mu is not None else None,
                    "lo": mu + sd * (mean - 1.645 * sd_z) if mu is not None else None,
                    "hi": mu + sd * (mean + 1.645 * sd_z) if mu is not None else None,
                    "z_est": mean,
                    "z_sd": sd_z,
                    "p_behind": p_behind,
                }
            )
        return pl.DataFrame(rows)

    def item_label(self, hero_id: int, sub: pl.DataFrame) -> str:
        it = self.items.filter(pl.col("hero_id") == hero_id)
        if sub.height:
            it = it.filter(pl.col("pos") == sub["pos"][0])
        if it.height == 0:
            return METRICS["key_item_min"][0]
        c = constants()
        key = c["item_name"].get(int(it.sort("share", descending=True)["item_id"][0]))
        return str(c["item_dname"].get(key, key))

    def _ref(
        self, hero_id: int, sub: pl.DataFrame, met: str, role: str
    ) -> tuple[float, float] | None:
        if sub.height:
            r = sub.row(0, named=True)
            return float(r["mu"]), float(r["sd"])
        hp = self.peers.filter(
            (pl.col("hero_id") == hero_id) & (pl.col("metric") == met) & (pl.col("n") >= MIN_PEERS)
        )
        if hp.height:
            r = hp.sort("n", descending=True).row(0, named=True)
            return float(r["mu"]), float(r["sd"])
        return None


def medal_counts(*tables: dict[str, pl.DataFrame]) -> dict[int, int]:
    """Kept matches (not mine) per medal across table sets."""
    out: dict[int, int] = {}
    for t in tables:
        m = t["matches"].filter(pl.col("keep") & ~pl.col("is_mine") & pl.col("medal").is_not_null())
        for med, n in m.group_by("medal").len().iter_rows():
            out[int(med)] = out.get(int(med), 0) + int(n)
    return out


def rank_medals(counts: dict[int, int], min_matches: int = MIN_RANK_MATCHES) -> list[int]:
    """Medals with enough matches for their own benchmark."""
    return sorted(m for m, n in counts.items() if n >= min_matches)


def nearest_medal(medal: int | None, available: list[int]) -> int:
    """The benchmark medal for a match: its own if available, else the closest one (ties go to
    the lower medal); Crusader when the match shows no rank."""
    if not available:
        raise ValueError("no benchmark medals")
    if medal is None:
        return CRUSADER_MEDAL if CRUSADER_MEDAL in available else available[0]
    return min(available, key=lambda m: (abs(m - medal), m))


def fit_by_medal(
    *tables: dict[str, pl.DataFrame], min_matches: int = MIN_RANK_MATCHES
) -> dict[int, Benchmarks]:
    """One benchmark per medal with enough matches, each from the table set holding them."""
    out: dict[int, Benchmarks] = {}
    for med in rank_medals(medal_counts(*tables), min_matches):
        t = max(tables, key=lambda t: medal_counts(t).get(med, 0))
        out[med] = Benchmarks().fit(t, medal=med)
    return out


def _erf(x: float) -> float:
    from math import erf

    return erf(x)


def rank_gaps(gaps: pl.DataFrame, min_p: float = 0.8, max_p: float = 1.01) -> pl.DataFrame:
    """Measures where I am behind winning peers with min_p <= p_behind < max_p, clearest first.

    A gap my own games point against (raw average on the better side) is never reported.
    """
    if gaps.height == 0:
        return gaps
    g = gaps.filter(
        (pl.col("p_behind") >= min_p) & (pl.col("p_behind") < max_p) & pl.col("est").is_not_null()
    )
    g = g.filter(
        pl.col("my_raw").is_null() | ((pl.col("my_raw") - pl.col("peer")) * pl.col("direction") < 0)
    )
    return g.with_columns((-pl.col("direction") * pl.col("z_est")).alias("_worse")).sort(
        "_worse", descending=True
    )


def rank_strengths(gaps: pl.DataFrame, min_p: float = 0.8) -> pl.DataFrame:
    """Measures where I am ahead of winning peers with probability >= min_p, clearest first."""
    if gaps.height == 0:
        return gaps
    g = gaps.filter((1 - pl.col("p_behind") >= min_p) & pl.col("est").is_not_null())
    g = g.filter(
        pl.col("my_raw").is_null() | ((pl.col("my_raw") - pl.col("peer")) * pl.col("direction") > 0)
    )
    return g.with_columns((pl.col("direction") * pl.col("z_est")).alias("_better")).sort(
        "_better", descending=True
    )


def biggest_gap(gaps: pl.DataFrame, min_p: float = 0.8) -> dict[str, Any] | None:
    """The metric where I am most clearly behind winning Crusader peers, or None."""
    g = rank_gaps(gaps, min_p)
    return g.row(0, named=True) if g.height else None


def describe_gap(r: dict[str, Any], role: str, hero: str | None = None) -> str:
    """Neutral sentence, e.g. 'Your first observer ward comes 2.1 min later than ...'."""
    peers = f"winning Crusader {role} players" + (f" on {hero}" if hero else "")
    diff = r["est"] - r["peer"]
    if r["unit"] == "min":
        when = "later" if diff > 0 else "earlier"
        return f"Your {r['label']} comes {abs(diff):.1f} min {when} than {peers}."
    more = "more" if diff > 0 else "fewer"
    if r["unit"] == "lead":
        word = "bigger" if diff > 0 else "smaller"
        return f"Your {r['label']} is {abs(diff):,.0f} {word} than {peers}."
    if r["unit"] == "%":
        more = "higher" if diff > 0 else "lower"
        return f"Your {r['label']} is {abs(diff):.0f} points {more} than {peers}."
    return f"You average {abs(diff):.1f} {more} {r['label']} than {peers}."
