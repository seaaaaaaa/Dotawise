"""Sampling-bias check: main crawl (seeded from my games) vs second crawl (random Crusader
seeds), SPEC 5 / DECISIONS D26.

    DOTAWISE_DATA_DIR=data/seed2 uv run python scripts/build_tables.py   # once
    uv run python scripts/bias_check.py

Prints match-level and per-minute distribution differences (standardised mean difference and
Kolmogorov-Smirnov statistic) and the current model's accuracy on second-seed matches the main
crawl never saw.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from dotawise.config import DATA_DIR
from dotawise.pipeline import latest_model_dir, load_tables, score_matches
from dotawise.winprob import evaluate, load

SEED2_TABLES = DATA_DIR / "seed2" / "tables"


def smd(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((b.mean() - a.mean()) / s) if s > 0 else 0.0


def ks(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.abs(fa - fb).max())


def match_frame(t: dict[str, pl.DataFrame]) -> pl.DataFrame:
    m = t["matches"].filter(pl.col("keep") & ~pl.col("is_mine"))
    tm = t["team_minute"]
    at = {
        k: tm.filter(pl.col("minute") == k).select(
            "match_id",
            pl.col("nw_lead").abs().alias(f"abs_nw_lead_{k}"),
            (pl.col("radiant_kills") + pl.col("dire_kills")).alias(f"kills_{k}"),
        )
        for k in (10, 20)
    }
    out = m.select(
        "match_id",
        (pl.col("duration_s") / 60).alias("duration_min"),
        pl.col("rank").cast(pl.Float64).alias("avg_rank"),
        pl.col("radiant_win").cast(pl.Float64).alias("radiant_win"),
        (pl.col("lobby_type") == "RANKED").cast(pl.Float64).alias("ranked_share"),
        pl.col("is_crusader").cast(pl.Float64).alias("crusader_share"),
        "region_id",
    )
    for k in (10, 20):
        out = out.join(at[k], on="match_id", how="left")
    return out


def main() -> None:
    a_t, b_t = load_tables(), load_tables(SEED2_TABLES)
    a, b = match_frame(a_t), match_frame(b_t)
    overlap = set(a["match_id"]) & set(b["match_id"])
    print(f"main crawl: {a.height:,} matches; second seed: {b.height:,} ({len(overlap):,} shared)")
    b_new = b.filter(~pl.col("match_id").is_in(list(overlap)))

    out: dict = {"n_main": a.height, "n_seed2": b_new.height, "shared": len(overlap), "dist": []}
    print("\n| measure | main | second seed | SMD | KS |\n|---|---|---|---|---|")
    for c in [c for c in a.columns if c not in ("match_id", "region_id")]:
        x, y = a[c].to_numpy().astype(float), b_new[c].to_numpy().astype(float)
        out["dist"].append(
            {"measure": c, "main": float(np.nanmean(x)), "seed2": float(np.nanmean(y)),
             "smd": smd(x, y), "ks": ks(x, y)}
        )  # fmt: skip
        cells = [f"{np.nanmean(x):.2f}", f"{np.nanmean(y):.2f}", f"{smd(x, y):+.2f}"]
        print(f"| {c} | " + " | ".join(cells) + f" | {ks(x, y):.2f} |")
    ra = a["region_id"].value_counts(normalize=True).rename({"proportion": "main"})
    rb = b_new["region_id"].value_counts(normalize=True).rename({"proportion": "seed2"})
    reg = ra.join(rb, on="region_id", how="full", coalesce=True).fill_null(0.0)
    tv = 0.5 * float((reg["main"] - reg["seed2"]).abs().sum())
    print(f"\nRegion mix: total variation distance {tv:.2f}")
    out["region_tv"] = tv
    top = reg.sort("main", descending=True).row(0, named=True)
    out["main_top_region"] = {
        "region_id": top["region_id"],
        "main": top["main"],
        "seed2": top["seed2"],
    }
    print(reg.sort("main", descending=True).head(6).with_columns(pl.col(pl.Float64).round(3)))

    ha = a_t["players"].join(a.select("match_id"), on="match_id")["hero_id"]
    hb = b_t["players"].join(b_new.select("match_id"), on="match_id")["hero_id"]
    pa = ha.value_counts(normalize=True).rename({"proportion": "main"})
    pb = hb.value_counts(normalize=True).rename({"proportion": "seed2"})
    hp = pa.join(pb, on="hero_id", how="full", coalesce=True).fill_null(0.0)
    tv_h = 0.5 * float((hp["main"] - hp["seed2"]).abs().sum())
    corr = float(np.corrcoef(hp["main"].to_numpy(), hp["seed2"].to_numpy())[0, 1])
    print(f"Hero pick rates: total variation {tv_h:.2f}, correlation {corr:.2f}")
    out["hero_tv"], out["hero_corr"] = tv_h, corr

    d = latest_model_dir()
    model = load(d)
    ids = b_new["match_id"].to_list()
    sc = score_matches(b_t, model, ids).filter(pl.col("minute") >= 1)
    y = sc.join(b_t["matches"].select("match_id", "radiant_win"), on="match_id")
    ev = evaluate(
        y["radiant_win"].cast(pl.Int8).to_numpy(),
        y["p_radiant"].to_numpy(),
        y["minute"].to_numpy(),
        n_boot=500,
    )
    meta = json.loads((d / "meta.json").read_text())
    print("\nCurrent model on second-seed matches (never seen) vs its own test block:")
    print(
        "| minute | n | log loss, second seed [95% CI] | log loss, main test | AUC 2nd | AUC main |"
    )
    print("|---|---|---|---|---|---|")
    out["model"] = []
    for k, r in ev.items():
        if "log_loss" not in r:
            continue
        mt = meta["test"]["lightgbm"][k]
        out["model"].append(
            {"minute": int(k), "n": r["n"], "ll_seed2": r["log_loss"]["value"],
             "ll_seed2_ci": r["log_loss"]["ci"], "ll_main": mt["log_loss"]["value"],
             "auc_seed2": r["auc"]["value"], "auc_main": mt["auc"]["value"]}
        )  # fmt: skip
        print(
            f"| {k} | {r['n']} | {r['log_loss']['value']:.3f} [{r['log_loss']['ci'][0]:.3f}, "
            f"{r['log_loss']['ci'][1]:.3f}] | {mt['log_loss']['value']:.3f} | "
            f"{r['auc']['value']:.3f} | {mt['auc']['value']:.3f} |"
        )

    out["model_dir"] = d.name
    dest = DATA_DIR / "reports" / "bias_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"saved {dest.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
