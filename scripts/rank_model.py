"""Every-rank win-probability model against the Herald..Archon one (DECISIONS D46).

    uv run python scripts/rank_model.py

D41 found the production model (Herald..Archon, no rank input) overconfident early at Ancient and
Divine. This trains three LightGBM models on one chronological split of all kept matches, main
crawl plus the Legend..Immortal collection, and scores them on the same test block by rank:

    current     Herald..Archon training rows only, v5 features (the production recipe)
    all_ranks   every rank, v5 features (more data, no rank input)
    rank_input  every rank, v5 + match_rank (the lobby's average rank, known before the game)

Per rank group and minute: log loss, AUC, calibration error and calibration slope with 95% CIs,
and paired bootstrap log-loss differences (rank_input minus each other model). It also scores
rank_input with OpenDota-like rank noise (+0.8 +- 3.8, measured on 145 matches in both sources),
since the public page has to use OpenDota's average rank tier, and with the inventory features
unknown (OpenDota has no inventory snapshots). rank_input_recal adds a rank-aware recalibration
(RankCalibrator) fitted on the validation block. Saves data/reports/rank_model.json.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import polars as pl

from dotawise.config import DATA_DIR
from dotawise.pipeline import feature_list, load_all_tables, match_weights, prepare
from dotawise.roshan import INVENTORY_FEATURES
from dotawise.winprob import (
    BUCKETS,
    LGBMWinProb,
    RankCalibrator,
    calibration_slope,
    evaluate,
    paired_delta,
    slope_ci,
)

GROUPS = {"Herald–Archon": (1, 4), "Legend": (5, 5), "Ancient": (6, 6), "Divine": (7, 7),
          "Immortal": (8, 8)}  # fmt: skip
OD_RANK_BIAS, OD_RANK_SD = 0.8, 3.8  # OpenDota mean rank tier minus STRATZ rank (145 matches)


def group_eval(y: np.ndarray, p: np.ndarray, mins: np.ndarray) -> dict:
    ev = evaluate(y, p, mins, n_boot=300)
    for b in BUCKETS:
        m = mins == b
        if m.sum() >= 50 and len(set(y[m].tolist())) == 2:
            ev[str(b)]["slope"] = {
                "value": calibration_slope(y[m], p[m]),
                "ci": slope_ci(y[m], p[m]),
            }
    return ev


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t = load_all_tables()
    d = prepare(t, feature_set="v5_rank")
    medal = d.matches.select("match_id", "medal")
    tr, va, te = (x.join(medal, on="match_id", how="left") for x in (d.tr, d.va, d.te))
    low_tr, low_va = tr["medal"].to_numpy() <= 4, va["medal"].to_numpy() <= 4
    v5, v5r = feature_list("v5"), feature_list("v5_rank")
    models = {
        "current": LGBMWinProb(features=v5).fit(
            tr.filter(pl.Series(low_tr)), d.ytr[low_tr], va.filter(pl.Series(low_va)), d.yva[low_va]
        ),
        "all_ranks": LGBMWinProb(features=v5).fit(tr, d.ytr, va, d.yva),
        "rank_input": LGBMWinProb(features=v5r).fit(tr, d.ytr, va, d.yva),
    }
    preds = {k: mdl.predict(te) for k, mdl in models.items()}
    rng = np.random.default_rng(0)
    noisy = te.with_columns(
        (pl.col("match_rank") + pl.Series(rng.normal(OD_RANK_BIAS, OD_RANK_SD, te.height)))
        .clip(10, 80)
        .alias("match_rank")
    )
    preds["rank_input_od_noise"] = models["rank_input"].predict(noisy)
    # Rank-aware recalibration fitted on the validation block (also used for early stopping;
    # the calibrator has 10 parameters).
    cal = RankCalibrator().fit(
        models["rank_input"].predict(va), va["match_rank"].to_numpy(), va["minute"].to_numpy(),
        d.yva, match_weights(va),
    )  # fmt: skip
    preds["rank_input_recal"] = cal.transform(
        preds["rank_input"], te["match_rank"].to_numpy(), te["minute"].to_numpy()
    )
    # Public page: OpenDota data has no inventory snapshots (Cheese, Rapier, Gem unknown).
    no_inv = te.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in INVENTORY_FEATURES])
    preds["rank_input_no_inventory"] = models["rank_input"].predict(no_inv)
    preds["current_no_inventory"] = models["current"].predict(no_inv)
    preds["all_ranks_no_inventory"] = models["all_ranks"].predict(no_inv)

    y, mins, med = d.yte, te["minute"].to_numpy(), te["medal"].to_numpy()
    out: dict = {
        "n_matches": {
            "train": len(d.split.train),
            "val": len(d.split.val),
            "test": len(d.split.test),
        },  # fmt: skip
        "boundaries": d.split.boundaries,
        "best_iteration": {k: mdl.booster.best_iteration for k, mdl in models.items()},
        "groups": {},
    }
    for name, (lo, hi) in {"All ranks": (1, 8), **GROUPS}.items():
        g = (med >= lo) & (med <= hi)
        n = int(te.filter(pl.Series(g))["match_id"].n_unique())
        res: dict = {"n_matches": n, "models": {}, "deltas": {}}
        for k, p in preds.items():
            res["models"][k] = group_eval(y[g], p[g], mins[g])
        for other in ("current", "all_ranks"):
            res["deltas"][f"rank_input_minus_{other}"] = paired_delta(
                y[g], preds[other][g], preds["rank_input"][g], mins[g], n_boot=1000
            )
        for a, b in (
            ("current", "all_ranks"),
            ("rank_input", "rank_input_od_noise"),
            ("rank_input", "rank_input_recal"),
            ("current", "rank_input_recal"),
            ("current_no_inventory", "rank_input_no_inventory"),
            ("current_no_inventory", "all_ranks_no_inventory"),
        ):
            res["deltas"][f"{b}_minus_{a}"] = paired_delta(
                y[g], preds[a][g], preds[b][g], mins[g], n_boot=1000
            )  # fmt: skip
        out["groups"][name] = res
        print(f"\n## {name} ({n:,} test matches)")
        print("| model | " + " | ".join(f"min {b} log loss / slope" for b in BUCKETS) + " |")
        for k in preds:
            ev = res["models"][k]
            cells = []
            for b in BUCKETS:
                r = ev.get(str(b), {})
                ll = r.get("log_loss", {}).get("value")
                sl = r.get("slope", {}).get("value")
                cells.append("–" if ll is None else f"{ll:.3f} / {sl:.2f}" if sl else f"{ll:.3f}")
            print(f"| {k} | " + " | ".join(cells) + " |")
        for k, dd in res["deltas"].items():
            print(f"  {k}: " + ", ".join(
                f"{b}: {r['delta']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]"
                for b, r in dd.items()
            ))  # fmt: skip
    dest = DATA_DIR / "reports" / "rank_model.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {dest}")


if __name__ == "__main__":
    main()
