"""How the current model does at each rank (DECISIONS D41, D46).

    DOTAWISE_DATA_DIR=data/high_rank DOTAWISE_MEDALS=5,6,7,8 uv run python scripts/build_tables.py
    uv run python scripts/rank_check.py

Scores every kept Legend..Immortal match from scripts/high_rank.py with the production model
(trained on Herald..Archon) and compares it with the model's own test block, scored the same way:
log loss, AUC and calibration error at minutes 5/10/20/30/40, and the calibration slope (logistic
fit of the result on the logit of the prediction: 1 = right confidence, below 1 = overconfident,
above 1 = underconfident, i.e. leads convert to wins more than the model expects).

None of these matches were in training (the bracket was Herald..Archon). They overlap the training
period in time, which is fine for this question: it is about a different population, not the future.
The Legend+ tables have no inventory enrichment, so the Aegis features are absent there, as on
OpenDota data (D37 found that costs at most 0.003).
"""

from __future__ import annotations

import json

import polars as pl

from dotawise.config import DATA_DIR, HIGH_TABLES_DIR
from dotawise.pipeline import (
    latest_model_dir,
    load_tables,
    score_matches,
    stratz_benchmark,
    test_block,
)
from dotawise.winprob import BUCKETS, evaluate, load, slope_ci
from dotawise.winprob import calibration_slope as slope

NAMES = {5: "Legend", 6: "Ancient", 7: "Divine", 8: "Immortal"}


def group_metrics(sc: pl.DataFrame) -> dict[str, dict]:
    y = sc["radiant_win"].cast(pl.Int8).to_numpy()
    p = sc["p_radiant"].to_numpy()
    mins = sc["minute"].to_numpy()
    ev = evaluate(y, p, mins, n_boot=300)
    for b in BUCKETS:
        m = mins == b
        if m.sum() >= 50 and len(set(y[m].tolist())) == 2:
            ev[str(b)]["slope"] = {"value": slope(y[m], p[m]), "ci": slope_ci(y[m], p[m])}
    return ev


def scored(t: dict[str, pl.DataFrame], model, ids: list[int]) -> pl.DataFrame:
    sc = score_matches(t, model, ids).filter(pl.col("minute") >= 1)
    return sc.join(t["matches"].select("match_id", "radiant_win", "medal"), on="match_id")


def main() -> None:
    d = latest_model_dir()
    if d is None:
        raise SystemExit("No trained model.")
    model = load(d)
    meta = json.loads((d / "meta.json").read_text())

    groups: dict[str, dict] = {}
    counts: dict[str, int] = {}
    stratz: dict[str, dict] = {}
    if meta.get("tables") == "all":
        # Trained on every rank (D46): only the model's own test block is unseen, at every rank.
        t, ids = test_block(meta)
        sc = scored(t, model, ids)
        for med, name in {4: "Herald–Archon", **NAMES}.items():
            g = sc.filter(pl.col("medal") <= 4) if med == 4 else sc.filter(pl.col("medal") == med)
            counts[name] = int(g["match_id"].n_unique())
            if g.height:
                groups[name] = group_metrics(g)
                # STRATZ's own curve on the same matches, where it is published (D36 rule:
                # only a paired difference whose interval excludes 0 supports a claim).
                sz = stratz_benchmark(t["matches"], g, g["p_radiant"].to_numpy(), n_boot=1000)
                if sz:
                    stratz[name] = {
                        "n": sz["stratz"]["5"]["n"] if "5" in sz["stratz"] else None,
                        "stratz": {b: v["log_loss"]["value"] for b, v in sz["stratz"].items()
                                   if "log_loss" in v},
                        "ours": {b: v["log_loss"]["value"] for b, v in sz["lightgbm"].items()
                                 if "log_loss" in v},
                        "ours_minus_stratz": sz["lgbm_minus_stratz"]["log_loss"],
                    }  # fmt: skip
    else:
        main_t = load_tables()
        n_test = meta["n_matches"]["test"]
        m = main_t["matches"].filter(pl.col("keep") & ~pl.col("is_mine")).sort("start_time")
        groups["Herald–Archon (test block)"] = group_metrics(
            scored(main_t, model, m["match_id"].tail(n_test).to_list())
        )
        counts["Herald–Archon (test block)"] = n_test
        t = load_tables(HIGH_TABLES_DIR)
        hm = t["matches"].filter(pl.col("keep") & pl.col("medal").is_in(list(NAMES)))
        sc = scored(t, model, hm["match_id"].to_list())
        for med, name in NAMES.items():
            g = sc.filter(pl.col("medal") == med)
            counts[name] = int(hm.filter(pl.col("medal") == med).height)
            if g.height:
                groups[name] = group_metrics(g)

    def cell(ev: dict, b: int, k: str, ci: bool = True) -> str:
        r = ev.get(str(b), {})
        if k not in r:
            return "–"
        v = r[k]
        return f"{v['value']:.3f}" + (f" [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if ci else "")

    for k, title, ci in [
        ("log_loss", "Log loss [95% CI]", True),
        ("auc", "AUC", False),
        ("ece", "Calibration error", False),
        ("slope", "Calibration slope [95% CI] (1 = right; >1 = leads convert more than predicted)",
         True),
    ]:  # fmt: skip
        print(f"\n{title}\n| group | matches | " + " | ".join(f"min {b}" for b in BUCKETS) + " |")
        print("|---|---|" + "---|" * len(BUCKETS))
        for name, ev in groups.items():
            print(f"| {name} | {counts[name]:,} | "
                  + " | ".join(cell(ev, b, k, ci) for b in BUCKETS) + " |")  # fmt: skip

    for name, sz in stratz.items():
        print(f"\nSTRATZ's curve vs ours, {name} ({sz['n']} matches with a curve), log loss:")
        for b, r in sz["ours_minus_stratz"].items():
            ci = f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]"
            print(f"  min {b}: STRATZ {sz['stratz'][b]:.3f}, ours {sz['ours'][b]:.3f}, "
                  f"ours - STRATZ {r['delta']:+.4f} {ci}")  # fmt: skip
    out = {"model_dir": d.name, "counts": counts, "groups": groups, "stratz": stratz}
    dest = DATA_DIR / "reports" / "rank_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {dest.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
