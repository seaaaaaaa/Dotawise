"""Try to improve TabPFN (D30): choose on validation, then score the chosen setup on test once.

    TABPFN_NO_BROWSER=1 uv run --group tabpfn python scripts/tabpfn_tune.py --stage val
    TABPFN_NO_BROWSER=1 uv run --group tabpfn python scripts/tabpfn_tune.py --stage test \
        --variant stack

Variants (all one 10k-match context per minute, TabPFN v2):
- base:  v5 features, 8 prompts (the D29 setup)
- est16: 16 prompts instead of 8
- top20: the 20 most important features by LightGBM gain (fewer noise columns)
- stack: v5 features + LightGBM's logit. For training rows it is out-of-fold (5 folds of whole
         matches, so no row sees a model that trained on its own match); for val/test rows it is
         the production model's, exactly what the coach would have at prediction time.
Each variant can then be recalibrated per minute (Platt, fitted on even-id validation matches)
and blended with LightGBM (weight chosen on validation). TabPFN runs in a child process that
never loads lightgbm (they segfault together on macOS). Test results go to
data/reports/tabpfn_benchmark.json under "tuned".
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time

import numpy as np
import polars as pl

from dotawise.config import DATA_DIR
from dotawise.foundation import (
    PerMinuteCalibrator,
    PerMinuteTabPFN,
    choose_weight,
    default_factory,
    logit,
    logit_blend,
)

BUCKETS = (5, 10, 20, 30, 40)  # = winprob.BUCKETS; not imported, the worker must not load lightgbm
CACHE = DATA_DIR / "cache" / "tabpfn_tune"
REPORT = DATA_DIR / "reports" / "tabpfn_benchmark.json"
N_CONTEXT = 10_000
VARIANTS = {
    "base": {"features": "v5", "overrides": {}},
    "est16": {"features": "v5", "overrides": {"n_estimators": 16}},
    "top20": {"features": "top20", "overrides": {}},
    "stack": {"features": "v5+lgbm", "overrides": {}},
}
log = logging.getLogger("tabpfn_tune")


def worker(names: list[str], splits: list[str], device: str, n_context: int) -> None:
    """Child process: TabPFN only (torch, no lightgbm)."""
    import torch  # noqa: F401

    meta = json.loads((CACHE / "meta.json").read_text())
    tr = pl.read_parquet(CACHE / "train.parquet")
    frames = {k: pl.read_parquet(CACHE / f"{k}.parquet") for k in splits}
    out = {}
    for name in names:
        v = VARIANTS[name]
        t0 = time.time()
        tab = PerMinuteTabPFN(
            meta["feature_sets"][v["features"]],
            n_context=n_context,
            minutes=list(BUCKETS),
            factory=default_factory("v2", device, **v["overrides"]),
        ).fit(tr, tr["y"].to_numpy())
        out[name] = {k: tab.predict(f).tolist() for k, f in frames.items()}
        out[name]["seconds"] = time.time() - t0
        log.info("%s: %.0fs", name, time.time() - t0)
    (CACHE / "preds.json").write_text(json.dumps(out))


def at_buckets(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("minute").is_in(list(BUCKETS))).sort("match_id", "minute")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], default="val")
    ap.add_argument("--variant", default="base", help="for --stage test: the one chosen on val")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--context", type=int, default=N_CONTEXT, help="matches per minute context")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--splits", default="val", help=argparse.SUPPRESS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.worker:
        worker(a.worker.split(","), a.splits.split(","), a.device, a.context)
        return

    from sklearn.metrics import log_loss

    from dotawise.pipeline import features_for, load_tables, prepare
    from dotawise.winprob import LGBMWinProb, evaluate, out_of_fold, paired_delta

    t = load_tables()
    d = prepare(t, feature_set="v5")
    feats = d.feats
    gbm = LGBMWinProb(features=feats).fit(d.tr, d.ytr, d.va, d.yva)
    top20 = list(gbm.importance())[:20]
    fm = features_for(t, d.my_ids, False, d.draft_frame).filter(pl.col("minute") >= 1)
    sets = {"val": at_buckets(d.va), "test": at_buckets(d.te), "mine": at_buckets(fm)}

    CACHE.mkdir(parents=True, exist_ok=True)
    tr_b = at_buckets(d.tr)
    need_stack = a.stage == "val" or VARIANTS[a.variant]["features"] == "v5+lgbm"
    if need_stack:
        t0 = time.time()
        oof = out_of_fold(d.tr, d.ytr, d.va, d.yva, feats)
        oof_b = d.tr.select("match_id", "minute").with_columns(pl.Series("lgbm_logit", logit(oof)))
        tr_b = tr_b.join(oof_b, on=["match_id", "minute"], how="left")
        log.info("out-of-fold LightGBM on %d training rows: %.0fs", d.tr.height, time.time() - t0)
    else:
        tr_b = tr_b.with_columns(pl.lit(0.0).alias("lgbm_logit"))
    keep = list(dict.fromkeys(["match_id", "minute", "y", *feats, "lgbm_logit"]))
    tr_b.select(keep).write_parquet(CACHE / "train.parquet")
    p_gbm = {}
    for k, f in sets.items():
        p_gbm[k] = gbm.predict(f)
        f.with_columns(pl.Series("lgbm_logit", logit(p_gbm[k]))).select(keep).write_parquet(
            CACHE / f"{k}.parquet"
        )
    feature_sets = {"v5": feats, "top20": top20, "v5+lgbm": [*feats, "lgbm_logit"]}
    (CACHE / "meta.json").write_text(json.dumps({"feature_sets": feature_sets}))

    names = list(VARIANTS) if a.stage == "val" else [a.variant]
    splits = ["val"] if a.stage == "val" else ["val", "test", "mine"]
    cmd = [sys.executable, __file__, "--worker", ",".join(names), "--splits", ",".join(splits),
           "--device", a.device, "--context", str(a.context)]  # fmt: skip
    subprocess.run(cmd, check=True)
    tp = json.loads((CACHE / "preds.json").read_text())

    y = {k: f["y"].to_numpy() for k, f in sets.items()}
    mins = {k: f["minute"].to_numpy() for k, f in sets.items()}
    even = sets["val"]["match_id"].to_numpy() % 2 == 0

    def candidates(name: str) -> dict[str, dict[str, np.ndarray]]:
        """The raw variant, + per-minute recalibration, + blend with recalibrated LightGBM."""
        raw = {k: np.array(v) for k, v in tp[name].items() if k != "seconds"}
        cal = PerMinuteCalibrator().fit(y["val"][even], raw["val"][even], mins["val"][even])
        rc = {k: cal.transform(p, mins[k]) for k, p in raw.items()}
        gcal = PerMinuteCalibrator().fit(y["val"][even], p_gbm["val"][even], mins["val"][even])
        g = {k: gcal.transform(p_gbm[k], mins[k]) for k in raw}
        w = choose_weight(y["val"][even], g["val"][even], rc["val"][even])
        bl = {k: logit_blend(g[k], rc[k], w) for k in raw}
        return {name: raw, f"{name} +recal": rc, f"{name} +recal, blend w={w:.2f}": bl}

    if a.stage == "val":
        odd = ~even
        rows = {"LightGBM (production)": {"val": p_gbm["val"]}}
        gcal = PerMinuteCalibrator().fit(y["val"][even], p_gbm["val"][even], mins["val"][even])
        rows["LightGBM +recal"] = {"val": gcal.transform(p_gbm["val"], mins["val"])}
        for name in names:
            rows |= candidates(name)
        print(
            "\nValidation log loss, odd-id half (recalibration and blend fitted on the even half)"
        )
        print("| model | " + " | ".join(f"min {b}" for b in BUCKETS) + " | mean |")
        print("|---|" + "---|" * (len(BUCKETS) + 1))
        for label, p in rows.items():
            cells = []
            for b in BUCKETS:
                r = odd & (mins["val"] == b)
                cells.append(log_loss(y["val"][r], np.clip(p["val"][r], 1e-6, 1 - 1e-6)))
            print(
                f"| {label} | "
                + " | ".join(f"{c:.4f}" for c in cells)
                + f" | {np.mean(cells):.4f} |"
            )
        print("\nseconds:", {n: round(tp[n]["seconds"]) for n in names})
        return

    # --stage test: the chosen variant only, every option fixed on validation beforehand.
    res = {"LightGBM (production)": p_gbm} | candidates(a.variant)
    ref = res["LightGBM (production)"]
    tuned = {"variant": a.variant, "seconds": tp[a.variant]["seconds"], "models": {}}
    print(f"\nTest log loss; difference from production LightGBM, paired 95% CI ({a.variant})")
    for label, p in res.items():
        ev = evaluate(y["test"], p["test"], mins["test"], n_boot=a.boot)
        dl = None if p is ref else paired_delta(
            y["test"], ref["test"], p["test"], mins["test"], n_boot=a.boot
        )  # fmt: skip
        mine = evaluate(y["mine"], p["mine"], mins["mine"], n_boot=0)
        tuned["models"][label] = {"test": ev, "test_minus_production": dl, "mine": mine}
        cells = []
        for b in BUCKETS:
            c = f"{ev[str(b)]['log_loss']['value']:.4f}"
            if dl:
                v = dl[str(b)]
                c += f" ({v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}])"
            cells.append(c)
        print(
            f"  {label}\n    "
            + "\n    ".join(f"{b}: {c}" for b, c in zip(BUCKETS, cells, strict=True))
        )
    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    rep["tuned"] = tuned
    REPORT.write_text(json.dumps(rep, indent=2))
    print(f"\nsaved {REPORT.relative_to(DATA_DIR.parent)} (tuned)")


if __name__ == "__main__":
    main()
