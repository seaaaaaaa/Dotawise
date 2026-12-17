"""TabPFN vs LightGBM on the same time split, at the report minutes (D29).

    TABPFN_NO_BROWSER=1 uv run --group tabpfn python scripts/tabpfn_benchmark.py

Models, all fitted on the training block only (my games and the val/test blocks never enter a
context):
- LightGBM, production: every minute of every training match, early-stopped on validation.
- LightGBM, minute only: just the training rows at that minute (the data TabPFN sees), early-
  stopped on validation rows at that minute. Separates "the algorithm" from "the data volume".
- TabPFN with a context of n training matches at that minute, n in --contexts.
- Blend: logit-average of LightGBM (production) and the largest-context TabPFN; the weight is
  chosen on validation, then the test block is scored once.
Saves data/reports/tabpfn_benchmark.json for the Model report page.

TabPFN runs in a child process (`--worker`) that never imports lightgbm: with torch loaded,
LightGBM training segfaults on macOS (two OpenMP runtimes). Frames pass through Parquet files
in data/cache/tabpfn_bench/.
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
from dotawise.foundation import PerMinuteTabPFN, choose_weight, default_factory, logit_blend

BUCKETS = (5, 10, 20, 30, 40)  # = winprob.BUCKETS; not imported, the worker must not load lightgbm
CACHE = DATA_DIR / "cache" / "tabpfn_bench"
log = logging.getLogger("tabpfn_benchmark")


def worker(sizes: list[int], version: str, device: str) -> None:
    """Child process: TabPFN only (torch, no lightgbm)."""
    import torch  # noqa: F401

    meta = json.loads((CACHE / "meta.json").read_text())
    feats = meta["features"]
    tr = pl.read_parquet(CACHE / "train.parquet")
    sets = {k: pl.read_parquet(CACHE / f"{k}.parquet") for k in ("val", "test", "mine")}
    out = {}
    for n in sizes:
        t0 = time.time()
        tab = PerMinuteTabPFN(
            feats, n_context=n, minutes=list(BUCKETS), factory=default_factory(version, device)
        ).fit(tr, tr["y"].to_numpy())
        p = {k: tab.predict(v).tolist() for k, v in sets.items()}
        out[str(n)] = {"preds": p, "seconds": time.time() - t0, "context": tab.context_size}
        log.info("TabPFN %s, %d matches: %.0fs", version, n, time.time() - t0)
    (CACHE / "tabpfn_preds.json").write_text(json.dumps(out))


def at_buckets(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("minute").is_in(list(BUCKETS))).sort("match_id", "minute")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default="1000,3000,10000")
    ap.add_argument("--version", default="v2", help="TabPFN checkpoint; v2.5+ need a licence login")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sizes = [int(s) for s in a.contexts.split(",")]
    if a.worker:
        worker(sizes, a.version, a.device)
        return

    from dotawise.pipeline import features_for, load_tables, prepare
    from dotawise.winprob import LGBMWinProb, evaluate, paired_delta

    t = load_tables()
    d = prepare(t, feature_set="v5")
    feats = d.feats
    fm = features_for(t, d.my_ids, False, d.draft_frame).filter(pl.col("minute") >= 1)
    sets = {"val": at_buckets(d.va), "test": at_buckets(d.te), "mine": at_buckets(fm)}
    y = {k: v["y"].to_numpy() for k, v in sets.items()}
    mins = {k: v["minute"].to_numpy() for k, v in sets.items()}
    preds: dict[str, dict[str, np.ndarray]] = {}
    seconds: dict[str, float] = {}

    t0 = time.time()
    gbm = LGBMWinProb(features=feats).fit(d.tr, d.ytr, d.va, d.yva)
    preds["LightGBM (production)"] = {k: gbm.predict(v) for k, v in sets.items()}
    seconds["LightGBM (production)"] = time.time() - t0
    log.info("LightGBM production: %d rows, %.0fs", d.tr.height, seconds["LightGBM (production)"])

    t0 = time.time()
    p_min = {k: np.empty(v.height) for k, v in sets.items()}
    for b in BUCKETS:
        tr_b, va_b = d.tr.filter(pl.col("minute") == b), d.va.filter(pl.col("minute") == b)
        g = LGBMWinProb(features=feats).fit(tr_b, tr_b["y"].to_numpy(), va_b, va_b["y"].to_numpy())
        for k, v in sets.items():
            rows = mins[k] == b
            p_min[k][rows] = g.predict(v.filter(pl.col("minute") == b))
    preds["LightGBM (minute only)"] = p_min
    seconds["LightGBM (minute only)"] = time.time() - t0

    CACHE.mkdir(parents=True, exist_ok=True)
    keep = list(dict.fromkeys(["match_id", "minute", "y", *feats]))
    at_buckets(d.tr).select(keep).write_parquet(CACHE / "train.parquet")
    for k, v in sets.items():
        v.select(keep).write_parquet(CACHE / f"{k}.parquet")
    (CACHE / "meta.json").write_text(json.dumps({"features": feats}))
    cmd = [sys.executable, __file__, "--worker", "--contexts", a.contexts,
           "--version", a.version, "--device", a.device]  # fmt: skip
    subprocess.run(cmd, check=True)
    tp = json.loads((CACHE / "tabpfn_preds.json").read_text())
    for n in sizes:
        label = f"TabPFN {a.version}, {n:,} matches"
        r = tp[str(n)]
        preds[label] = {k: np.array(v) for k, v in r["preds"].items()}
        seconds[label] = r["seconds"]
        log.info("%s: contexts %s", label, r["context"])

    big = f"TabPFN {a.version}, {max(sizes):,} matches"
    ref = "LightGBM (production)"
    w = choose_weight(y["val"], preds[ref]["val"], preds[big]["val"])
    blend = f"Blend: {w:.2f} LightGBM + {1 - w:.2f} TabPFN"
    preds[blend] = {k: logit_blend(preds[ref][k], preds[big][k], w) for k in sets}
    log.info("blend weight on LightGBM, chosen on validation: %.2f", w)

    out: dict = {
        "version": a.version,
        "n_matches": {"train": len(d.split.train), "val": len(d.split.val),
                      "test": len(d.split.test), "mine": len(d.my_ids)},
        "blend_weight_lightgbm": w,
        "models": {},
    }  # fmt: skip
    for label, p in preds.items():
        out["models"][label] = {
            "seconds": seconds.get(label),
            "val": evaluate(y["val"], p["val"], mins["val"], n_boot=0),
            "test": evaluate(y["test"], p["test"], mins["test"], n_boot=a.boot),
            "mine": evaluate(y["mine"], p["mine"], mins["mine"], n_boot=0),
            "test_minus_production": None
            if label == ref
            else paired_delta(
                y["test"], preds[ref]["test"], p["test"], mins["test"], n_boot=a.boot
            ),
        }

    def ll(r: dict, b: int) -> str:
        v = r.get(str(b), {}).get("log_loss")
        return f"{v['value']:.3f}" if v else "–"

    for split in ("val", "test", "mine"):
        print(f"\nLog loss, {split} (lower is better)")
        print("| model | " + " | ".join(f"min {b}" for b in BUCKETS) + " |")
        print("|---|" + "---|" * len(BUCKETS))
        for label, r in out["models"].items():
            print(f"| {label} | " + " | ".join(ll(r[split], b) for b in BUCKETS) + " |")
    print(f"\nTest log loss minus {ref} (negative = better), paired 95% CI:")
    for label, r in out["models"].items():
        if r["test_minus_production"]:
            cells = [
                f"{b}: {v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
                for b, v in r["test_minus_production"].items()
            ]
            print(f"  {label}\n    " + "\n    ".join(cells))
    print("\nTest AUC:")
    for label, r in out["models"].items():
        aucs = [f"{r['test'][str(b)]['auc']['value']:.3f}" for b in BUCKETS]
        print(f"  {label}: " + " ".join(aucs))
    dest = DATA_DIR / "reports" / "tabpfn_benchmark.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {dest.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
