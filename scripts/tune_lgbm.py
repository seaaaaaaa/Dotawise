"""Small random search over LightGBM settings, scored on the validation block only.

Score = mean validation log loss over minutes 5/10/20/30/40 (one row per match each), so every
phase of the game counts equally. The test block is not looked at here.

    uv run python scripts/tune_lgbm.py --feature-set v3_norank --trials 16
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
from sklearn.metrics import log_loss

from dotawise.pipeline import FEATURE_SETS, load_tables, prepare
from dotawise.winprob import BUCKETS, LGBMWinProb

SPACE = {
    "learning_rate": [0.02, 0.03, 0.05],
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [50, 200, 800, 2000],
    "colsample_bytree": [0.5, 0.8, 1.0],
    "subsample": [0.7, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 10.0],
}


def score(model: LGBMWinProb, va, yva: np.ndarray) -> tuple[float, list[float]]:
    p = model.predict(va)
    mins = va["minute"].to_numpy()
    per = [float(log_loss(yva[mins == b], p[mins == b], labels=[0, 1])) for b in BUCKETS]
    return float(np.mean(per)), per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-set", choices=FEATURE_SETS, default="v3_norank")
    ap.add_argument("--trials", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    d = prepare(load_tables(), feature_set=args.feature_set)
    rng = np.random.default_rng(args.seed)
    trials: list[dict] = [{}]  # current defaults first
    for _ in range(args.trials):
        trials.append({k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()})
    rows = []
    for i, params in enumerate(trials):
        t0 = time.time()
        g = LGBMWinProb(features=d.feats, params=params).fit(d.tr, d.ytr, d.va, d.yva)
        mean, per = score(g, d.va, d.yva)
        rows.append((mean, per, params, g.booster.best_iteration if g.booster else None))
        print(
            f"{i:>2} mean {mean:.4f} | "
            + " ".join(f"{x:.4f}" for x in per)
            + f" | iters {rows[-1][3]} | {time.time() - t0:.0f}s | {params or 'defaults'}",
            flush=True,
        )
    rows.sort(key=lambda r: r[0])
    best, default = rows[0], next(r for r in rows if not r[2])
    print(
        f"\nDefault mean val log loss {default[0]:.4f}; best {best[0]:.4f} "
        f"({best[0] - default[0]:+.4f}) with {json.dumps(best[2])}"
    )


if __name__ == "__main__":
    main()
