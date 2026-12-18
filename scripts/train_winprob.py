"""Train and evaluate the win-probability models.

uv run python scripts/train_winprob.py                    # full: state + draft (default)
uv run python scripts/train_winprob.py --features base    # the original 14 features
uv run python scripts/train_winprob.py --all-ranks --features v5_rank   # every rank (D46)
uv run python scripts/compare_features.py                 # base vs state vs full, paired
"""

from __future__ import annotations

import argparse
import logging

from dotawise.pipeline import FEATURE_SETS, load_all_tables, load_tables, summary_table, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heroes", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--features", choices=FEATURE_SETS, default="v5")
    ap.add_argument("--weighted", action="store_true", help="weight rows 1/minutes per match")
    ap.add_argument("--draft-patch", choices=("all", "latest"), default="all")
    ap.add_argument(
        "--all-ranks", action="store_true", help="add the Legend..Immortal tables (D46)"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    meta = train(
        load_all_tables() if args.all_ranks else load_tables(),
        heroes=args.heroes,
        n_boot=args.n_boot,
        feature_set=args.features,
        weighted=args.weighted,
        draft_patch=args.draft_patch,
        tables="all" if args.all_ranks else "main",
    )
    print("matches:", meta["n_matches"], "rows:", meta["n_rows"])
    print("\nHeld-out test block (later matches):\n" + summary_table(meta))
    d = meta["test"]["lgbm_minus_baseline_logloss"]
    print("\nLightGBM − baseline log loss (negative = LightGBM better), 95% CI:")
    for b, r in d.items():
        print(f"  min {b}: {r['delta']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]")
    if meta["mine"]:
        print(f"\nMy games (held out, n={meta['mine']['n_matches']}):")
        for b, r in meta["mine"]["lightgbm"].items():
            if "log_loss" in r:
                print(
                    f"  min {b}: n={r['n']} log loss {r['log_loss']['value']:.3f} "
                    f"[{r['log_loss']['ci'][0]:.3f}, {r['log_loss']['ci'][1]:.3f}]"
                )
    print("\nTop features:", list(meta["importance"])[:8])


if __name__ == "__main__":
    main()
