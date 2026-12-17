"""Compare feature sets on one time split (edit CONFIGS); the first config is the reference.

Selection is by validation log loss; test deltas are paired bootstraps over matches.
Nothing is saved; train the chosen set with scripts/train_winprob.py.

    uv run python scripts/compare_features.py
"""

from __future__ import annotations

import logging

from dotawise.pipeline import load_tables, train
from dotawise.winprob import BUCKETS, paired_delta

CONFIGS = [
    ("v3 (current)", "v3_norank", {}),
    ("+ Cheese/Rapier/Gem held", "v5_inv", {}),
    ("+ networth of dead heroes", "v5_deadnw", {}),
    ("+ lead trajectory", "v5_traj", {}),
    ("+ draft strength given game length so far", "v5_draftt", {}),
    ("+ all of the above", "v5_all", {}),
]


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    t = load_tables()
    runs = {}
    for label, fs, kw in CONFIGS:
        meta = train(t, feature_set=fs, save_model=False, n_boot=200, **kw)
        runs[label] = meta
        print(f"trained {label}: {len(meta['features'])} features")
    ref_label = CONFIGS[0][0]
    ref = runs[ref_label]["_preds"].sort("match_id", "minute")
    head = (
        "| config | "
        + " | ".join(f"val {b}" for b in BUCKETS)
        + " | "
        + " | ".join(f"test {b}" for b in BUCKETS)
        + " |"
    )
    print("\nLog loss by minute (lower is better)\n" + head)
    print("|" + "---|" * (1 + 2 * len(BUCKETS)))
    for label, meta in runs.items():
        v = [
            meta["val"]["lightgbm"].get(str(b), {}).get("log_loss", {}).get("value")
            for b in BUCKETS
        ]
        te = [
            meta["test"]["lightgbm"].get(str(b), {}).get("log_loss", {}).get("value")
            for b in BUCKETS
        ]
        cells = [f"{x:.3f}" if x is not None else "–" for x in v + te]
        print(f"| {label} | " + " | ".join(cells) + " |")
    print(f"\nTest log loss minus '{ref_label}' (negative = better), paired 95% CI:")
    for label, meta in list(runs.items())[1:]:
        cur = meta["_preds"].sort("match_id", "minute")
        assert cur.select("match_id", "minute").equals(ref.select("match_id", "minute"))
        d = paired_delta(
            ref["y"].to_numpy(), ref["p"].to_numpy(), cur["p"].to_numpy(), ref["minute"].to_numpy()
        )
        cells = [
            f"{b}: {r['delta']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]" for b, r in d.items()
        ]
        print(f"  {label}\n    " + "\n    ".join(cells))
    full = runs[CONFIGS[-1][0]]
    print(f"\nTop features ({CONFIGS[-1][0]}):", list(full["importance"])[:12])
    a, c = runs[ref_label]["_preds_mine"], full["_preds_mine"]
    if a is not None and c is not None:
        a, c = a.sort("match_id", "minute"), c.sort("match_id", "minute")
        d = paired_delta(
            a["y"].to_numpy(), a["p"].to_numpy(), c["p"].to_numpy(), a["minute"].to_numpy()
        )
        print(f"My games, {CONFIGS[-1][0]} minus {ref_label}, paired 95% CI:")
        for b, r in d.items():
            print(f"  min {b}: {r['delta']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]")


if __name__ == "__main__":
    main()
