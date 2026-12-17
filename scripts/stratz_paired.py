"""Paired comparison with STRATZ's own win-rate curve for the saved production model (D36).

    uv run python scripts/stratz_paired.py

Rebuilds the test block from the model's saved split boundary, scores it, and bootstraps
ours minus STRATZ per report minute on the matches where STRATZ has `winRates`. Saves
data/reports/stratz_paired.json for the Model report page. No API calls.
"""

from __future__ import annotations

import json

import polars as pl

from dotawise.config import DATA_DIR
from dotawise.pipeline import latest_model_dir, load_tables, model_frame, stratz_rows
from dotawise.winprob import BUCKETS, load, paired_delta


def main() -> None:
    d = latest_model_dir()
    if d is None:
        raise SystemExit("No trained model.")
    model = load(d)
    meta = json.loads((d / "meta.json").read_text())
    t = load_tables()
    m = t["matches"]
    te_ids = m.filter(
        pl.col("keep")
        & ~pl.col("is_mine")
        & (pl.col("start_time") >= meta["boundaries"]["test_start"])
    )["match_id"].to_list()
    if len(te_ids) != meta["n_matches"]["test"]:
        n = meta["n_matches"]["test"]
        raise SystemExit(f"Test block has {len(te_ids)} matches, meta says {n}: tables changed.")
    f = model_frame(t, model, te_ids)
    y, ps, po, mm = stratz_rows(m, f, model.predict(f))
    out = {
        "model": d.name,
        "n_test_matches": len(te_ids),
        "n_rows": {str(b): int((mm == b).sum()) for b in BUCKETS},
        "lgbm_minus_stratz": {
            metric: paired_delta(y, ps, po, mm, metric=metric, n_boot=2000)
            for metric in ("log_loss", "brier", "auc")
        },
    }
    dest = DATA_DIR / "reports" / "stratz_paired.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    for b, r in out["lgbm_minus_stratz"]["log_loss"].items():
        print(f"minute {b}: log loss ours - STRATZ {r['delta']:+.4f} "
              f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]")  # fmt: skip
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
