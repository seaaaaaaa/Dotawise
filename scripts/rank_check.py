"""How the current model does above Archon, by medal (DECISIONS D41).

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

import inspect
import json

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from dotawise.config import DATA_DIR
from dotawise.pipeline import latest_model_dir, load_tables, score_matches
from dotawise.winprob import BUCKETS, evaluate, load

HIGH_TABLES = DATA_DIR / "high_rank" / "tables"
NAMES = {5: "Legend", 6: "Ancient", 7: "Divine", 8: "Immortal"}
# Unpenalised fit; scikit-learn 1.10 replaced `C` with `alpha` (= 1 / C), 1.9 has only `C`.
WEAK = (
    {"alpha": 1e-6} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 1e6}
)


def slope(y: np.ndarray, p: np.ndarray) -> float:
    """Calibration slope: coefficient of logit(p) in a logistic fit of y."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)).reshape(-1, 1)
    return float(LogisticRegression(**WEAK).fit(z, y).coef_[0, 0])


def slope_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 200, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    s = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) == 2:
            s.append(slope(y[i], p[i]))
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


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

    main_t = load_tables()
    n_test = meta["n_matches"]["test"]
    m = main_t["matches"].filter(pl.col("keep") & ~pl.col("is_mine")).sort("start_time")
    groups: dict[str, dict] = {
        "Herald–Archon (test block)": group_metrics(
            scored(main_t, model, m["match_id"].tail(n_test).to_list())
        )
    }
    counts = {"Herald–Archon (test block)": n_test}

    t = load_tables(HIGH_TABLES)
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

    out = {"model_dir": d.name, "counts": counts, "groups": groups}
    dest = DATA_DIR / "reports" / "rank_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {dest.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
