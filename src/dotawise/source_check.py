"""Does the win-probability model hold up on OpenDota data? (DECISIONS D37)

The model is trained on STRATZ matches. A public demo would read visitors' matches from OpenDota,
converted into the same schema (D7). This scores the same test matches from both sources and
compares them, splitting the gap into two causes:

- "stratz_no_inv": STRATZ data with the inventory-based inputs removed (Aegis, Cheese, Rapier,
  Gem; D21), which OpenDota cannot supply. Isolates the cost of the missing inputs.
- "opendota": the OpenDota conversion. Its gap to "stratz_no_inv" is the conversion itself.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from .normalize import opendota_to_canonical
from .pipeline import model_frame
from .tables import TABLE_NAMES
from .winprob import BUCKETS, evaluate, paired_delta

INVENTORY_FEATURES = ("cheese_diff", "rapier_diff", "gem_diff")


def opendota_tables(
    raw: list[dict[str, Any]],
    game_versions: dict[int, int | None] | None = None,
    like: dict[str, pl.DataFrame] | None = None,
) -> dict[str, pl.DataFrame]:
    """Canonical tables for OpenDota match JSONs (no aegis_minute: OpenDota has no inventories).

    `like` (e.g. the STRATZ tables) adds any column OpenDota lacks as nulls of the same type,
    such as `time_dead` on death events, so feature code sees one schema.
    """
    game_versions = game_versions or {}
    acc: dict[str, list[dict[str, Any]]] = {k: [] for k in TABLE_NAMES}
    for m in raw:
        t = opendota_to_canonical(m, game_version_id=game_versions.get(int(m["match_id"])))
        for k in TABLE_NAMES:
            acc[k].extend(t[k])
    out = {k: pl.DataFrame(v, infer_schema_length=None) for k, v in acc.items() if v}
    for k, ref in (like or {}).items():
        if k in out:
            missing = [pl.lit(None, dtype=dt).alias(c) for c, dt in ref.schema.items()
                       if c not in out[k].columns]  # fmt: skip
            if missing:
                out[k] = out[k].with_columns(missing)
    return out


def without_inventory(t: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    return {k: v for k, v in t.items() if k != "aegis_minute"}


def scored(model: Any, t: dict[str, pl.DataFrame], ids: list[int]) -> pl.DataFrame:
    """match_id, minute, y, p and the model's inputs, report minutes only."""
    f = model_frame(t, model, ids)
    f = f.with_columns(pl.Series("p", model.predict(f)))
    return f.filter(pl.col("minute").is_in(list(BUCKETS)))


def compare(
    model: Any,
    versions: dict[str, dict[str, pl.DataFrame]],
    ids: list[int],
    reference: str = "stratz",
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Score every version on the (match, minute) rows they all have; metrics, paired deltas
    against `reference`, and how far each version's predictions sit from the reference's."""
    frames = {name: scored(model, t, ids) for name, t in versions.items()}
    keys = None
    for f in frames.values():
        k = f.select("match_id", "minute")
        keys = k if keys is None else keys.join(k, on=["match_id", "minute"])
    assert keys is not None
    keys = keys.sort("match_id", "minute")
    aligned = {
        name: keys.join(f, on=["match_id", "minute"], how="left") for name, f in frames.items()
    }
    ref = aligned[reference]
    y = ref["y"].to_numpy().astype(int)
    mins = ref["minute"].to_numpy()
    out: dict[str, Any] = {
        "n_matches": int(keys["match_id"].n_unique()),
        "n_rows": {str(b): int((mins == b).sum()) for b in BUCKETS},
        "metrics": {},
        "minus_reference": {},
        "abs_gap_to_reference": {},
    }
    pr = ref["p"].to_numpy()
    for name, f in aligned.items():
        p = f["p"].to_numpy()
        out["metrics"][name] = evaluate(y, p, mins, n_boot=n_boot)
        if name == reference:
            continue
        out["minus_reference"][name] = paired_delta(y, pr, p, mins, n_boot=n_boot)
        gap = np.abs(p - pr)
        out["abs_gap_to_reference"][name] = {
            str(b): {
                "mean": float(gap[mins == b].mean()),
                "p90": float(np.quantile(gap[mins == b], 0.9)),
            }
            for b in BUCKETS
            if (mins == b).any()
        }
    return out


def input_gaps(
    a: pl.DataFrame, b: pl.DataFrame, features: list[str], minute: int | None = None
) -> pl.DataFrame:
    """Per feature: mean |a - b| on shared rows, and the share of rows where they differ."""
    j = a.join(b, on=["match_id", "minute"], suffix="_b")
    if minute is not None:
        j = j.filter(pl.col("minute") == minute)
    rows = []
    for c in features:
        if c not in j.columns or f"{c}_b" not in j.columns:
            continue
        x = j[c].cast(pl.Float64).to_numpy()
        z = j[f"{c}_b"].cast(pl.Float64).to_numpy()
        ok = ~(np.isnan(x) | np.isnan(z))
        both_missing = np.isnan(x) & np.isnan(z)
        d = np.abs(x[ok] - z[ok])
        rows.append(
            {
                "feature": c,
                "mean_abs_diff": float(d.mean()) if d.size else None,
                "share_differ": float(((d > 1e-6).sum() + (~ok & ~both_missing).sum()) / len(x)),
                "ref_scale": float(np.nanstd(x)) if ok.any() else None,
            }
        )
    return pl.DataFrame(rows).sort("share_differ", descending=True)
