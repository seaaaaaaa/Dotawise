"""Post-match summary for one of my games: result, key moments, the biggest benchmark gap.

Used by the post-match job (data/reports/<match_id>.md and the optional Discord message) and
kept in plain text so it reads well anywhere. Wording follows DEFINITIONS.md: key moments,
never mistakes.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from .benchmarks import Benchmarks, biggest_gap, describe_gap
from .config import MY_ACCOUNT_ID
from .explain import describe_drivers
from .moments import key_moments, my_team_curve
from .normalize import constants
from .pipeline import score_and_explain


def summary(
    t: dict[str, pl.DataFrame],
    model: Any,
    bench: Benchmarks,
    match_id: int,
    mine: pl.DataFrame | None = None,
    steam_id: int = MY_ACCOUNT_ID,
) -> str:
    hero_name = constants()["hero_dname"]
    me = t["players"].filter((pl.col("match_id") == match_id) & (pl.col("steam_id") == steam_id))
    m = t["matches"].filter(pl.col("match_id") == match_id).row(0, named=True)
    r = me.row(0, named=True)
    hero = hero_name.get(r["hero_id"], str(r["hero_id"]))
    lines = [f"**{hero} — {'Win' if r['won'] else 'Loss'}** ({m['duration_s'] // 60} min)"]

    _, p_rad, shap_rows = score_and_explain(t, model, match_id)
    p = my_team_curve(p_rad, bool(r["is_radiant"]))
    ae = t.get("aegis_minute")
    ae = ae.filter(pl.col("match_id") == match_id) if ae is not None else None
    km = key_moments(
        p,
        t["events"].filter(pl.col("match_id") == match_id),
        t["players"].filter(pl.col("match_id") == match_id),
        my_slot=r["slot"],
        aegis=ae,
        shap=shap_rows,
        features=model.features,
    )
    lines.append("")
    lines.append("Key moments (where the game turned, not who caused it):")
    if not km:
        lines.append("- No single-minute swing big enough to count (the game moved gradually).")
    for i, k in enumerate(km, 1):
        lines.append(f"{i}. {k.headline()}")
        lines += [f"   - {n}" for n in k.notes[:3]]
        if why := describe_drivers(k.drivers):
            lines.append(f"   - What moved the model: {why}.")

    mine = mine if mine is not None else bench.my_games(t, steam_id)
    row = mine.filter(pl.col("match_id") == match_id)
    if row.height and row["role_group"][0]:
        role = row["role_group"][0]
        gap = biggest_gap(bench.gaps(mine, role, int(r["hero_id"])))
        n = mine.filter((pl.col("hero_id") == r["hero_id"]) & (pl.col("role_group") == role))[
            "match_id"
        ].n_unique()
        lines.append("")
        lines.append(f"Benchmark ({role}, {n} game{'s' * (n != 1)} on {hero} this patch):")
        lines.append(
            "- " + describe_gap(gap, role, hero)
            if gap
            else "- No clear gap against winning Crusader players yet."
        )
        if bool(row["pos_estimated"][0]):
            lines.append("  (position estimated from lane and last hits)")
    return "\n".join(lines)
