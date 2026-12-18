"""Habits page: suggestions that hold across heroes (D35).

Uses the role-level benchmark estimates (Benchmarks.gaps with hero_id=None): every game in a role,
each compared with winning Crusader players on the hero and position played, then pooled. The
Coach page keeps the hero-specific suggestions for each game.
"""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from dotawise.appdata import get_bench, get_effects
from dotawise.benchmarks import rank_gaps
from dotawise.coaching import (
    FOCUS_P,
    MAX_SUGGESTIONS,
    by_gain,
    contradicted,
    focus_from_gap,
    suggestions,
)
from dotawise.progress import top_habit_gaps, weekly
from dotawise.ui import show_suggestions

st.title("Habits")
st.caption(
    "Suggestions that hold across heroes: all your games in a role, each compared with winning "
    "Crusader players on the hero and position you played. Suggestions for one hero are on the "
    "Coach page for each game."
)

bench, mine = get_bench()
per_role = (
    mine.drop_nulls("role_group")
    .unique("match_id")
    .group_by("role_group")
    .agg(
        pl.len().alias("games"),
        (100 * pl.col("won").cast(pl.Float64).mean()).alias("win_rate"),
        pl.col("hero_id").n_unique().alias("heroes"),
    )
    .sort("games", descending=True)
)
if per_role.height == 0:
    st.info("No games of yours with a known position yet.")
    st.stop()
stats = {r["role_group"]: r for r in per_role.iter_rows(named=True)}
roles = list(stats)
gaps = {role: bench.gaps(mine, role, None) for role in roles}
effects = get_effects()

# ---------------------------------------------------------------- top focus across roles
st.subheader("Top focus across your roles", icon=":material/flag:", anchor=False)
top = pl.concat(
    [rank_gaps(g, FOCUS_P).with_columns(pl.lit(r).alias("role")) for r, g in gaps.items()],
    how="diagonal_relaxed",
)
if top.height == 0:
    st.success(
        f"No habit is behind the winning Crusader average with {FOCUS_P:.0%} confidence in any "
        "role. See each role below for what's worth watching.",
        title="No clear gap right now",
        icon=":material/check_circle:",
    )
else:
    goals = [
        (focus_from_gap(r, r["role"], effects=effects), r["role"])
        for r in top.sort("_worse", descending=True).to_dicts()
        if not contradicted(r, r["role"], effects)
    ]
    order = by_gain([f for f, _ in goals])
    role_of = {id(f): role for f, role in goals}
    for f in order[:MAX_SUGGESTIONS]:
        st.info(
            f"{f.target}\n\n{f.evidence}",
            title=f"{f.title} ({role_of[id(f)]})",
            icon=":material/flag:",
        )

# ---------------------------------------------------------------- one role in detail
st.subheader("By role", icon=":material/groups:", anchor=False)
role = st.segmented_control(
    "Role",
    roles,
    default=roles[0],
    required=True,
    format_func=lambda r: f"{r.capitalize()} · {stats[r]['games']} games",
    key="habit_role",
)
s = stats[role]
with st.grid(3):
    st.metric("Games this patch", s["games"], border=True)
    st.metric("Win rate", f"{s['win_rate']:.0f}%", border=True)
    st.metric("Heroes played", s["heroes"], border=True)

show_suggestions(suggestions(gaps[role], role, effects=effects), f"across your {role} games")

with st.expander(f"All {role} measures, with uncertainty", icon=":material/tune:"):
    st.caption(
        "Your averages are pulled towards the winners' average until your games show a clear "
        "difference, so a gap only shows once your games support it."
    )
    show = (
        gaps[role]
        .filter(pl.col("est").is_not_null())
        .select(
            (
                pl.col("label").str.slice(0, 1).str.to_uppercase() + pl.col("label").str.slice(1)
            ).alias("Measure"),
            pl.col("n_games").alias("Games"),
            pl.col("my_raw").round(1).alias("Your average"),
            pl.col("est").round(1).alias("Estimate"),
            pl.format("{} to {}", pl.col("lo").round(1), pl.col("hi").round(1)).alias("90% range"),
            pl.col("peer").round(1).alias("Winning Crusader avg"),
            (100 * pl.col("p_behind")).round(0).cast(pl.Int64).alias("Chance you're behind (%)"),
        )
    )
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        alt=f"Your {role} habits across heroes next to the winning Crusader average",
    )

# ---------------------------------------------------------------- weekly trend
st.subheader("Weekly trend", icon=":material/show_chart:", anchor=False)
habits = top_habit_gaps(bench, mine)
wk = weekly(mine, habits)
if wk.height == 0:
    st.caption("Not enough games yet for a weekly trend.")
else:
    fig = go.Figure()
    for c in [c for c in wk.columns if ": " in c]:
        fig.add_trace(go.Scatter(x=wk["week"], y=wk[c], mode="lines+markers", name=c))
    fig.add_hline(y=0, line_dash="dot", line_color="gray", annotation_text="winning Crusader avg")
    fig.add_trace(
        go.Bar(x=wk["week"], y=wk["win_rate"], name="Win rate (%)", yaxis="y2", opacity=0.25)
    )
    fig.update_layout(
        yaxis={"title": "Habit score (0 = winners' avg, up = better)", "range": [-3, 3]},
        yaxis2={"title": "Win rate (%)", "overlaying": "y", "side": "right", "range": [0, 100]},
        height=360,
        margin={"t": 20, "b": 40},
        legend={"orientation": "h"},
    )
    st.plotly_chart(
        fig,
        width="stretch",
        alt="Weekly scores for your three biggest support and offlane habit gaps, with win rate",
    )
    st.caption(
        "Your three biggest support/offlane habit gaps, week by week, in units of the spread "
        "among winning Crusader players on the same hero and position. This tracks habits; it "
        "doesn't show that changing them caused any change in results. Games per week: "
        + ", ".join(f"{r['week']:%d %b} {r['games']}" for r in wk.iter_rows(named=True))
        + "."
    )
