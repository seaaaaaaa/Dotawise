"""Streamlit pieces shared by the Coach, Habits and Analyse pages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from .coaching import (
    FOCUS_P,
    MAX_SUGGESTIONS,
    MIN_GAIN_PTS,
    WATCH_P,
    CurveFacts,
    Focus,
    by_gain,
    plain,
    suggestions,
    why_it_moved,
)
from .explain import MIN_DRIVER_PTS
from .moments import KeyMoment
from .progress import load_reviews, review_summary, save_review
from .public import MEDALS
from .wards import (
    KINDS,
    PHASE_START_S,
    PHASES,
    clock,
    phase_words,
    ward_map_figure,
    ward_sentence,
    ward_view,
    wards_word,
)

if TYPE_CHECKING:
    from .benchmarks import Benchmarks

HABITS_PAGE = "views/habits.py"  # path relative to app.py, for st.page_link


def show_suggestions(
    s: dict[str, list[Focus]],
    scope: str,
    this_game: list[Focus] | None = None,
    peer: str = "Crusader",
) -> None:
    """Focus / from this game / worth watching / keep doing (coaching.suggestions and
    coaching.this_game_notes). `scope` names whose games
    they come from, e.g. "on Lion" or "across your support games"."""
    if not s["focus"] and not s["watch"]:
        st.success(
            f"No measure {scope} is behind the winning {peer} average with "
            f"{WATCH_P:.0%} confidence. The estimates firm up as you play more games.",
            title="No clear gap right now",
            icon=":material/check_circle:",
        )
    for f in s["focus"]:
        st.info(f"{f.target}\n\n{f.evidence}", title=f.title, icon=":material/flag:")
    habit_titles = {f.title for f in s["focus"] + s["watch"]}
    this_game = [f for f in this_game or [] if f.title not in habit_titles]  # already advised
    if this_game:
        with st.container(border=True):
            st.markdown(":material/sports_esports: **From this game**")
            st.caption(
                "Clearly below the winners' average in this game alone (by a full spread or "
                "more). One game is noisy: a note for the next game, not a habit."
            )
            for f in this_game:
                st.markdown(f"**{f.title}.** {f.target}")
    if s["watch"]:
        with st.container(border=True):
            st.markdown(":material/visibility: **Worth watching**")
            st.caption(
                f"Probably behind ({WATCH_P:.0%}–{FOCUS_P:.0%} likely), but not sure enough to "
                "be a focus yet. Worth keeping an eye on."
            )
            for f in s["watch"]:
                worth = (
                    f" Gap worth about {f.gain:+.1f} points of win chance in similar games."
                    if f.gain is not None and f.gain >= MIN_GAIN_PTS
                    else ""
                )
                st.markdown(f"**{f.title}.** {f.target}{worth}")
    if s["keep"]:
        with st.container(border=True):
            st.markdown(":material/thumb_up: **Keep doing**")
            st.caption(f"Clearly ahead of the winners' average ({FOCUS_P:.0%}+ likely).")
            for f in s["keep"]:
                st.markdown(f"**{f.title}.** {f.target}")


def show_game(
    minutes: Sequence[int] | np.ndarray,
    p_my: np.ndarray,
    moments: list[KeyMoment],
    facts: CurveFacts,
    story: list[str],
) -> None:
    """How the game went: the story, four numbers and the win-chance curve with turning points."""
    with st.container(border=True):
        st.subheader("How the game went", icon=":material/summarize:", anchor=False)
        st.markdown("\n".join(f"- {s}" for s in story))

    with st.grid(4):
        st.metric(
            "Win chance at 10:00",
            "—" if facts.at_10 is None else f"{facts.at_10:.0%}",
            border=True,
            help="Your team's chance of winning at 10:00, as estimated from the game state.",
        )
        st.metric(f"Lowest · {facts.low_min}:00", f"{facts.low:.0%}", border=True)
        st.metric(f"Highest · {facts.high_min}:00", f"{facts.high:.0%}", border=True)
        st.metric(
            "Decided from",
            "Whole game" if facts.settled is None else f"{facts.settled}:00",
            border=True,
            help="The last minute the win chance crossed 50%; it stayed on one side afterwards.",
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(minutes),
            y=p_my * 100,
            mode="lines",
            name="Your team's win chance",
            line={"width": 3},
            hovertemplate="%{x}:00 — %{y:.0f}%<extra></extra>",
        )
    )
    fig.add_hline(y=50, line_dash="dot", line_color="gray", annotation_text="even")
    for i, km in enumerate(moments, 1):
        fig.add_trace(
            go.Scatter(
                x=[km.minute],
                y=[km.p_after * 100],
                mode="markers+text",
                text=[str(i)],
                textposition="top center",
                marker={"size": 14, "color": "#d62728" if km.delta < 0 else "#2ca02c"},
                name=f"Turning point {i}",
                hovertext=km.headline(),
                hoverinfo="text",
                showlegend=False,
            )
        )
    fig.update_layout(
        yaxis={"range": [0, 100], "title": "Your team's win chance (%)"},
        xaxis={"title": "Minute"},
        height=360,
        margin={"t": 10, "b": 40},
    )
    st.plotly_chart(fig, width="stretch", alt="Win chance by minute. " + " ".join(story[:3]))


def show_turning_points(moments: list[KeyMoment], review_match: int | None = None) -> None:
    """One card per turning point. With `review_match`, each card has the "Was this moment
    useful?" review (the owner's Coach page only; never on the public page)."""
    st.subheader("Turning points", icon=":material/timeline:", anchor=False)
    st.caption(
        "The minutes where your team's win chance moved most (numbered on the chart). Any of the "
        "ten players can move it, so these show where the game turned, not who was at fault."
    )
    if not moments:
        st.info("No single minute swung the game: it moved gradually.", icon=":material/info:")
    reviews = load_reviews() if review_match is not None else None
    for i, km in enumerate(moments, 1):
        pts = km.delta * 100
        with st.container(border=True):
            left, right = st.columns([1, 3], gap="medium")
            left.metric(
                f"#{i} · {km.minute}:00",
                f"{km.p_after:.0%}",
                delta=f"{pts:+.0f} pts",
                help="Your team's win chance after this minute, and how much it moved in it.",
            )
            with right:
                verb = "rose" if pts > 0 else "fell"
                st.markdown(f"**Win chance {verb} from {km.p_before:.0%} to {km.p_after:.0%}.**")
                if km.notes:
                    st.markdown("\n".join(f"- {n}" for n in km.notes))
                else:
                    st.caption("No fights, buildings, Roshan or big items in this minute.")
                why = why_it_moved(km.drivers, pts)
                if why:
                    st.markdown(f"**What the model reacted to:** {why}")
                with st.container(horizontal=True, vertical_alignment="bottom"):
                    pick, verdict = None, None
                    if reviews is not None:
                        done = reviews.filter(
                            (pl.col("match_id") == review_match) & (pl.col("minute") == km.minute)
                        )
                        verdict = None if done.height == 0 else bool(done["useful"][0])
                        pick = st.segmented_control(
                            "Was this moment useful?",
                            ["Useful", "Not useful"],
                            default=None
                            if verdict is None
                            else ("Useful" if verdict else "Not useful"),
                            key=f"r{review_match}_{km.minute}",
                        )
                    _breakdown(km, key=f"p{review_match}_{km.minute}")
                changed = pick is not None and (verdict is None or (pick == "Useful") != verdict)
                if review_match is not None and changed:
                    save_review(review_match, km.minute, pick == "Useful")
                    st.rerun()
    if review_match is not None:
        rs = review_summary()
        if rs["moments"]:
            st.caption(
                f"Your review so far: {rs['useful']} of {rs['moments']} turning points marked "
                f"useful ({rs['hit_rate']:.0%}) across {rs['games']} games."
            )


def _breakdown(km: KeyMoment, key: str) -> None:
    drv = [(g, v) for g, v in km.drivers if abs(v) >= MIN_DRIVER_PTS]
    if not drv:
        return
    with st.popover("Full breakdown", icon=":material/bar_chart:", key=key):
        st.markdown(
            "  \n".join(
                f"{':green' if v > 0 else ':red'}[**{v:+.0f}**] {_cap(plain(g))}" for g, v in drv
            )
        )
        st.caption(
            "Win-chance points per group of model inputs (exact SHAP values; they add up to the "
            "swing). This explains the model, not a player."
        )


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def show_ward_map(
    bench: Benchmarks,
    events: pl.DataFrame,
    is_radiant: bool,
    pos: int | None,
    peer: str,
    end_s: int,
    key: str,
) -> None:
    """Ward map (D43): winners' spots at `peer` rank on the player's side, the player's wards on
    top. `events` are this player's events in this match."""
    st.subheader("Ward map", icon=":material/visibility:", anchor=False)
    if bench.ward_spots.height == 0:
        st.info("No ward spots for this comparison yet.", icon=":material/info:")
        return
    with st.container(horizontal=True):
        kind = st.segmented_control(
            "Ward", list(KINDS), format_func=lambda k: KINDS[k], default="obs", required=True,
            key=f"{key}_kind",
        )  # fmt: skip
        phase = st.segmented_control(
            "When", [0, 1, 2], format_func=lambda i: PHASES[i], default=0, required=True,
            key=f"{key}_phase",
        )  # fmt: skip
    start = PHASE_START_S[phase]
    if start is not None and end_s <= start:
        st.caption(f"This game ended at {clock(end_s)}, before this stage.")
    v = ward_view(bench.ward_spots, bench.ward_games, events, is_radiant, pos, kind, phase)
    name = wards_word(kind)
    who = (
        f"winning {peer} position {pos} players"
        if not v.all_positions and pos is not None
        else f"winning {peer} players"
    )
    st.markdown(ward_sentence(v, kind, phase, peer, pos))
    st.plotly_chart(
        ward_map_figure(v, kind, is_radiant),
        width="stretch",
        config={"displayModeBar": False},
        alt=f"Map of where {who} put their {name} {phase_words(phase)}, with your "
        f"{v.n_mine} {wards_word(kind, v.n_mine)}: {v.n_busy} in their busiest spots.",
    )
    pos_note = (
        " There are too few in your position, so every position on your side is used."
        if v.all_positions and pos is not None
        else ""
    )
    st.caption(
        f"Shading: where {who} put their {name} {phase_words(phase)} on your side, from "
        f"{v.winner_wards:,} wards; darker means more. The dotted line circles their busiest "
        f"squares, which together hold half of those wards. Filled marks are your {name} inside "
        "it, open marks are outside. Hover a mark for its time. Lanes, river and bases are drawn "
        "approximately." + pos_note
    )


def habits_table(gaps: pl.DataFrame, peer: str) -> pl.DataFrame:
    """Every measure of one role with its uncertainty (Habits page and public habits)."""
    return gaps.filter(pl.col("est").is_not_null()).select(
        (pl.col("label").str.slice(0, 1).str.to_uppercase() + pl.col("label").str.slice(1)).alias(
            "Measure"
        ),
        pl.col("n_games").alias("Games"),
        pl.col("my_raw").round(1).alias("Your average"),
        pl.col("est").round(1).alias("Estimate"),
        pl.format("{} to {}", pl.col("lo").round(1), pl.col("hi").round(1)).alias("90% range"),
        pl.col("peer").round(1).alias(f"Winning {peer} avg"),
        (100 * pl.col("p_behind")).round(0).cast(pl.Int64).alias("Chance you're behind (%)"),
    )


def show_account_habits(
    rows: pl.DataFrame,
    bench: Benchmarks,
    effects: dict,
    n_games: int,
    n_waiting: int,
    key: str,
) -> None:
    """Habits across a visitor's parsed games (public page, D48): per role, practice goals from
    the shrunk estimates, ordered by estimated win-chance gain, and every measure in a table."""
    peer = MEDALS[bench.medal - 1]
    per_role = (
        rows.drop_nulls("role_group")
        .unique("match_id")
        .group_by("role_group")
        .agg(
            pl.len().alias("games"),
            (100 * pl.col("won").cast(pl.Float64).mean()).alias("win_rate"),
            pl.col("hero_id").n_unique().alias("heroes"),
        )
        .sort("games", "role_group", descending=[True, False])
    )
    if per_role.height == 0:
        st.info("No position could be worked out in these games, so there is nothing to compare.")
        return
    stats = {r["role_group"]: r for r in per_role.iter_rows(named=True)}
    roles = list(stats)
    st.caption(
        f"From {n_games} parsed games of yours, each compared with winning {peer} players on the "
        "hero and position you played, then pooled per role. Estimates are pulled toward the "
        "winners' average until your games show a clear difference, so a few games give "
        "cautious results."
        + (f" {n_waiting} more of your games will count once they're parsed." if n_waiting else "")
    )
    gaps_by_role = {r: bench.gaps(rows, r, None) for r in roles}

    st.markdown(":material/flag: **Top focus across your roles**")
    top = [
        (f, r)
        for r in roles
        for f in suggestions(gaps_by_role[r], r, k=MAX_SUGGESTIONS, effects=effects, peer=peer)[
            "focus"
        ]
    ]
    order = by_gain([f for f, _ in top])[:MAX_SUGGESTIONS]
    role_of = {id(f): r for f, r in top}
    if not order:
        st.success(
            f"No habit is behind the winning {peer} average with {FOCUS_P:.0%} confidence in any "
            "role. See each role below for what's worth watching.",
            title="No clear gap right now",
            icon=":material/check_circle:",
        )
    for f in order:
        st.info(f"{f.target}\n\n{f.evidence}", title=f"{f.title} ({role_of[id(f)]})",
                icon=":material/flag:")  # fmt: skip

    st.markdown(":material/groups: **By role**")
    role = st.segmented_control(
        "Role",
        roles,
        default=roles[0],
        required=True,
        format_func=lambda r: f"{r.capitalize()} · {stats[r]['games']} games",
        key=f"{key}_role",
    )
    s = stats[role]
    with st.grid(3):
        st.metric("Games", s["games"], border=True)
        st.metric("Win rate", f"{s['win_rate']:.0f}%", border=True)
        st.metric("Heroes played", s["heroes"], border=True)
    gaps = gaps_by_role[role]
    show_suggestions(
        suggestions(gaps, role, effects=effects, peer=peer),
        f"across your {role} games",
        peer=peer,
    )
    with st.expander(f"All {role} measures, with uncertainty", icon=":material/tune:"):
        st.dataframe(
            habits_table(gaps, peer),
            hide_index=True,
            width="stretch",
            alt=f"Your {role} habits across your recent games next to the winning {peer} average",
        )
