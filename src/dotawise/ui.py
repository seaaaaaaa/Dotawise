"""Streamlit pieces shared by the Coach and Habits pages."""

from __future__ import annotations

import streamlit as st

from .coaching import FOCUS_P, WATCH_P, Focus

HABITS_PAGE = "views/habits.py"  # path relative to app.py, for st.page_link


def show_suggestions(
    s: dict[str, list[Focus]], scope: str, this_game: list[Focus] | None = None
) -> None:
    """Focus / from this game / worth watching / keep doing (coaching.suggestions and
    coaching.this_game_notes). `scope` names whose games
    they come from, e.g. "on Lion" or "across your support games"."""
    if not s["focus"] and not s["watch"]:
        st.success(
            f"No measure {scope} is behind the winning Crusader average with "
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
                st.markdown(f"**{f.title}.** {f.target}")
    if s["keep"]:
        with st.container(border=True):
            st.markdown(":material/thumb_up: **Keep doing**")
            st.caption(f"Clearly ahead of the winners' average ({FOCUS_P:.0%}+ likely).")
            for f in s["keep"]:
                st.markdown(f"**{f.title}.** {f.target}")
