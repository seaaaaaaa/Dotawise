"""Analyse a match: any visitor's game, read from OpenDota (D38).

The same reading as the Coach page for one game (story, curve, turning points, this game against
winning Crusader players), without habits across games or review buttons. Nothing about the
visitor is stored: only OpenDota's public match data, in the client's cache.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import requests
import streamlit as st

from dotawise.appdata import get_model, get_opendota, get_peer_bench, get_schema
from dotawise.coaching import curve_facts, game_story, game_vs_winners, this_game_notes
from dotawise.moments import key_moments, my_team_curve
from dotawise.patch import model_warning
from dotawise.pipeline import score_and_explain
from dotawise.public import (
    PARSES_PER_SESSION,
    average_medal,
    is_parsed,
    match_tables,
    match_warnings,
    parse_match_id,
    players_of,
)
from dotawise.ui import show_game, show_turning_points

st.title("Analyse a match")
st.caption(
    "Paste a Dota 2 match ID or link to see how the game turned and how one player's game "
    "compares with winning Crusader players. Match data comes from OpenDota. Works best for "
    "recent All Pick games on patch 7.42, Herald to Archon."
)

model, meta = get_model()
if model is None or meta is None:
    st.warning("No trained model is available.")
    st.stop()

text = st.text_input(
    "Match ID or link",
    key="match",
    bind="query-params",
    placeholder="For example 9101296315, or an OpenDota, STRATZ or Dotabuff match link",
    icon=":material/search:",
)
if not text:
    st.stop()
mid = parse_match_id(text)
if mid is None:
    st.error("That doesn't look like a match ID. Match IDs are 9 to 11 digits.")
    st.stop()

od = get_opendota()
fresh = st.session_state.pop("fresh", False)
try:
    with st.spinner("Fetching the match from OpenDota…"):
        raw = od.match(mid, fresh=fresh)
except requests.HTTPError as e:
    code = e.response.status_code if e.response is not None else None
    if code == 404:
        st.error(f"OpenDota has no match {mid}. Check the ID.")
    else:
        st.error("OpenDota isn't answering right now. Try again in a minute.")
    st.stop()
except requests.RequestException:
    st.error("Couldn't reach OpenDota. Try again in a minute.")
    st.stop()
if not raw or not raw.get("players"):
    st.error(f"OpenDota has no details for match {mid}.")
    st.stop()

# ---------------------------------------------------------------- not parsed yet
if not is_parsed(raw):
    st.info(
        "OpenDota has the result but not the minute-by-minute data this page needs. It parses a "
        "match when someone asks, which takes a few minutes. Only recent matches can be parsed, "
        "while the replay is still available.",
        title="This match hasn't been parsed yet",
        icon=":material/hourglass_top:",
    )
    asked: set[int] = st.session_state.setdefault("parse_asked", set())
    with st.container(horizontal=True):
        ask = st.button(
            "Ask OpenDota to parse it",
            icon=":material/send:",
            type="primary",
            disabled=mid in asked or len(asked) >= PARSES_PER_SESSION,
        )
        again = st.button("Check again", icon=":material/refresh:")
    if ask:
        try:
            with st.spinner("Asking OpenDota…"):
                res = od.request_parse(mid)
        except requests.RequestException:
            res = "error"
        if res in ("requested", "already"):
            asked.add(mid)
            st.success("Asked. Check again in a few minutes.", icon=":material/schedule:")
        elif res == "busy":
            st.warning("This demo has used its parse requests for the hour. Try again later.")
        else:
            st.error("OpenDota didn't accept the request. Try again in a minute.")
    if again:
        st.session_state["fresh"] = True
        st.rerun()
    if len(asked) >= PARSES_PER_SESSION and mid not in asked:
        st.caption(f"Up to {PARSES_PER_SESSION} parse requests per visit.")
    st.stop()

# ---------------------------------------------------------------- choose a player
t = match_tables(raw, get_schema())
players = players_of(t)
by_label = {p.label: p for p in players}
choice = st.selectbox(
    "Whose game?",
    list(by_label),
    index=None,
    key="hero",
    bind="query-params",
    placeholder="Choose a hero",
    help="The page reads the game from this player's side.",
)
if choice is None or choice not in by_label:
    st.caption("Choose the hero you played to see the game from your side.")
    st.stop()
me = by_label[choice]
won = bool(raw.get("radiant_win")) == me.is_radiant
end_min = int(raw.get("duration", 0) // 60)

# ---------------------------------------------------------------- header
st.header(f"{me.hero} · {'Win' if won else 'Loss'}", anchor=False)
when = datetime.fromtimestamp(int(raw.get("start_time", 0)), UTC).strftime("%d %b %Y, %H:%M")
medal = average_medal(raw)
st.caption(
    f"Match {mid} · {when} UTC · {end_min} min"
    + (f" · average rank {medal}" if medal else "")
    + " · data from OpenDota"
)
for w in match_warnings(raw):
    st.warning(w, icon=":material/warning:")
if (warn := model_warning(meta)) is not None:
    st.warning(warn)

minutes, p_rad, shap_rows = score_and_explain(t, model, mid)
p_my = my_team_curve(p_rad, me.is_radiant)
moments = key_moments(
    p_my, t["events"], t["players"], my_slot=me.slot, shap=shap_rows, features=model.features
)
facts = curve_facts(np.asarray(minutes), p_my)
story = game_story(facts, moments, won, end_min)
show_game(minutes, p_my, moments, facts, story)
show_turning_points(moments)

# ---------------------------------------------------------------- against winning players
bench = get_peer_bench()
rows = bench.match_players(t, mid).filter(pl.col("slot") == me.slot)
role = rows["role_group"][0] if rows.height else None
st.subheader(
    "This game against winning Crusader players", icon=":material/compare_arrows:", anchor=False
)
if role is None:
    st.info("No comparison for this game: the position couldn't be worked out.")
else:
    item = bench.item_label(me.hero_id, rows.filter(pl.col("metric") == "key_item_min"))
    st.caption(
        f"Position estimated from lanes and farm: {role}. Compared with Crusader {role} players "
        f"who won on {me.hero} this patch (or in the role, when there are too few on this hero). "
        '"About average" means within half the usual spread among those players.'
        + ("" if medal in (None, "Crusader") else f" This match's average rank is {medal}.")
    )
    notes = this_game_notes(rows, role, {"key_item_min": item})
    if notes:
        with st.container(border=True):
            st.markdown(":material/sports_esports: **Notes for the next game**")
            st.caption(
                "Clearly below the winners' average in this game (by a full spread or more). "
                "One game is noisy: a note to try next time, not a verdict."
            )
            for f in notes:
                st.markdown(f"**{f.title}.** {f.target}")
    else:
        st.success(
            "Nothing was a full spread or more below the winning Crusader average. Smaller gaps "
            'are marked "Below average" in the table.',
            title="No big gaps in this game",
            icon=":material/check_circle:",
        )
    st.table(
        game_vs_winners(rows, role, {"key_item_min": f"{item} finished"}),
        hide_index=True,
        alt=f"This game's {role} measures next to the winning Crusader average",
    )

# ---------------------------------------------------------------- method
with st.expander("How this page works", icon=":material/help:"):
    n = meta["n_matches"]
    st.markdown(
        "**Win chance.** A LightGBM model estimates each team's chance of winning at every "
        f"minute. It was trained on {n['train']:,} patch 7.42 matches from Herald to Archon and "
        f"tested on the {n['test']:,} most recent. At each minute it sees only what has happened "
        "so far: networth and XP leads and their trend, kills, buildings, heroes currently dead, "
        "big items, Roshan and the draft."
    )
    st.markdown(
        "**OpenDota data.** The model was trained on another data source. Scored on the same "
        "149 test matches read from OpenDota, its accuracy was unchanged (within 0.003 log loss "
        "at every minute; details on the Model report page). OpenDota doesn't record inventories "
        "or exact level-up times, so the Aegis is not tracked and level 6 is worked out from XP."
    )
    st.markdown(
        "**Turning points and what the model reacted to.** Up to three of the biggest one-minute "
        "swings, each split exactly across groups of model inputs (SHAP values). They explain "
        "the model's estimate, not any player's decisions."
    )
    st.markdown(
        "**Privacy.** Only hero names are shown. Nothing you enter is stored, apart from a "
        "cache of OpenDota's public match data."
    )
