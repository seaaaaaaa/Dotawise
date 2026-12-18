"""Analyse a match: any visitor's game, read from OpenDota (D38, D40, D42, D45).

The same reading as the Coach page for one game (story, curve, turning points, this game against
winning players at the match's rank), without review buttons. For an account, "Habits across
games" pools the visitor's parsed games like the Habits page (D48). A visitor
finds the game from their account's recent games or pastes a match id. Nothing about the visitor
is stored: only OpenDota's public match data, in the client's cache; account lookups stay in
memory.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import requests
import streamlit as st

from dotawise.appdata import (
    account_habits,
    get_effects,
    get_model,
    get_opendota,
    get_rank_bench,
    get_schema,
)
from dotawise.coaching import curve_facts, game_story, game_vs_winners, this_game_notes
from dotawise.moments import key_moments, my_team_curve
from dotawise.patch import model_warning
from dotawise.pipeline import score_and_explain
from dotawise.public import (
    AUTO_PARSE,
    FAILED,
    MEDALS,
    MIN_HABIT_GAMES,
    PARSE_CHECK_S,
    PARSES_PER_SESSION,
    PARSING,
    READY,
    average_medal,
    average_medal_number,
    habit_picks,
    is_parsed,
    is_steam_custom_url,
    match_tables,
    match_warnings,
    parse_account,
    parse_candidates,
    parse_match_id,
    players_of,
    rank_span,
    recent_games,
    trained_medals,
)
from dotawise.ui import show_account_habits, show_game, show_turning_points, show_ward_map

st.title("Analyse a match")
st.caption(
    "Pick one of your recent games, or paste a match ID, to see how the game turned and how your "
    "game compares with winning players at the same rank. Match data comes from OpenDota. Works "
    "best for recent All Pick games on patch 7.42."
)

model, meta = get_model()
if model is None or meta is None:
    st.warning("No trained model is available.")
    st.stop()

BY_ACCOUNT, BY_MATCH = "Your account", "Match ID or link"
ONE_GAME, HABITS = "One game", "Habits across games"
by = st.segmented_control(
    "Find a game by", [BY_ACCOUNT, BY_MATCH], default=BY_ACCOUNT, required=True, key="by",
    bind="query-params",
)  # fmt: skip
od = get_opendota()
my_slot: int | None = None  # known when the game was picked from an account

# ---------------------------------------------------------------- find the game
if by == BY_ACCOUNT:
    acct_text = st.text_input(
        "Steam friend ID or profile link",
        key="account",
        bind="query-params",
        placeholder="For example 123456789, or an OpenDota, STRATZ, Dotabuff or Steam profile link",
        icon=":material/person_search:",
        help="Your friend ID is on your Dota 2 profile page in the game, and in the address of "
        "your OpenDota, STRATZ or Dotabuff profile.",
    )
    if not acct_text:
        st.stop()
    account = parse_account(acct_text)
    if account is None:
        if is_steam_custom_url(acct_text):
            st.error(
                "Steam links with a custom name can't be looked up here. Use your friend ID "
                "(on your Dota 2 profile page) or your OpenDota, STRATZ or Dotabuff profile link."
            )
        else:
            st.error("That doesn't look like a Steam friend ID or profile link.")
        st.stop()
    try:
        with st.spinner("Fetching your recent All Pick games from OpenDota…"):
            rows = od.recent_matches(account)
    except requests.RequestException:
        st.error("OpenDota isn't answering right now. Try again in a minute.")
        st.stop()
    ids = [int(r["match_id"]) for r in rows]
    games = recent_games(rows, od.known_parsed(), od.asked(ids), od.failed(ids))
    if AUTO_PARSE and od.queue_parses(parse_candidates(games)):  # D45
        games = recent_games(rows, od.known_parsed(), od.asked(ids), od.failed(ids))
    if games.is_empty():
        try:
            status = od.account_status(account)
        except requests.RequestException:
            status = "no_games"
        if status == "unknown":
            st.error(f"OpenDota doesn't know account {account}. Check the ID.")
        elif status == "private":
            st.info(
                "This profile doesn't share its match data. In Dota 2, open Settings → Options → "
                'Social and turn on "Expose Public Match Data", then play a game. Or switch to '
                '"Match ID or link" and paste a match.',
                title="Match history is hidden",
                icon=":material/visibility_off:",
            )
        else:
            st.info(
                "OpenDota has no All Pick games for this account. The model is built for All "
                'Pick; to try another mode, switch to "Match ID or link" and paste a match.'
            )
        st.stop()
    waiting = games.filter(pl.col("status") == PARSING)["match_id"].to_list()
    if waiting:
        acct: int = account

        @st.fragment(run_every=PARSE_CHECK_S)
        def watch_parses() -> None:
            """Re-read the list (shared by every visitor of this account, at most every
            PARSE_CHECK_S) and redraw the page once one of the waiting games is parsed."""
            try:
                fresh = od.recent_matches(acct, max_age=PARSE_CHECK_S)
            except requests.RequestException:
                fresh = []
            done = {int(r["match_id"]) for r in fresh if r.get("version") is not None}
            if done & set(waiting) or not od.asked(waiting):
                st.rerun()
            n = len(waiting)
            st.caption(
                f":material/hourglass_top: Asked OpenDota to parse {n} of these games. Parsing "
                "usually takes a few minutes; this list updates by itself."
            )

        watch_parses()
    view = st.segmented_control(
        "Show", [ONE_GAME, HABITS], default=ONE_GAME, required=True, key="view",
        bind="query-params",
    )  # fmt: skip
    if view == HABITS:  # D48: habits across the account's parsed games
        picks = habit_picks(games)
        n_wait = int(games.filter(pl.col("fits") & (pl.col("status") == PARSING)).height)
        st.subheader("Habits across your recent games", icon=":material/checklist:", anchor=False)
        if len(picks) < MIN_HABIT_GAMES:
            have = f"{len(picks)} {'is' if len(picks) == 1 else 'are'} parsed so far"
            more = (
                f", and {n_wait} {'is' if n_wait == 1 else 'are'} being parsed."
                if n_wait
                else ". Select older games under One game to ask OpenDota to parse them."
            )
            st.info(
                f"Habits need at least {MIN_HABIT_GAMES} parsed All Pick games of 15+ minutes; "
                f"{have}{more}",
                icon=":material/hourglass_top:",
            )
            st.stop()
        with st.spinner(f"Reading your {len(picks)} parsed games from OpenDota…"):
            hab_rows, hab_medal, n_read = account_habits(tuple(picks))
        if n_read < MIN_HABIT_GAMES or hab_rows.is_empty():
            st.info("OpenDota didn't return enough of these games just now. Try again shortly.")
            st.stop()
        show_account_habits(
            hab_rows, get_rank_bench(hab_medal), get_effects(), n_read, n_wait, key=f"hab_{account}"
        )
        st.stop()
    picked = st.dataframe(
        games,
        key=f"games_{account}",
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        column_order=["played", "hero", "result", "minutes", "lobby", "kda", "status"],
        column_config={
            "played": st.column_config.DatetimeColumn("Played (UTC)", format="D MMM, HH:mm"),
            "hero": "Hero",
            "result": "Result",
            "minutes": st.column_config.NumberColumn("Minutes"),
            "lobby": "Lobby",
            "kda": "K/D/A",
            "status": st.column_config.TextColumn(
                "OpenDota data",
                help=f"{READY}: ready to analyse. {PARSING}: OpenDota is reading the replay, "
                f"usually a few minutes. {FAILED}: asked, but OpenDota didn't parse it, usually "
                "because the replay is gone. Not parsed: select it to ask for a parse.",
            ),
        },
        alt=f"This account's {games.height} most recent All Pick games, newest first",
    )  # fmt: skip
    sel = picked.selection.rows
    if not sel:
        st.caption(
            "Your most recent All Pick games, the mode the model learned from. Select one to "
            "analyse it."
        )
        st.stop()
    row = games.row(sel[0], named=True)
    mid, my_slot = int(row["match_id"]), int(row["slot"])
else:
    text = st.text_input(
        "Match ID or link",
        key="match",
        bind="query-params",
        placeholder="For example 9101296315, or an OpenDota, STRATZ or Dotabuff match link",
        icon=":material/search:",
    )
    if not text:
        st.stop()
    parsed_id = parse_match_id(text)
    if parsed_id is None:
        st.error("That doesn't look like a match ID. Match IDs are 9 to 11 digits.")
        st.stop()
    mid = parsed_id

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
    in_progress = bool(od.asked([mid]))
    if in_progress:
        st.info(
            "OpenDota has been asked to parse this match and is reading the replay, which "
            "usually takes a few minutes."
            + (" Your games list above updates by itself when it's done." if my_slot is not None
               else " Check again in a few minutes."),
            title="OpenDota is parsing this match",
            icon=":material/hourglass_top:",
        )  # fmt: skip
    else:
        st.info(
            "OpenDota has the result but not the minute-by-minute data this page needs. It parses "
            "a match when someone asks, which takes a few minutes. Only recent matches can be "
            "parsed, while the replay is still available.",
            title="This match hasn't been parsed yet",
            icon=":material/hourglass_top:",
        )
    asked: set[int] = st.session_state.setdefault("parse_asked", set())
    with st.container(horizontal=True):
        ask = st.button(
            "Ask OpenDota to parse it",
            icon=":material/send:",
            type="primary",
            disabled=in_progress or mid in asked or len(asked) >= PARSES_PER_SESSION,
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
if my_slot is not None:  # picked from the account's games: we know which player is theirs
    found = next((p for p in players if p.slot == my_slot), None)
    if found is None:
        st.error("Couldn't find this account's player in the match data.")
        st.stop()
    me = found
else:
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
medal = average_medal(raw)  # name, for the caption
st.caption(
    f"Match {mid} · {when} UTC · {end_min} min"
    + (f" · average rank {medal}" if medal else "")
    + " · data from OpenDota"
)
for w in match_warnings(raw, trained_medals(meta)):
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
medal_n = average_medal_number(raw)
bench = get_rank_bench(medal_n)
peer = MEDALS[bench.medal - 1]
rows = bench.match_players(t, mid).filter(pl.col("slot") == me.slot)
role = rows["role_group"][0] if rows.height else None
st.subheader(
    f"This game against winning {peer} players", icon=":material/compare_arrows:", anchor=False
)
if role is None:
    st.info("No comparison for this game: the position couldn't be worked out.")
else:
    item = bench.item_label(me.hero_id, rows.filter(pl.col("metric") == "key_item_min"))
    if medal_n is None:
        why = " This match shows no ranks, so it is compared with Crusader."
    elif bench.medal != medal_n:
        why = (
            f" This match's average rank is {MEDALS[medal_n - 1]}; there are too few such games "
            f"for a comparison, so it uses {peer}, the nearest rank with enough."
        )
    else:
        why = f" {peer} is this match's average rank."
    st.caption(
        f"Position estimated from lanes and farm: {role}. Compared with {peer} {role} players "
        f"who won on {me.hero} this patch (or in the role, when there are too few on this hero). "
        '"About average" means within half the usual spread among those players.' + why
    )
    notes = this_game_notes(rows, role, {"key_item_min": item}, effects=get_effects())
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
            f"Nothing was a full spread or more below the winning {peer} average. Smaller gaps "
            'are marked "Below average" in the table.',
            title="No big gaps in this game",
            icon=":material/check_circle:",
        )
    st.table(
        game_vs_winners(rows, role, {"key_item_min": f"{item} finished"}),
        hide_index=True,
        alt=f"This game's {role} measures next to the winning {peer} average",
    )

# ---------------------------------------------------------------- wards (D43)
show_ward_map(
    bench,
    t["events"].filter(pl.col("slot") == me.slot),
    me.is_radiant,
    int(rows["pos"][0]) if rows.height and rows["pos"][0] is not None else None,
    peer,
    int(raw.get("duration", 0)),
    key="analyse_wards",
)

# ---------------------------------------------------------------- method
with st.expander("How this page works", icon=":material/help:"):
    n = meta["n_matches"]
    st.markdown(
        "**Win chance.** A LightGBM model estimates each team's chance of winning at every "
        f"minute. It was trained on {n['train']:,} patch 7.42 matches from "
        f"{rank_span(trained_medals(meta))} and "
        f"tested on the {n['test']:,} most recent. At each minute it sees only what has happened "
        "so far: networth and XP leads and their trend, kills, buildings, heroes currently dead, "
        "big items, Roshan and the draft."
    )
    st.markdown(
        "**OpenDota data.** The model was trained on another data source. Scored on the same "
        "149 test matches read from OpenDota, the earlier Herald–Archon model's accuracy was "
        "unchanged (within 0.003 log loss at every minute; details on the Model report page). "
        "OpenDota doesn't record inventories or exact level-up times, so the Aegis is not "
        "tracked and level 6 is worked out from XP."
    )
    st.markdown(
        "**Comparison with winning players.** Each measure is set against players who won on "
        "the same hero and position this patch, at the match's average rank: Guardian to "
        "Immortal, from about 800 (Guardian) to 7,000 (Archon) games each; Herald games use "
        "Guardian, the nearest rank with enough. Legend to Immortal games were collected for "
        "this from OpenDota's public match list. A match counts as Immortal when at least half "
        "of its ranked players are Immortal."
    )
    st.markdown(
        "**Ward map.** Wards are counted on small squares of the map from the winning players "
        "at the same rank, in the same position and on the same side, separately for observers "
        "and sentries and for before 10:00, 10:00 to 20:00 and after 20:00. The busiest squares "
        "are the fewest that together hold half of those wards. Only totals are kept, never "
        "single matches; the map itself is a sketch of lanes, river and bases."
    )
    st.markdown(
        "**Turning points and what the model reacted to.** Up to three of the biggest one-minute "
        "swings, each split exactly across groups of model inputs (SHAP values). They explain "
        "the model's estimate, not any player's decisions."
    )
    st.markdown(
        "**Privacy.** Only hero names are shown, never player names. An account lookup lists "
        "only that account's own recent games, from OpenDota's public data; it is kept in memory "
        "for ten minutes and never saved. Analysed matches are cached from OpenDota's public "
        "match data."
    )
