"""Coach page: one game read like a coach would (D34).

Order: how the game went (summary and curve), the turning points with what the model reacted to,
suggestions on this hero (D35), how this game compares with winning Crusader players, then method
details folded away. Suggestions that hold across heroes live on the Habits page.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from dotawise.appdata import get_bench, get_model, get_tables
from dotawise.coaching import (
    curve_facts,
    game_story,
    game_vs_winners,
    plain,
    suggestions,
    this_game_notes,
    why_it_moved,
)
from dotawise.config import MY_ACCOUNT_ID
from dotawise.explain import MIN_DRIVER_PTS
from dotawise.moments import key_moments, my_team_curve
from dotawise.normalize import constants
from dotawise.patch import model_warning
from dotawise.pipeline import score_and_explain
from dotawise.progress import load_reviews, review_summary, save_review
from dotawise.ui import HABITS_PAGE, show_suggestions


def game_list(t: dict[str, pl.DataFrame]) -> pl.DataFrame:
    hero = constants()["hero_dname"]
    me = (
        t["players"]
        .filter(pl.col("steam_id") == MY_ACCOUNT_ID)
        .select("match_id", "slot", "hero_id", "won", "is_radiant")
    )
    g = (
        t["matches"]
        .filter(pl.col("is_mine"))
        .join(me, on="match_id")
        .sort("start_time", descending=True)
        .head(30)
    )
    return g.with_columns(
        pl.col("hero_id")
        .map_elements(lambda h: hero.get(h, str(h)), return_dtype=pl.String)
        .alias("hero"),
    )


def label(r: dict) -> str:
    when = datetime.fromtimestamp(r["start_time"], UTC).strftime("%d %b %H:%M")
    res = "Win" if r["won"] else "Loss"
    return f"{when} · {r['hero']} · {res} · {r['duration_s'] // 60} min"


model, meta = get_model()
t = get_tables()
if model is None:
    st.title("Coach")
    st.warning("No trained model yet. Run `uv run python scripts/train_winprob.py`.")
    st.stop()
assert meta is not None  # saved with every model

games = game_list(t)
if games.height == 0:
    st.title("Coach")
    st.info(
        "No games of yours in the tables yet. Run `scripts/sync_me.py` then "
        "`scripts/build_tables.py`."
    )
    st.stop()

rows = games.to_dicts()
choice = st.sidebar.radio(
    "Your recent games", range(len(rows)), format_func=lambda i: label(rows[i]), key="game"
)
g = rows[choice]
mid = g["match_id"]
won = bool(g["won"])
end_min = int(g["duration_s"] // 60)

bench, mine = get_bench()
mrow = mine.filter(pl.col("match_id") == mid)
role = None if mrow.height == 0 else mrow["role_group"][0]
role_note = ""
if role is not None:
    role_note = f" · {role}" + (" (position estimated)" if mrow["pos_estimated"][0] else "")

# ---------------------------------------------------------------- header
st.title(f"{g['hero']} · {'Win' if won else 'Loss'}")
when = datetime.fromtimestamp(g["start_time"], UTC).strftime("%d %b %Y, %H:%M")
st.caption(f"{when} UTC · {end_min} min{role_note}")
if (warn := model_warning(meta)) is not None:
    st.warning(warn)
if g.get("source") == "opendota":
    st.caption("Data from OpenDota (STRATZ hasn't parsed this game yet); values are converted.")

minutes, p_rad, shap_rows = score_and_explain(t, model, mid)
p_my = my_team_curve(p_rad, bool(g["is_radiant"]))
ev = t["events"].filter(pl.col("match_id") == mid)
pl_ = t["players"].filter(pl.col("match_id") == mid)
ae = t.get("aegis_minute")
ae = ae.filter(pl.col("match_id") == mid) if ae is not None else None
moments = key_moments(
    p_my, ev, pl_, my_slot=g["slot"], aegis=ae, shap=shap_rows, features=model.features
)
facts = curve_facts(np.asarray(minutes), p_my)
story = game_story(facts, moments, won, end_min)

# ---------------------------------------------------------------- how the game went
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
        x=minutes,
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

# ---------------------------------------------------------------- turning points
st.subheader("Turning points", icon=":material/timeline:", anchor=False)
st.caption(
    "The minutes where your team's win chance moved most (numbered on the chart). Any of the "
    "ten players can move it, so these show where the game turned, not who was at fault."
)
if not moments:
    st.info("No single minute swung the game: it moved gradually.", icon=":material/info:")
reviews = load_reviews()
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
                done = reviews.filter((pl.col("match_id") == mid) & (pl.col("minute") == km.minute))
                verdict = None if done.height == 0 else bool(done["useful"][0])
                pick = st.segmented_control(
                    "Was this moment useful?",
                    ["Useful", "Not useful"],
                    default=None if verdict is None else ("Useful" if verdict else "Not useful"),
                    key=f"r{mid}_{km.minute}",
                )
                drv = [(gname, v) for gname, v in km.drivers if abs(v) >= MIN_DRIVER_PTS]
                if drv:
                    with st.popover(
                        "Full breakdown", icon=":material/bar_chart:", key=f"p{mid}_{km.minute}"
                    ):
                        st.markdown(
                            "  \n".join(
                                f"{':green' if v > 0 else ':red'}[**{v:+.0f}**] "
                                f"{plain(gname)[0].upper() + plain(gname)[1:]}"
                                for gname, v in drv
                            )
                        )
                        st.caption(
                            "Win-chance points per group of model inputs (exact SHAP values; "
                            "they add up to the swing). This explains the model, not a player."
                        )
            if pick is not None and (verdict is None or (pick == "Useful") != verdict):
                save_review(mid, km.minute, pick == "Useful")
                st.rerun()
rs = review_summary()
if rs["moments"]:
    st.caption(
        f"Your review so far: {rs['useful']} of {rs['moments']} turning points marked useful "
        f"({rs['hit_rate']:.0%}) across {rs['games']} games."
    )

# ---------------------------------------------------------------- focus and comparison
st.subheader(f"Your focus on {g['hero']} for the next games", icon=":material/flag:", anchor=False)
if role is None:
    st.info("No habit comparison for this game: the position couldn't be worked out.")
else:
    hid = int(g["hero_id"])
    gaps = bench.gaps(mine, role, hid)
    st.caption(
        f"From all your games on {g['hero']} as {role}, against winning Crusader {role} players "
        "on the same hero. Habits that hold across all your heroes are on the Habits page."
    )
    item = gaps.filter(pl.col("metric") == "key_item_min")["label"]
    item_label = {"key_item_min": item[0]} if item.len() else None
    show_suggestions(
        suggestions(gaps, role, g["hero"]),
        f"on {g['hero']}",
        this_game_notes(mrow, role, item_label),
    )
    st.page_link(HABITS_PAGE, label="Habits across all your heroes", icon=":material/checklist:")

    st.subheader("This game against winning Crusader players", anchor=False)
    vs = game_vs_winners(
        mrow, role, {"key_item_min": f"{item[0]} finished"} if item.len() else None
    )
    st.caption(
        f"Winning Crusader {role} players on {g['hero']} (or in the role, when there are too few "
        'on this hero). "About average" means within half the usual spread among those players.'
    )
    st.table(
        vs,
        hide_index=True,
        alt=f"This game's {role} measures next to the winning Crusader average",
    )

    with st.expander(f"Your averages on {g['hero']}, with uncertainty", icon=":material/tune:"):
        n_hero = mine.filter((pl.col("hero_id") == hid) & (pl.col("role_group") == role))[
            "match_id"
        ].n_unique()
        st.caption(
            f"{n_hero} game{'s' * (n_hero != 1)} on {g['hero']} as {role} this patch. With few "
            "games your numbers are pulled towards the winners' average (and towards your habits "
            "on other heroes in this role), so a gap only shows once your games support it."
        )
        show = gaps.filter(pl.col("est").is_not_null()).select(
            (
                pl.col("label").str.slice(0, 1).str.to_uppercase() + pl.col("label").str.slice(1)
            ).alias("Measure"),
            pl.col("my_raw").round(1).alias("Your average"),
            pl.col("est").round(1).alias("Estimate"),
            pl.format("{} to {}", pl.col("lo").round(1), pl.col("hi").round(1)).alias("90% range"),
            pl.col("peer").round(1).alias("Winning Crusader avg"),
            (100 * pl.col("p_behind")).round(0).cast(pl.Int64).alias("Chance you're behind (%)"),
        )
        st.dataframe(
            show,
            hide_index=True,
            width="stretch",
            alt=f"Shrunk estimates of your {role} measures on {g['hero']} with 90% ranges",
        )

# ---------------------------------------------------------------- method
with st.expander("How this page works", icon=":material/help:"):
    n = meta["n_matches"]
    st.markdown(
        "**Win chance.** A LightGBM model estimates your team's chance of winning at each "
        f"minute. It was trained on {n['train']:,} earlier 7.42 matches (Herald–Archon), "
        f"early-stopped on {n['val']:,} and tested on the {n['test']:,} most recent; your games "
        "are never used for training. At each minute it sees only what has happened so far: "
        "networth and XP leads and their trend, kills, buildings, heroes currently dead, big "
        "items, Roshan and Aegis, and the draft."
    )
    st.markdown(
        "**Turning points.** Up to three of the biggest one-minute swings: 5 points or more, or "
        "15 or more in the first 10 minutes, when small skirmishes move the curve without "
        "deciding much."
    )
    st.markdown(
        "**What the model reacted to.** Each swing is split exactly across groups of model "
        "inputs (SHAP values). It explains the model's estimate, not any player's decisions."
    )
    st.markdown(
        "**Focus and comparison.** Measured against winning Crusader players on the same hero "
        "and position this patch. Your averages are shrunk towards theirs until your games "
        "show a clear difference, so one unusual game doesn't set your focus."
    )
    t20 = meta["test"]["lightgbm"].get("20", {})
    if "log_loss" in t20:
        st.caption(
            f"Test at minute 20: log loss {t20['log_loss']['value']:.3f}, "
            f"AUC {t20['auc']['value']:.3f}. More on the Model report page."
        )
