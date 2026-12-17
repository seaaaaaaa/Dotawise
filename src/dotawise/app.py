"""Dotawise — post-match coach.   uv run streamlit run src/dotawise/app.py"""

from __future__ import annotations

from datetime import UTC, datetime

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from dotawise.config import MY_ACCOUNT_ID
from dotawise.moments import key_moments, my_team_curve
from dotawise.normalize import constants
from dotawise.pipeline import latest_model_dir, load_tables, score_matches
from dotawise.winprob import load

st.set_page_config(page_title="Dotawise", layout="wide")


@st.cache_resource
def get_model():
    d = latest_model_dir()
    if d is None:
        return None, None
    import json

    return load(d), json.loads((d / "meta.json").read_text())


@st.cache_data
def get_tables() -> dict[str, pl.DataFrame]:
    return load_tables()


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
st.title("Dotawise")
if model is None:
    st.warning("No trained model yet. Run `uv run python scripts/train_winprob.py`.")
    st.stop()

games = game_list(t)
if games.height == 0:
    st.info(
        "No games of yours in the tables yet. Run `scripts/sync_me.py` then "
        "`scripts/build_tables.py`."
    )
    st.stop()

rows = games.to_dicts()
choice = st.sidebar.radio(
    "Your recent games", range(len(rows)), format_func=lambda i: label(rows[i])
)
g = rows[choice]
mid = g["match_id"]

scored = score_matches(t, model, [mid]).sort("minute")
p_my = my_team_curve(scored["p_radiant"].to_numpy(), bool(g["is_radiant"]))
minutes = scored["minute"].to_numpy()
ev = t["events"].filter(pl.col("match_id") == mid)
pl_ = t["players"].filter(pl.col("match_id") == mid)
moments = key_moments(p_my, ev, pl_, my_slot=g["slot"])

st.subheader(f"{g['hero']} — {'Win' if g['won'] else 'Loss'} ({g['duration_s'] // 60} min)")
if g.get("source") == "opendota":
    st.caption("Data from OpenDota (STRATZ hasn't parsed this game yet); values are converted.")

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
fig.add_hline(y=50, line_dash="dot", line_color="gray")
for i, km in enumerate(moments, 1):
    fig.add_trace(
        go.Scatter(
            x=[km.minute],
            y=[km.p_after * 100],
            mode="markers+text",
            text=[str(i)],
            textposition="top center",
            marker={"size": 14, "color": "#d62728" if km.delta < 0 else "#2ca02c"},
            name=f"Key moment {i}",
            hovertext=km.headline(),
            hoverinfo="text",
            showlegend=False,
        )
    )
fig.update_layout(
    yaxis={"range": [0, 100], "title": "Win chance (%)"},
    xaxis={"title": "Minute"},
    height=420,
    margin={"t": 20, "b": 40},
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("#### Key moments")
st.caption(
    "Up to three of the biggest swings in win chance (5 points or more in a minute). They show "
    "where the game turned, not who caused it — any of the ten players can move the curve."
)
if not moments:
    st.info("No swing of 5 points or more in a single minute: the game moved gradually.")
cols = st.columns(max(1, len(moments)))
for i, (col, km) in enumerate(zip(cols, moments, strict=False), 1):
    with col:
        st.markdown(f"**{i}. {km.headline()}**")
        for n in km.notes:
            st.markdown(f"- {n}")

with st.expander("About the model"):
    n = meta["n_matches"]
    st.write(
        f"LightGBM trained on {n['train']:,} earlier 7.42 matches (Herald–Archon), early-stopped "
        f"on {n['val']:,}, tested on the {n['test']:,} most recent. Your games are never used "
        "for training."
    )
    t20 = meta["test"]["lightgbm"].get("20", {})
    if "log_loss" in t20:
        st.write(
            f"Test at minute 20: log loss {t20['log_loss']['value']:.3f}, "
            f"AUC {t20['auc']['value']:.3f}."
        )
