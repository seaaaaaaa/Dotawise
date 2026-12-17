"""Coach page: my games, win-chance curve, key moments, benchmarks, weekly habits."""

from __future__ import annotations

from datetime import UTC, datetime

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from dotawise.benchmarks import Benchmarks, biggest_gap, describe_gap
from dotawise.config import MY_ACCOUNT_ID, TABLES_DIR
from dotawise.explain import MIN_DRIVER_PTS
from dotawise.moments import key_moments, my_team_curve
from dotawise.normalize import constants
from dotawise.patch import model_warning
from dotawise.pipeline import latest_model_dir, load_tables, score_and_explain
from dotawise.progress import load_reviews, review_summary, save_review, top_habit_gaps, weekly
from dotawise.winprob import load


@st.cache_resource
def get_model(name: str | None):
    """Cached per model directory name, so a retrain (new LATEST) is picked up on refresh."""
    d = latest_model_dir()
    if d is None or name is None:
        return None, None
    import json

    return load(d), json.loads((d / "meta.json").read_text())


@st.cache_data
def get_tables(stamp: float) -> dict[str, pl.DataFrame]:
    """Cached per tables modification time, so a rebuild is picked up on refresh."""
    return load_tables()


@st.cache_resource
def get_bench(stamp: float) -> tuple[Benchmarks, pl.DataFrame]:
    t = get_tables(stamp)
    b = Benchmarks().fit(t)
    return b, b.my_games(t, MY_ACCOUNT_ID)


def _model_name() -> str | None:
    d = latest_model_dir()
    return d.name if d else None


def _tables_stamp() -> float:
    f = TABLES_DIR / "matches.parquet"
    return f.stat().st_mtime if f.exists() else 0.0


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


model, meta = get_model(_model_name())
t = get_tables(_tables_stamp())
st.title("Dotawise")
if (warn := model_warning(meta)) is not None:
    st.warning(warn)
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

minutes, p_rad, shap_rows = score_and_explain(t, model, mid)
p_my = my_team_curve(p_rad, bool(g["is_radiant"]))
ev = t["events"].filter(pl.col("match_id") == mid)
pl_ = t["players"].filter(pl.col("match_id") == mid)
ae = t.get("aegis_minute")
ae = ae.filter(pl.col("match_id") == mid) if ae is not None else None
moments = key_moments(
    p_my, ev, pl_, my_slot=g["slot"], aegis=ae, shap=shap_rows, features=model.features
)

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
st.plotly_chart(fig, width="stretch")

st.markdown("#### Key moments")
st.caption(
    "Up to three of the biggest swings in win chance in a single minute: 5 points or more, or 15 "
    "or more in the first 10 minutes, when small skirmishes move the curve without deciding much. "
    "They show where the game turned, not who caused it — any of the ten players can move it. "
    "Under each, the swing is split by what the model reacted to (exact SHAP values that add "
    "up to the swing): an explanation of the model, not a verdict on any player."
)
if not moments:
    st.info("No single-minute swing big enough to count: the game moved gradually.")
reviews = load_reviews()
cols = st.columns(max(1, len(moments)))
for i, (col, km) in enumerate(zip(cols, moments, strict=False), 1):
    with col:
        st.markdown(f"**{i}. {km.headline()}**")
        for n in km.notes:
            st.markdown(f"- {n}")
        drv = [(gname, v) for gname, v in km.drivers if abs(v) >= MIN_DRIVER_PTS][:4]
        if drv:
            st.caption("What moved the model (SHAP, win-chance points):")
            st.markdown(
                "  \n".join(
                    f"{':green' if v > 0 else ':red'}[**{v:+.0f}**] {gname}" for gname, v in drv
                )
            )
        done = reviews.filter((pl.col("match_id") == mid) & (pl.col("minute") == km.minute))
        verdict = None if done.height == 0 else bool(done["useful"][0])
        pick = st.segmented_control(
            "Was this moment useful?",
            ["Useful", "Not useful"],
            default=None if verdict is None else ("Useful" if verdict else "Not useful"),
            key=f"r{mid}_{km.minute}",
        )
        if pick is not None and (verdict is None or (pick == "Useful") != verdict):
            save_review(mid, km.minute, pick == "Useful")
            st.rerun()
rs = review_summary()
if rs["moments"]:
    st.caption(
        f"Your review so far: {rs['useful']} of {rs['moments']} key moments marked useful "
        f"({rs['hit_rate']:.0%}) across {rs['games']} games. Target: 20 games."
    )

# ---------------------------------------------------------------- benchmarks
bench, mine = get_bench(_tables_stamp())
hero_name = constants()["hero_dname"]
mrow = mine.filter(pl.col("match_id") == mid)
st.markdown("#### Compared with winning Crusader players")
if mrow.height == 0 or mrow["role_group"][0] is None:
    st.info("No benchmark for this game (position unknown).")
else:
    role = mrow["role_group"][0]
    hid = int(g["hero_id"])
    n_hero = mine.filter((pl.col("hero_id") == hid) & (pl.col("role_group") == role))[
        "match_id"
    ].n_unique()
    gaps = bench.gaps(mine, role, hid)
    top = biggest_gap(gaps)
    st.caption(
        f"{g['hero']} as {role}{' (position estimated)' if mrow['pos_estimated'][0] else ''}: "
        f"{n_hero} game{'s' * (n_hero != 1)} this patch. With few games your numbers are pulled "
        "towards the winners' average (and towards your habits on other heroes in this role), "
        "so a gap only shows once your games support it."
    )
    if top:
        st.markdown(f"**Biggest gap:** {describe_gap(top, role, g['hero'])}")
    else:
        st.markdown(
            "**No clear gap yet** — nothing is behind the winners' average with 80% confidence."
        )
    show = gaps.filter(pl.col("est").is_not_null()).select(
        (pl.col("label").str.slice(0, 1).str.to_uppercase() + pl.col("label").str.slice(1)).alias(
            "Measure"
        ),
        pl.col("my_raw").round(1).alias("Your average"),
        pl.col("est").round(1).alias("Estimate"),
        pl.format("{} to {}", pl.col("lo").round(1), pl.col("hi").round(1)).alias("90% range"),
        pl.col("peer").round(1).alias("Winning Crusader avg"),
        (100 * pl.col("p_behind")).round(0).cast(pl.Int64).alias("Chance you're behind (%)"),
    )
    st.dataframe(show, hide_index=True, width="stretch")

# ---------------------------------------------------------------- weekly progress
st.markdown("#### Weekly habits")
habits = top_habit_gaps(bench, mine)
wk = weekly(mine, habits)
if wk.height:
    fig2 = go.Figure()
    for c in [c for c in wk.columns if ": " in c]:
        fig2.add_trace(go.Scatter(x=wk["week"], y=wk[c], mode="lines+markers", name=c))
    fig2.add_hline(y=0, line_dash="dot", line_color="gray", annotation_text="winning Crusader avg")
    fig2.add_trace(
        go.Bar(x=wk["week"], y=wk["win_rate"], name="Win rate (%)", yaxis="y2", opacity=0.25)
    )
    fig2.update_layout(
        yaxis={"title": "Habit score (0 = winners' avg, up = better)", "range": [-3, 3]},
        yaxis2={"title": "Win rate (%)", "overlaying": "y", "side": "right", "range": [0, 100]},
        height=360,
        margin={"t": 20, "b": 40},
        legend={"orientation": "h"},
    )
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        "Your three biggest support/offlane habit gaps, week by week, in units of the spread "
        "among winning Crusader players on the same hero and position. This tracks habits; it "
        "doesn't show that changing them caused any change in results. Games per week: "
        + ", ".join(f"{r['week']:%d %b} {r['games']}" for r in wk.iter_rows(named=True))
        + "."
    )

with st.expander("About the model"):
    n = meta["n_matches"]
    st.write(
        f"LightGBM trained on {n['train']:,} earlier 7.42 matches (Herald–Archon), early-stopped "
        f"on {n['val']:,}, tested on the {n['test']:,} most recent. Your games are never used "
        "for training."
    )
    fs = meta.get("feature_set")
    if fs in ("full", "pairs", "buildings", "v3_norank", "v3", "v5"):
        st.write(
            "At each minute it sees only what has happened so far: networth and XP leads and "
            "their recent trend, kills, towers and barracks lost, heroes currently dead, the "
            "richest heroes on each side, heroes with their ultimate (level 6), big items "
            "finished, and draft strength "
            "(hero win rates and how they scale into long games, learned from training matches)."
            + (
                " It also weighs hero pairings: allies that do better together, and heroes that "
                "beat specific opponents, beyond what their own win rates predict."
                if fs == "pairs"
                else ""
            )
            + (
                " It also tracks the biggest lead each side has had, how much networth is "
                "currently dead, and who carries Cheese, Divine Rapier or Gem."
                if fs == "v5"
                else ""
            )
        )
    t20 = meta["test"]["lightgbm"].get("20", {})
    if "log_loss" in t20:
        st.write(
            f"Test at minute 20: log loss {t20['log_loss']['value']:.3f}, "
            f"AUC {t20['auc']['value']:.3f}."
        )
