"""Coach page: one game read like a coach would (D34).

Order: how the game went (summary and curve), the turning points with what the model reacted to,
suggestions on this hero (D35), how this game compares with winning Crusader players, the ward map
(D43), then method details folded away. Suggestions that hold across heroes live on the Habits page.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import streamlit as st

from dotawise.appdata import get_bench, get_effects, get_model, get_tables
from dotawise.coaching import (
    curve_facts,
    game_story,
    game_vs_winners,
    suggestions,
    this_game_notes,
)
from dotawise.config import MY_ACCOUNT_ID
from dotawise.moments import key_moments, my_team_curve
from dotawise.normalize import constants
from dotawise.patch import model_warning
from dotawise.pipeline import score_and_explain
from dotawise.public import rank_span, trained_medals
from dotawise.ui import (
    HABITS_PAGE,
    show_game,
    show_suggestions,
    show_turning_points,
    show_ward_map,
)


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

# ---------------------------------------------------------------- the game and its turning points
show_game(minutes, p_my, moments, facts, story)
show_turning_points(moments, review_match=mid)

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
        suggestions(gaps, role, g["hero"], effects=get_effects()),
        f"on {g['hero']}",
        this_game_notes(mrow, role, item_label, effects=get_effects()),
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

# ---------------------------------------------------------------- wards (D43)
show_ward_map(
    bench,
    ev.filter(pl.col("slot") == g["slot"]),
    bool(g["is_radiant"]),
    int(mrow["pos"][0]) if mrow.height and mrow["pos"][0] is not None else None,
    "Crusader",
    int(g["duration_s"]),
    key="coach_wards",
)

# ---------------------------------------------------------------- method
with st.expander("How this page works", icon=":material/help:"):
    n = meta["n_matches"]
    st.markdown(
        "**Win chance.** A LightGBM model estimates your team's chance of winning at each "
        f"minute. It was trained on {n['train']:,} earlier 7.42 matches "
        f"({rank_span(trained_medals(meta))}), "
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
    st.markdown(
        "**Ward map.** Wards of winning Crusader players in the same position and on the same "
        "side, counted on small squares of the map, separately for observers and sentries and "
        "for before 10:00, 10:00 to 20:00 and after 20:00. The busiest squares are the fewest "
        "that together hold half of those wards."
    )
    t20 = meta["test"]["lightgbm"].get("20", {})
    if "log_loss" in t20:
        st.caption(
            f"Test at minute 20: log loss {t20['log_loss']['value']:.3f}, "
            f"AUC {t20['auc']['value']:.3f}. More on the Model report page."
        )
