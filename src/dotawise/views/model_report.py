"""Model report: the evidence behind the win-probability model, in one page."""

from __future__ import annotations

import json

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from dotawise.appdata import get_effects_table
from dotawise.config import DATA_DIR
from dotawise.explain import reliance_by_minute
from dotawise.impact import STEP_WORDS
from dotawise.pipeline import latest_model_dir, model_frame, test_block
from dotawise.winprob import load

BUCKETS = ("5", "10", "20", "30", "40")

# Test log-loss effect of each idea (negative = better), from DECISIONS.md.
EXPERIMENTS = [
    ("Draft strength (shrunk hero win rates, late scaling, out-of-fold)", "≈ −0.010", "kept", "D18"),  # noqa: E501
    ("Extra-randomized trees", "−0.0023 alone; −0.0042 with v5 features", "kept", "D22"),
    ("Lead trajectory (biggest lead so far, 1/10-min change)", "−0.0017 [−0.0029, −0.0005]", "kept", "D22"),  # noqa: E501
    ("Building types instead of one count", "≈ 0 (kept for correctness)", "kept", "D20"),
    ("Cheese / Rapier / Gem, dead-hero networth", "≈ 0", "kept", "D22"),
    ("Hero one-hot", "no gain", "rejected", "D15"),
    ("Hero synergy / counter pairs", "no signal (AUC 0.49 / 0.51)", "rejected", "D19"),
    ("Sample weighting", "worse", "rejected", "D18"),
    ("Match rank as a feature", "no effect", "rejected", "D20"),
    ("Draft stats from the latest patch only", "+0.002 to +0.004 on validation", "rejected", "D20"),
    ("Hyperparameter search (17 trials)", "no gain over defaults", "rejected", "D20"),
    ("Roshan / Aegis features", "|Δ| ≤ 0.0004", "rejected", "D21"),
    ("Draft win rate given game length so far", "+0.0012 to +0.0029", "rejected", "D22"),
    ("Monotone constraints off", "+0.0027 on validation", "rejected", "D22"),
    ("5-seed bagging, blending with logistic regression", "≈ 0", "rejected", "D22"),
    ("More data (2.6k → 10.5k training matches)", "AUC change ≤ 0.005", "learning curve", "D20"),
    ("TabPFN v2 foundation model, alone or blended", "−0.002 to +0.006, none significant better", "benchmark only", "D29"),  # noqa: E501
    ("TabPFN tuned: stacking on LightGBM, recalibration, 16 prompts, top-20 features", "best on validation; on test −0.001 to +0.007, none better", "rejected", "D30"),  # noqa: E501
    ("Train on every rank, Herald to Immortal (28k matches)", "Divine −0.007 at min 5; Herald–Archon no significant change", "kept", "D46"),  # noqa: E501
    ("Lobby rank as an input, every-rank model", "≈ 0 at every rank", "rejected", "D46"),
    ("Rank-aware recalibration fitted on validation", "+0.002 to +0.005 (worse)", "rejected", "D46"),  # noqa: E501
]  # fmt: skip


def paired_new_minus_current(res: dict) -> dict:
    """Every-rank model minus Herald–Archon model, from rank_model.json deltas."""
    d = res["deltas"]
    if "all_ranks_minus_current" in d:
        return d["all_ranks_minus_current"]
    return d.get("rank_input_minus_current", {})


@st.cache_resource
def get(name: str):
    d = latest_model_dir()
    return load(d), json.loads((d / "meta.json").read_text())


@st.cache_data
def reliance(name: str) -> pl.DataFrame:
    saved = DATA_DIR / "reports" / f"reliance_{name}.parquet"  # scripts/export_public.py (D38)
    if saved.exists():
        return pl.read_parquet(saved)
    model, meta = get(name)
    t, ids = test_block(meta)
    return reliance_by_minute(model, model_frame(t, model, ids))


d = latest_model_dir()
if d is None:
    st.warning("No trained model yet.")
    st.stop()
model, meta = get(d.name)
te = meta["test"]
st.title("Model report")
n = meta["n_matches"]
st.caption(
    f"Model `{d.name}` · features `{meta.get('feature_set')}` · trained on {n['train']:,} matches, "
    f"early-stopped on {n['val']:,}, tested on the {n['test']:,} most recent (time split). "
    "My own games are never used for training. Intervals are 95% bootstrap over matches."
)

st.markdown("#### Accuracy on the held-out test block")
sz = (te.get("stratz_winrates") or {}).get("stratz", {})
# Paired difference, ours minus STRATZ (D36): from the training run when it saved one, else
# from scripts/stratz_paired.py for this model.
sd = ((te.get("stratz_winrates") or {}).get("lgbm_minus_stratz") or {}).get("log_loss", {})
sp_file = DATA_DIR / "reports" / "stratz_paired.json"
if not sd and sp_file.exists():
    sp = json.loads(sp_file.read_text())
    if sp.get("model") == d.name:
        sd = sp["lgbm_minus_stratz"]["log_loss"]
rows = []
for b in BUCKETS:
    r, bl, dl = te["lightgbm"][b], te["baseline"][b], te["lgbm_minus_baseline_logloss"][b]
    rows.append(
        {
            "Minute": int(b),
            "Log loss": f"{r['log_loss']['value']:.3f} [{r['log_loss']['ci'][0]:.3f}, "
            f"{r['log_loss']['ci'][1]:.3f}]",
            "AUC": round(r["auc"]["value"], 3),
            "Brier": round(r["brier"]["value"], 3),
            "Calibration error": round(r["ece"]["value"], 3),
            "vs logistic baseline": f"{dl['delta']:+.3f} [{dl['ci'][0]:+.3f}, {dl['ci'][1]:+.3f}]",
            "vs STRATZ's curve": f"{sd[b]['delta']:+.3f} [{sd[b]['ci'][0]:+.3f}, "
            f"{sd[b]['ci'][1]:+.3f}]"
            if b in sd
            else "",
        }
    )
st.dataframe(pl.DataFrame(rows), hide_index=True, width="stretch")
if sd:
    n_sz = sz.get("5", {}).get("n")
    st.caption(
        'The two "vs" columns are paired log-loss differences, ours minus the other model, with '
        "95% intervals; negative means ours is better. STRATZ's own win-rate curve is published "
        f"for {n_sz:,} of the test matches, so that column uses those matches only."
        if n_sz
        else 'The two "vs" columns are paired log-loss differences, ours minus the other '
        "model, with 95% intervals; negative means ours is better."
    )
mine = meta.get("mine", {}).get("lightgbm", {})
if mine:
    st.caption(
        f"My {meta['mine']['n_matches']} held-out games, log loss by minute: "
        + ", ".join(f"{b}: {mine[b]['log_loss']['value']:.2f}" for b in BUCKETS if b in mine)
        + "."
    )

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Calibration")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dot", "color": "gray"},
                   name="perfect", hoverinfo="skip")
    )  # fmt: skip
    for b in ("10", "20", "40"):
        rel = te["reliability_lightgbm"][b]
        fig.add_trace(
            go.Scatter(
                x=[r["mean_pred"] for r in rel],
                y=[r["frac_pos"] for r in rel],
                mode="lines+markers",
                name=f"minute {b}",
            )
        )
    fig.update_layout(
        xaxis={"title": "Predicted Radiant win chance", "range": [0, 1]},
        yaxis={"title": "Observed Radiant win rate", "range": [0, 1]},
        height=380,
        margin={"t": 10, "b": 40},
        legend={"orientation": "h", "y": 1.12},
    )
    st.plotly_chart(fig, width="stretch")
with c2:
    st.markdown("#### What the model relies on, by minute")
    rl = reliance(d.name)
    order = rl.group_by("group").agg(pl.col("share").mean()).sort("share", descending=True)
    fig2 = go.Figure()
    for g in order["group"]:
        s = rl.filter(pl.col("group") == g).sort("minute")
        fig2.add_trace(go.Bar(x=s["minute"].cast(pl.String), y=s["share"], name=g))
    fig2.update_layout(
        barmode="stack",
        xaxis={"title": "Minute", "type": "category"},
        yaxis={"title": "Share of mean |SHAP| (%)", "range": [0, 100]},
        height=380,
        margin={"t": 10, "b": 40},
        legend={"orientation": "h"},
    )
    st.plotly_chart(fig2, width="stretch")

    def share(group: str, minute: int) -> float:
        v = rl.filter((pl.col("group") == group) & (pl.col("minute") == minute))["share"]
        return float(v[0]) if v.len() else 0.0

    lo, hi = int(rl["minute"].min()), int(rl["minute"].max())
    st.caption(
        f"TreeSHAP on the test block, grouped by game concept. From minute {lo} to {hi}: "
        f"gold lead {share('Gold lead', lo):.0f}% → {share('Gold lead', hi):.0f}%, "
        f"draft {share('Draft', lo):.0f}% → {share('Draft', hi):.0f}%, "
        f"buildings {share('Buildings', lo):.0f}% → {share('Buildings', hi):.0f}%."
    )

st.markdown("#### What moved the needle, and what didn't")
st.dataframe(
    pl.DataFrame(EXPERIMENTS, schema=["Idea", "Test log loss effect", "Outcome", "Decision"],
                 orient="row"),
    hide_index=True,
    width="stretch",
)  # fmt: skip
st.caption("Each idea chosen on validation data, then confirmed on test with paired bootstrap; "
           "details and intervals in DECISIONS.md.")  # fmt: skip

st.markdown("#### Every rank: one model from Herald to Immortal")
rm_file = DATA_DIR / "reports" / "rank_model.json"
if rm_file.exists():
    rm = json.loads(rm_file.read_text())
    st.write(
        "Trained on Herald to Archon only, the model was overconfident early in higher brackets "
        "(D41). Both versions below are trained on the same time split and scored on the same "
        "test matches; only the training ranks differ. Calibration slope: 1 means the model is "
        "as confident as it should be, below 1 overconfident, above 1 underconfident."
    )
    rrows = []
    for gname, res in rm["groups"].items():
        if gname == "All ranks":
            continue
        cur, new = res["models"]["current"], res["models"]["all_ranks"]
        dd = paired_new_minus_current(res)
        row: dict[str, object] = {"Rank": gname, "Test matches": res["n_matches"]}
        for b in ("5", "10", "40"):
            row[f"Slope, min {b}"] = (
                f"{cur[b]['slope']['value']:.2f} → {new[b]['slope']['value']:.2f}"
                if "slope" in cur.get(b, {}) and "slope" in new.get(b, {})
                else "–"
            )
        for b in ("5", "40"):
            r = dd.get(b)
            row[f"Log loss change, min {b}"] = (
                f"{r['delta']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]" if r else "–"
            )
        rrows.append(row)
    st.dataframe(
        pl.DataFrame(rrows),
        hide_index=True,
        width="stretch",
        alt="Calibration and log loss by rank, Herald-to-Archon model against every-rank model",
    )
    st.caption(
        "Log loss change: every-rank model minus Herald–Archon model, paired over matches, 95% "
        "interval; negative is better. Giving the model the lobby's rank as an input added "
        "nothing on top, and a rank-aware recalibration fitted on validation made test results "
        "worse, so neither is used (D46)."
    )
else:
    st.info("Run `scripts/rank_model.py`.")

st.markdown("#### Which habits go with winning, after adjusting for rank and draft")
eff = get_effects_table()
if eff is not None:
    st.write(
        "The benchmarks show how far a player is from winners, not which gaps matter: winners "
        "die less partly because they are winning. For each role and measure, double machine "
        "learning compares players in the same rank, on the same hero and position, side, "
        "patch and draft strength: two LightGBM models predict the result and the measure from "
        "those facts (out of fold, grouped by match), and the effect is the slope between what "
        "they leave unexplained. Points of win chance per change, 95% interval clustered by "
        "match. The practice goals on the Coach and Habits pages are ordered by these."
    )
    show = eff.sort(["role", "effect"], descending=[False, True]).select(
        pl.col("role").str.to_titlecase().alias("Role"),
        pl.col("metric").replace_strict(STEP_WORDS).alias("Change"),
        pl.format(
            "{} [{}, {}]",
            pl.col("effect").round(1),
            pl.col("lo").round(1),
            pl.col("hi").round(1),
        ).alias("Adjusted effect [95%]"),
        pl.col("naive").round(1).alias("Unadjusted"),
        pl.col("placebo").round(1).alias("Placebo"),
        pl.format("{} / {}", pl.col("effect_older").round(1), pl.col("effect_newer").round(1))
        .alias("Older / newer half"),
        pl.when(pl.col("late")).then(pl.lit("after 10:00")).otherwise(pl.lit("by 10:00"))
        .alias("Measured"),
    )  # fmt: skip
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        alt="Estimated win-chance effect of each habit by role, adjusted for rank, hero and draft",
    )
    st.caption(
        f"{eff['n_matches'].max():,} matches, Herald to Immortal, my games excluded. Placebo: "
        "the same estimate with the measure shuffled, which should be about 0. This adjusts "
        "for what is fixed before the game, not for a player's other skills, and measures "
        "taken after 10:00 are partly a result of the game going well, so these are estimates "
        "of what goes with winning in similar games, not proof of cause (D47)."
    )
else:
    st.info("Run `scripts/habit_effects.py`.")

st.markdown("#### Sampling bias: an independently seeded crawl")
bias_file = DATA_DIR / "reports" / "bias_check.json"
if bias_file.exists():
    bj = json.loads(bias_file.read_text())
    top = bj["main_top_region"]
    st.write(
        f"The main crawl starts from my games, so it is {top['main']:.0%} one region "
        f"(Southeast Asia). A second crawl seeded from random Crusader games worldwide "
        f"({bj['n_seed2']:,} matches, {bj['shared']} shared) has {top['seed2']:.0%} there. "
        f"Hero pick rates still correlate {bj['hero_corr']:.2f}. The model never saw these "
        "matches:"
    )
    st.dataframe(
        pl.DataFrame(
            [
                {
                    "Minute": r["minute"],
                    "Log loss, second seed": f"{r['ll_seed2']:.3f} [{r['ll_seed2_ci'][0]:.3f}, "
                    f"{r['ll_seed2_ci'][1]:.3f}]",
                    "Log loss, own test": round(r["ll_main"], 3),
                    "AUC, second seed": round(r["auc_seed2"], 3),
                    "AUC, own test": round(r["auc_main"], 3),
                }
                for r in bj["model"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    if bj.get("model_dir") != d.name:
        st.caption(f"Measured on model {bj.get('model_dir')}; rerun scripts/bias_check.py.")
else:
    st.info("Run `scripts/second_seed.py`, then `scripts/bias_check.py`.")

st.markdown("#### Same matches, read from OpenDota")
od_file = DATA_DIR / "reports" / "opendota_check.json"
if od_file.exists():
    oj = json.loads(od_file.read_text())
    mt, dl, gp = oj["metrics"], oj["minus_reference"]["opendota"], oj["abs_gap_to_reference"]
    st.write(
        f"The Analyse a match page reads matches from OpenDota instead of STRATZ. "
        f"{oj['n_matches']} test matches were fetched from OpenDota, converted, and scored by the "
        "same model. OpenDota lacks the inventory inputs (Aegis, Cheese, Rapier, Gem), and "
        "level-ups are rebuilt from XP (D37):"
    )
    st.dataframe(
        pl.DataFrame(
            [
                {
                    "Minute": int(b),
                    "Log loss, STRATZ data": round(mt["stratz"][b]["log_loss"]["value"], 3),
                    "Log loss, OpenDota data": round(mt["opendota"][b]["log_loss"]["value"], 3),
                    "Difference [95%]": f"{dl[b]['delta']:+.4f} [{dl[b]['ci'][0]:+.4f}, "
                    f"{dl[b]['ci'][1]:+.4f}]",
                    "Win chance moved, mean (points)": round(100 * gp["opendota"][b]["mean"], 1),
                    "Win chance moved, 90th pct": round(100 * gp["opendota"][b]["p90"], 1),
                }
                for b in dl
            ]
        ),
        hide_index=True,
        width="stretch",
        alt="The model's accuracy on the same test matches read from STRATZ and from OpenDota",
    )
    c = oj["coverage"]
    st.caption(
        f"Of {oj['sampled']} sampled test matches, {c['parsed']} were parsed on OpenDota after "
        "parse requests; before them only about 5% were. Differences are paired over matches."
    )
    if oj.get("model") != d.name:
        st.caption(f"Measured on model {oj.get('model')}; rerun scripts/opendota_check.py.")
else:
    st.info("Run `scripts/opendota_check.py`.")

st.markdown("#### Foundation model benchmark: TabPFN")
tab_file = DATA_DIR / "reports" / "tabpfn_benchmark.json"
if tab_file.exists():
    tj = json.loads(tab_file.read_text())
    st.write(
        f"TabPFN (version {tj['version']}) is pretrained on synthetic tables and predicts from a "
        "context of labelled rows, with no training on our data. Its pretraining covers up to "
        "10,000 context rows, so it gets one context per minute: training matches at that "
        "minute. *LightGBM (minute only)* sees the same rows, which separates the algorithm "
        "from the data volume. Test block, log loss (lower is better), and the paired "
        "difference from the production model:"
    )
    trows = []
    for label, r in tj["models"].items():
        row: dict[str, object] = {"Model": label}
        for b in BUCKETS:
            v = r["test"].get(b, {}).get("log_loss")
            d_ = (r.get("test_minus_production") or {}).get(b)
            cell = f"{v['value']:.3f}" if v else "–"
            if d_:
                cell += f" ({d_['delta']:+.3f} [{d_['ci'][0]:+.3f}, {d_['ci'][1]:+.3f}])"
            row[f"Minute {b}"] = cell
        row["Time (s)"] = round(r["seconds"]) if r.get("seconds") else None
        trows.append(row)
    st.dataframe(pl.DataFrame(trows), hide_index=True, width="stretch")
    st.caption(
        f"Blend weight chosen on validation: {tj['blend_weight_lightgbm']:.2f} on LightGBM. "
        "Details and the decision in DECISIONS.md (D29)."
    )
    if tuned := tj.get("tuned"):
        st.markdown(f"**Tuned on validation, then tested once:** variant `{tuned['variant']}`")
        urows = []
        for label, r in tuned["models"].items():
            row = {"Model": label}
            for b in BUCKETS:
                v = r["test"].get(b, {}).get("log_loss")
                d_ = (r.get("test_minus_production") or {}).get(b)
                cell = f"{v['value']:.3f}" if v else "–"
                if d_:
                    cell += f" ({d_['delta']:+.3f} [{d_['ci'][0]:+.3f}, {d_['ci'][1]:+.3f}])"
                row[f"Minute {b}"] = cell
            urows.append(row)
        st.dataframe(pl.DataFrame(urows), hide_index=True, width="stretch")
        st.caption("Recalibration and blend weights fitted on validation only (D30).")
else:
    st.info("Run `TABPFN_NO_BROWSER=1 uv run --group tabpfn python scripts/tabpfn_benchmark.py`.")
