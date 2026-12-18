# Dotawise

[![CI](https://github.com/seaaaaaaa/Dotawise/actions/workflows/ci.yml/badge.svg)](https://github.com/seaaaaaaa/Dotawise/actions/workflows/ci.yml)

A personal post-match coach for Dota 2. After each game it shows:

1. **A short read of the game** in plain sentences (start, comeback or slip, when it was
   decided, the biggest turning point) and **win chance, minute by minute,** from a model
   trained on 28,000 matches from the same patch, every rank from Herald to Immortal.
2. **The three key moments** where the game turned, with what happened around each one
   (fights, buildings, Roshan, big items), and **what moved the model**: the swing split into
   gold, XP, dead heroes, buildings, draft and so on with exact TreeSHAP values that add up to
   the swing. These show where the game turned, not who caused it.
3. **How my play compares with winning Crusader players** on the same hero and position (wards,
   deaths, lane, kill participation, key-item timing), with Bayesian shrinkage so that one or
   two games don't produce confident claims.
   A **ward map** shows where winning players in my position put observers and sentries at each
   stage of the game, with my own wards on top.
4. **Suggestions for the next games** on that hero: focus (clear gaps), worth watching (likely
   gaps), keep doing (clear strengths) and notes from this game, each a target with the winners'
   average and how sure the estimate is, ordered by how much each gap is worth in win chance
   (double machine learning, adjusted for rank, hero and draft).
5. **A Habits page** for suggestions that hold across heroes, per role, with the weekly trend of
   my three biggest support/offlane gaps next to my win rate.
   Visitors of the public demo get the same view for their own account ("Habits across games"
   on Analyse a match), from their recent parsed games at their usual rank.

It's built for one player (Crusader, support/offlane, about 13 All Draft games a week) on patch
7.42, and doubles as an ML engineering portfolio project. `SPEC.md` is the design;
`DECISIONS.md` records every choice and rejected idea with its numbers.

## Results

**Win-probability model** (LightGBM, v5), trained on every rank from Herald to Immortal (D46).
The test set is the 4,208 most recent matches, never used for training or model selection:

| Minute | Log loss | Brier | AUC | Calibration error | Logistic baseline log loss | STRATZ's model vs ours, same matches |
|---|---|---|---|---|---|---|
| 5 | 0.652 | 0.230 | 0.660 | 0.011 | 0.667 | 0.660 vs 0.652 |
| 10 | 0.618 | 0.215 | 0.716 | 0.015 | 0.629 | 0.623 vs 0.607 |
| 20 | 0.513 | 0.172 | 0.823 | 0.009 | 0.529 | 0.527 vs 0.513 |
| 30 | 0.417 | 0.136 | 0.888 | 0.009 | 0.431 | 0.432 vs 0.417 |
| 40 | 0.391 | 0.127 | 0.903 | 0.021 | 0.416 | 0.427 vs 0.377 |

- It beats the baseline at every minute; all paired 95% bootstrap intervals exclude zero.
- Against STRATZ's own win-rate curve, on the 1,808 test matches where STRATZ publishes it, the
  paired log-loss difference is −0.015 at minute 10 (95% interval −0.026 to −0.004), −0.013 at
  20, −0.015 at 30 and −0.049 at 40 (−0.070 to −0.031); at minute 5 the interval includes zero.
  By rank, the minute-40 difference holds for Herald–Archon, Legend, Ancient and Divine; at
  minutes 10–30 it comes from Divine (−0.03 to −0.04); for Herald–Archon alone the intervals at
  minutes 5–30 include zero.
- Read from OpenDota instead of STRATZ (149 test matches, D37, measured with the earlier
  Herald–Archon model), accuracy was unchanged within 0.003 log loss at every minute, so the
  model can score matches from either source.
- On my own 23 games, which are always held out, log loss falls from 0.69 at minute 5 to 0.24
  at minute 40.

**One model for every rank (D46).** The earlier model, trained on Herald–Archon only, was
overconfident in the first 10 minutes at Legend, Ancient and Divine (D41). Trained on both
collections (28,054 matches) with one time split, and compared with a Herald–Archon-only model
on the same split and the same test matches, early calibration moves toward the ideal slope of 1
(minute 5: Legend 0.76 → 0.91, Ancient 0.88 → 1.04, Divine 0.58 → 0.72), Divine log loss at
minute 5 improves by 0.007 (interval excludes zero), and Herald–Archon shows no significant
change at any minute. Divine stays a little overconfident early; Immortal (353 test matches) is
0.007 worse at minute 40, an interval that includes zero. Giving the model the lobby's rank as an input added nothing, and
a rank-aware recalibration fitted on validation made the test results worse; both rejected.

**Which habits go with winning (D47).** The benchmarks say how far I am from winners, not which
gaps matter. Double machine learning (LightGBM nuisance models, cross-fitted by match, standard
errors clustered by match) estimates, per role and measure, the change in win chance per step
after adjusting for rank, hero, position, side, patch and draft strength. On 280,540
player-games: for supports, one fewer death before 10:00 goes with +3.6 points of win chance
(95% interval 3.4–3.8) and one more observer by 10:00 with +0.6 (0.3–0.8); for carries, ten
more last hits at 10:00 with +6.7. Placebos (measure shuffled) are all within ±0.3 points and
the older and newer halves agree. Support kill participation goes the other way (−1.9 per 10
points), mostly because a support is in most of the few kills of a losing team. Practice goals
are ordered by these estimates times my gap, and a goal they contradict is not offered.

What moved the needle (each tested on validation, then confirmed on test; see DECISIONS):

| Change | Test log loss gain |
|---|---|
| Draft strength (shrunk hero win rates, late-game scaling, out-of-fold) | about 0.010 |
| Extra-randomized trees | about 0.002–0.004 |
| Lead trajectory (biggest lead so far, 10-minute change) | about 0.002 |

Tried and rejected, each with numbers in DECISIONS.md: hero one-hot, hero synergy/counter pairs,
sample weighting, rank, latest-patch-only draft stats, hyperparameter search, Roshan/Aegis
features, monotone constraints off, bagging, blending.

**What the model relies on** (TreeSHAP on the test block, share of mean |contribution|): the
gold lead stays at 46–57% all game; the draft falls from 30% at minute 5 to 10% at minute 40;
buildings rise from 2% to 21%. A key moment such as "57:00, win chance 50% → 81%" comes with
"Gold lead +19, Heroes dead right now +6, XP and levels +3" (D28).

The app's **Model report** page shows all of this live from the latest model: the test table
with intervals, calibration curves, SHAP reliance by minute, every experiment, and the
second-seed bias check.

**Foundation-model benchmark (D29).** TabPFN v2, a pretrained tabular foundation model with no
training on our data, given 10,000 training matches per minute as context: test log loss
0.646 / 0.616 / 0.527 / 0.430 / 0.377, level with LightGBM fitted on the same rows and within
0.006 of production. A validation-weighted blend improves no minute significantly on test.
Not adopted: about 100× slower, needs its own process (torch and LightGBM clash on macOS), and
would lose the exact SHAP drivers. LightGBM's edge comes from using every minute of every match.
Tuning it (D30): stacking on LightGBM's out-of-fold prediction closes most of its minute-30 gap
and wins on validation, but on test no variant beats LightGBM, and recalibration fitted on
validation makes test worse: the latest weeks differ from the weeks before them.

**Position detection** (needed for OpenDota fallback games) agrees with STRATZ on 96.2% of
30,000 player-games.

## How it works

```
STRATZ GraphQL ──► crawl (resumable, deduplicated, ≤ 90% of every rate limit)
OpenDota       ──► my games STRATZ hasn't parsed; parse requests so replays don't expire
        │
        ▼
raw JSON (data/raw, gitignored) ──► normalise (one schema; STRATZ↔OpenDota conversion tested)
        │
        ▼
Parquet tables: matches, players, team_minute, player_minute, events, aegis_minute
        │
        ├─► features at minute t (only data up to t; truncation tests) ──► LightGBM win probability
        ├─► key moments: 3 largest swings ≥ 5 points (≥ 15 by min 10), ≥ 3 min apart
        └─► benchmarks: Crusader winners, same hero and position ──► two-level shrinkage
        │
        ▼
Streamlit page · hourly post-match job · reports · patch-drift refresh
```

- **Data:** about 15,000 filtered matches on 7.42/7.42a: All Draft, ranked or normal,
  Herald–Archon, no leavers, at least 15 minutes. About 7,000 of them are Crusader. Crawled
  from the players in my games outward.
- **Leakage rules** (tests in `tests/test_features*.py`, `tests/test_roshan.py`):
  - Splits are by time only (70/15/15).
  - My games are excluded from training.
  - Every per-minute feature is checked by recomputing it on truncated data and by injecting
    future events.
  - Draft statistics are out-of-fold on training matches.
- **Shrinkage** (DECISIONS D23):
  - Each metric is a z-score against winning Crusader players on the same hero and position.
  - My position-wide habit is shrunk toward 0, and each hero toward that habit.
  - The variances are estimated from Crusader players with several games each.
  - A gap is shown only when the chance I'm behind is at least 80% and my own average agrees.

## Run it

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and a STRATZ API token.

```bash
uv sync
cp .env.example .env          # then put your STRATZ_TOKEN in .env (never commit it)
uv run python scripts/sync_me.py              # my games (STRATZ, OpenDota fallback)
uv run python scripts/crawl.py --target 5000  # training matches (resumable; --status)
uv run python scripts/enrich.py inventory     # per-minute inventories (Aegis, items)
uv run python scripts/build_tables.py
uv run python scripts/train_winprob.py --all-ranks   # every rank (D46); prints the evaluation tables
uv run python scripts/rank_model.py           # every-rank vs Herald–Archon model, by rank (D46)
uv run python scripts/rank_check.py           # per-rank accuracy, calibration, STRATZ comparison
uv run python scripts/habit_effects.py        # which habits go with winning (double ML, D47)
uv run streamlit run src/dotawise/app.py
```

Public demo ("Analyse a match" and "Model report" only; a visitor picks one of their recent All
Pick games by account, or pastes a match id; data from OpenDota, no STRATZ calls). The export writes a 2.6 MB folder with the model, benchmark peer statistics,
the tables' empty schema and the report JSONs, and no match, player or raw API data:

```bash
uv run python scripts/export_public.py        # -> data/public_bundle
DOTAWISE_DATA_DIR=data/public_bundle DOTAWISE_PUBLIC=1 uv run streamlit run src/dotawise/app.py
```

Hosted on Streamlit Community Cloud (D39) from `deploy/streamlit_app.py`, which downloads the
bundle from a GitHub release and checks its sha256. To ship a new model:

```bash
uv run python scripts/export_public.py --archive   # prints the sha256
gh release create bundle-<model> data/public_bundle.tar.gz   # then update deploy/bundle.json
```

Automation (macOS):

```bash
scripts/launchd/install_postmatch.sh   # hourly: parse requests, sync, tables, reports, patch check
uv run python scripts/refresh_patch.py --check   # live patch vs active patch
```

- Reports for new games go to `data/reports/<match_id>.md`.
- Set `DISCORD_WEBHOOK_URL` in `.env` to have each report posted to a private Discord channel.

Optional foundation-model benchmark (installs PyTorch; about 15 minutes on an M5 Pro):

```bash
TABPFN_NO_BROWSER=1 uv run --group tabpfn python scripts/tabpfn_benchmark.py
```

Checks (also run by GitHub Actions on Python 3.11 and 3.12, with no data and no token):

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Layout

| Path | What |
|---|---|
| `src/dotawise/` | All logic: `stratz`, `ratelimit`, `crawl`, `filters`, `normalize`, `tables`, `features`, `draft`, `roshan`, `winprob`, `pipeline`, `moments`, `explain` (SHAP), `foundation` (TabPFN), `roles`, `benchmarks`, `wards` (ward map), `impact` (habit effects, double ML), `progress`, `report`, `patch`, `public` (OpenDota demo), `app` + `views/` (Coach, Habits, Analyse a match, Model report) |
| `scripts/` | Thin command-line entry points |
| `deploy/` | Hosted demo: entry point, pinned requirements, bundle URL and checksum |
| `tests/` | pytest, including leakage tests and a real-match fixture |
| `DECISIONS.md` | Every design choice and experiment, with numbers |
| `FEATURES.md` | Each model feature, its time window, and why it can't leak |
| `DEFINITIONS.md` | Match filters, time, roles, key moments, benchmarks |
| `PROGRESS.md` | Log by checkpoint |

## Limitations and bias

- **Sampling.** The crawl starts from my games, so the training set leans toward my region and
  my players' network. That suits coaching me, but it isn't a random sample of Dota. A second
  crawl seeded from random Crusader matches checks this (see "Second-seed check" below).
- **Bracket.** The model is trained on every rank; my benchmarks use Crusader only (the public
  page compares at the match's rank). Ranked and normal games are mixed, and STRATZ's
  average-rank field is the only bracket signal. The Legend–Immortal tables have no inventory
  snapshots, so Cheese, Rapier and Gem are unknown there.
- **Correlation, not cause.** Key moments mark where win chance moved; any of the ten players
  can move it. Benchmarks compare with players who won, and winning games produce some of
  these numbers (winners die less partly because they're winning). A gap is a prompt to look
  at a habit, not proof that it lost games. The habit estimates (D47) adjust for what is fixed
  before the game, not for a player's other skills, so they are adjusted associations, not
  proof of cause. The weekly chart tracks habits; it doesn't show that the coach changed results.
- **Small samples.** I have 23 games on this patch across 14 heroes. Shrinkage keeps the claims
  honest but makes them slow to appear.
- **Missing data.** No ally positions over time (that would need replay playback data), so there's
  no "died with no ally nearby" metric; no stun data. 3 of my games come only from OpenDota,
  with their positions estimated.
- **Patch drift.** Everything is per patch. A new major patch switches the active patch,
  triggers a fresh crawl and retrain, and the page warns until that finishes (DECISIONS D24).
- **Key-moment review** (SPEC: 20 games): so far 10 games reviewed. 23 of 30 key moments were
  marked useful, 77% (95% CI 59–88%). Team fights: 19 of 20 useful. Pick-offs: 4 of 9.
  Moments in the first 10 minutes: 1 of 6. Later moments: 22 of 24. Early swings now need 15
  points (DECISIONS D27). That removes the 5 early misses and keeps all 23 useful moments, so 23
  of the 25 reviewed moments still shown are useful (92%). 5 later moments that replaced them,
  plus the other 10 games, are the next check.

### Second-seed check

Legend to Immortal matches are collected separately (`scripts/high_rank.py`, D41), seeded by
match id from OpenDota's public matches by average rank, with details from STRATZ:

```bash
uv run python scripts/high_rank.py --per-band 3000      # -> data/high_rank/
DOTAWISE_DATA_DIR=data/high_rank DOTAWISE_MEDALS=5,6,7,8 uv run python scripts/build_tables.py
```

A second crawl (`scripts/second_seed.py`, 1,508 matches, 214 STRATZ calls) was seeded from 200
random Crusader All Draft matches on OpenDota, spread over the patch. It skipped every player the
main crawl knew, and no match is shared with the main crawl.

| | Main crawl (from my games) | Second seed |
|---|---|---|
| Region | 89% Southeast Asia | spread worldwide (SEA 2%) |
| Ranked lobbies | 40% | 97% |
| Kills by 20:00 | 31.4 | 36.8 (standardised difference +0.6) |
| Duration, average rank, Radiant win rate, networth lead at 10 and 20 | similar | standardised difference ≤ 0.17 |
| Hero pick rates | | correlation 0.89 with main |

The main crawl is a Southeast Asian, mostly normal-lobby sample, as expected. Even so, the
model, which never saw these matches, scores about as well on them:

| Minute | Log loss, second seed [95% CI] | Log loss, own test | AUC, second seed | AUC, own test |
|---|---|---|---|---|
| 5 | 0.642 [0.628, 0.658] | 0.652 | 0.683 | 0.660 |
| 10 | 0.606 [0.589, 0.624] | 0.618 | 0.736 | 0.716 |
| 20 | 0.523 [0.496, 0.551] | 0.513 | 0.818 | 0.823 |
| 30 | 0.426 [0.398, 0.453] | 0.417 | 0.883 | 0.888 |
| 40 | 0.397 [0.363, 0.429] | 0.391 | 0.898 | 0.903 |

At every minute the own-test value is inside the second seed's interval (every-rank model, D46). The win-probability
model transfers to other regions. The benchmarks, which compare against SEA Crusader players,
describe my own server, which is the comparison I want.
