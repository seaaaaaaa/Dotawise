# Dotawise

[![CI](https://github.com/seaaaaaaa/Dotawise/actions/workflows/ci.yml/badge.svg)](https://github.com/seaaaaaaa/Dotawise/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-Streamlit-ff4b4b?logo=streamlit&logoColor=white)](https://dotawise-xdum5ykuyswe3y3hnmddfk.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)

**A personal post-match coach for Dota 2.** After each game it shows where the game turned, what
the win-probability model reacted to, how my play compares with players who win on the same hero
and rank, and which habits are worth practising first.

It's built for one player (Crusader, support and offlane, about 13 games a week) and doubles as
an ML engineering portfolio project: data collection under API limits, a leakage-tested model,
exact explanations, Bayesian shrinkage, double machine learning and a hosted demo.

**[Try the live demo](https://dotawise-xdum5ykuyswe3y3hnmddfk.streamlit.app)** with your own account or any match id ·
**[Read the full project report](docs/REPORT.md)**

![Coach page: a short read of the game and win chance by minute](docs/images/coach-read.jpg)

## Highlights

- **Win probability at every minute**, trained on **28,054 matches** from Herald to Immortal.
  On the 4,208 most recent matches (never used for training): log loss 0.652 → 0.391 and AUC
  0.66 → 0.90 from minute 5 to 40, better than the logistic baseline at every minute.
- **Compared with STRATZ's own win-chance curve** on the same 1,808 test matches: lower log loss
  at minutes 10–40 (minute 10: −0.015 [−0.026, −0.004]; minute 40: −0.049 [−0.070, −0.031]);
  at minute 5 the interval includes zero.
- **Leakage tested, not assumed:** time-based splits, my own games held out, and every
  per-minute feature recomputed on truncated matches and checked against injected future events.
- **Exact explanations:** each turning point comes with TreeSHAP contributions grouped into
  game concepts, adding up exactly to the swing.
- **Honest comparisons:** two-level Bayesian shrinkage against winners on the same hero and
  position, so one or two games don't produce confident claims.
- **Which habits matter:** double machine learning on 280,540 player-games estimates how much
  each habit goes with winning after adjusting for rank, hero and draft, with placebo tests.
- **Negative results kept:** TabPFN (a tabular foundation model), hero synergy, rank as an
  input, recalibration and blending were all measured and rejected, with numbers in
  [DECISIONS.md](DECISIONS.md).

## What it looks like

### Where the game turned

The three biggest swings in win chance, what happened around each one, and what the model
reacted to. These show where the game turned, not who caused it.

![Turning points with events and what the model reacted to](docs/images/coach-turning-points.jpg)

### What to practise next

Targets against winning players on the same hero, how sure each estimate is, and roughly what
closing the gap is worth in win chance.

| Focus on this hero | Habits across heroes |
|---|---|
| ![Focus suggestions on the Coach page](docs/images/coach-focus.jpg) | ![Habits page: top focus across roles](docs/images/habits.jpg) |

### Ward map

Where winning players in my position put observers and sentries at each stage, with my wards on
top.

![Ward map: winners' busiest observer spots and my wards](docs/images/ward-map.jpg)

### Model report

The test table with intervals, calibration, what the model relies on by minute, the every-rank
comparison, habit effects and every experiment, live from the current model.

| Accuracy on the test block | Calibration and SHAP reliance |
|---|---|
| ![Model report test table](docs/images/model-report.jpg) | ![Calibration curves and SHAP reliance by minute](docs/images/calibration-shap.jpg) |

### Public demo

Anyone can look up their account (or paste a match id) and get the same analysis from OpenDota
data, compared with winners at their own rank, including habits across their recent games.

| Find a game by account | Habits across games |
|---|---|
| ![Public demo: account lookup](docs/images/public-account.jpg) | ![Public demo: habits across games](docs/images/public-habits.jpg) |

## Results

**Win-probability model** (LightGBM, 39 features), test block of the 4,208 most recent matches:

| Minute | Log loss [95%] | AUC | Brier | Calibration error | vs logistic baseline | vs STRATZ's curve |
|---|---|---|---|---|---|---|
| 5 | 0.652 [0.644, 0.660] | 0.660 | 0.230 | 0.011 | −0.014 [−0.020, −0.009] | −0.009 [−0.019, +0.001] |
| 10 | 0.618 [0.607, 0.630] | 0.716 | 0.215 | 0.015 | −0.011 [−0.017, −0.006] | −0.015 [−0.026, −0.004] |
| 20 | 0.513 [0.499, 0.530] | 0.823 | 0.172 | 0.009 | −0.015 [−0.021, −0.009] | −0.013 [−0.024, −0.003] |
| 30 | 0.417 [0.399, 0.433] | 0.888 | 0.136 | 0.009 | −0.013 [−0.020, −0.007] | −0.015 [−0.027, −0.002] |
| 40 | 0.391 [0.368, 0.413] | 0.903 | 0.127 | 0.021 | −0.024 [−0.035, −0.015] | −0.049 [−0.070, −0.031] |

"vs" columns are paired log-loss differences, ours minus the other model (negative = ours is
better); the STRATZ column uses the 1,808 test matches where STRATZ publishes its curve. By rank,
the minute-40 difference holds for Herald–Archon, Legend, Ancient and Divine, and minutes 10–30
come from Divine; for Herald–Archon alone the intervals at minutes 5–30 include zero.

- **My own 23 games** (always held out): log loss 0.69 at minute 5, 0.24 at minute 40.
- **Other regions:** on 1,508 matches from a separately seeded worldwide crawl, the model's own
  test value is inside that sample's 95% interval at every minute.
- **Other source:** read from OpenDota instead of STRATZ, accuracy changed by less than 0.003 at
  every minute, so the public demo can use OpenDota data.
- **One model for every rank:** compared with a Herald–Archon-only model on the same test
  matches, early calibration at higher ranks moves toward the ideal (minute-5 slope at Legend
  0.76 → 0.91, Divine 0.58 → 0.72) with no change at Herald–Archon.

**Which habits go with winning** (double ML, points of win chance per step, 95% interval):

| Role | Largest effect |
|---|---|
| Support | 1 fewer death before 10:00: +3.6 [3.4, 3.8] |
| Offlane | 500 more XP of lead at 10:00: +6.2 [5.9, 6.4] |
| Mid | 10 more last hits at 10:00: +6.3 [5.9, 6.7] |
| Carry | key item 5 min sooner: +6.8 [6.2, 7.5] |

Placebos are all within ±0.3 points. These are adjusted associations, not proof of cause.

**Key moments**, reviewed by me on 20 games: on the 10 reviewed after the rules were fixed,
19 of 27 turning points were useful (70%, 95% interval 52–84%). A rule for pick-offs, committed
before its test, failed on new games and was reverted. The full numbers, every experiment and
what didn't work are in the [project report](docs/REPORT.md#61-key-moments).

## How it works

```
STRATZ GraphQL ──► crawl (resumable, deduplicated, ≤ 90% of every rate limit)
OpenDota       ──► my games STRATZ hasn't parsed · Legend+ match ids · public demo
        │
        ▼
raw JSON (data/, gitignored) ──► normalise (one schema; STRATZ↔OpenDota conversion tested)
        │
        ▼
Parquet + DuckDB: matches, players, team_minute, player_minute, events, aegis_minute
        │
        ├─► features at minute t (data up to t only) ──► LightGBM win probability
        │        └─► key moments (3 biggest swings) + TreeSHAP drivers
        ├─► benchmarks: winners on the same hero, position and rank ──► two-level shrinkage
        └─► double ML: habit effects, adjusted for rank, hero and draft
        │
        ▼
Streamlit app · hourly post-match job · Markdown reports · patch-drift refresh
```

- **Data:** 28,054 matches on patch 7.42/7.42a, All Draft, ranked or normal, no leavers, at
  least 15 minutes. 14,985 come from a crawl spreading out from my games (Herald–Archon), and
  13,069 from a separate Legend–Immortal collection.
- **Leakage rules** (tests in `tests/test_features*.py`, `tests/test_roshan.py`,
  `tests/test_respawn.py`): splits by time only; my games excluded from training; every
  per-minute feature checked on truncated data and with injected future events; draft
  statistics out of fold.
- **Evaluation:** fixed minutes (one row per match), bootstrap over matches, paired comparisons;
  ideas chosen on validation and only confirmed on test.

The [project report](docs/REPORT.md) explains each step in detail.

## Run it

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and a STRATZ API token.

```bash
uv sync
cp .env.example .env          # then put your STRATZ_TOKEN in .env (never commit it)
uv run python scripts/sync_me.py              # my games (STRATZ, OpenDota fallback)
uv run python scripts/crawl.py --target 5000  # training matches (resumable; --status)
uv run python scripts/enrich.py inventory     # per-minute inventories (Aegis, items)
uv run python scripts/build_tables.py
uv run python scripts/train_winprob.py --all-ranks   # every rank; prints the evaluation tables
uv run python scripts/rank_model.py           # every-rank vs Herald–Archon model, by rank
uv run python scripts/rank_check.py           # per-rank accuracy, calibration, STRATZ comparison
uv run python scripts/habit_effects.py        # which habits go with winning (double ML)
uv run streamlit run src/dotawise/app.py
```

Legend–Immortal matches are collected separately:

```bash
uv run python scripts/high_rank.py --per-band 3000      # -> data/high_rank/
DOTAWISE_DATA_DIR=data/high_rank DOTAWISE_MEDALS=5,6,7,8 uv run python scripts/build_tables.py
```

### Public demo

The public mode shows only "Analyse a match" and "Model report", reads OpenDota only and never
calls STRATZ. The export writes the model, per-rank peer statistics, the tables' empty schema
and the report files: no match, player or raw API data.

```bash
uv run python scripts/export_public.py        # -> data/public_bundle
DOTAWISE_DATA_DIR=data/public_bundle DOTAWISE_PUBLIC=1 uv run streamlit run src/dotawise/app.py
```

It's hosted on Streamlit Community Cloud from `deploy/streamlit_app.py`, which downloads the
bundle from a GitHub release and checks its sha256 before loading. To ship a new model:

```bash
uv run python scripts/export_public.py --archive   # prints the sha256
gh release create bundle-<model> data/public_bundle.tar.gz   # then update deploy/bundle.json
```

### Automation (macOS)

```bash
scripts/launchd/install_postmatch.sh   # hourly: parse requests, sync, tables, reports, patch check
uv run python scripts/refresh_patch.py --check   # live patch vs active patch
```

Reports for new games go to `data/reports/<match_id>.md`. Set `DISCORD_WEBHOOK_URL` in `.env` to
have each report posted to a private Discord channel.

### Optional benchmark

TabPFN, a tabular foundation model (installs PyTorch; about 15 minutes on an M5 Pro):

```bash
TABPFN_NO_BROWSER=1 uv run --group tabpfn python scripts/tabpfn_benchmark.py
```

### Checks

Also run by GitHub Actions on Python 3.11 and 3.12, with no data and no token:

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Layout

| Path | What |
|---|---|
| `src/dotawise/` | All logic: `stratz`, `ratelimit`, `crawl`, `filters`, `normalize`, `tables`, `features`, `draft`, `roshan`, `winprob`, `pipeline`, `moments`, `explain` (SHAP), `foundation` (TabPFN), `roles`, `benchmarks`, `wards` (ward map), `impact` (habit effects, double ML), `coaching`, `progress`, `report`, `patch`, `public` (OpenDota demo), `app` + `views/` (Coach, Habits, Analyse a match, Model report) |
| `scripts/` | Thin command-line entry points |
| `deploy/` | Hosted demo: entry point, pinned requirements, bundle URL and checksum |
| `tests/` | pytest, including leakage tests and a real-match fixture |
| `docs/REPORT.md` | The full project report |
| `SPEC.md` | The original design |
| `DECISIONS.md` | Every design choice and experiment, with numbers |
| `FEATURES.md` | Each model feature, its time window, and why it can't leak |
| `DEFINITIONS.md` | Match filters, time, roles, key moments, benchmarks |
| `PROGRESS.md` | Log by checkpoint |

## Limitations

- **Sampling.** The main crawl starts from my games, so it leans to Southeast Asia and normal
  lobbies. A separately seeded worldwide crawl shows the model transfers; the benchmarks
  describe my own server, which is the comparison I want.
- **Correlation, not cause.** Key moments mark where win chance moved, and any of the ten
  players can move it. Benchmarks compare with players who won, and winning produces some of
  those numbers. The habit estimates adjust for what is fixed before the game, not for a
  player's other skills.
- **Small samples.** I have 23 games on this patch across 14 heroes. Shrinkage keeps the claims
  honest but makes them slow to appear.
- **Missing data.** No ally positions over time (that needs replay playback data) and no stun
  data. The Legend–Immortal tables have no inventory snapshots.
- **Patch-bound.** Everything is per patch. A new major patch triggers a fresh crawl and
  retrain, and the page warns until that finishes.

More detail is in the project report: the [second-seed bias check](docs/REPORT.md#58-transfer-checks),
the [key-moment review](docs/REPORT.md#61-key-moments) and the
[full list of limitations](docs/REPORT.md#11-limitations-and-bias).
