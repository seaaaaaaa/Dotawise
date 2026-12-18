# Dotawise: project report

A personal post-match coach for Dota 2, built as an end-to-end machine learning project:
data collection under API limits, a leakage-tested win-probability model, explanations of each
game, Bayesian benchmarks against winning players, a causal-inference estimate of which habits
matter, and a hosted public demo.

Live demo: <https://dotawise-xdum5ykuyswe3y3hnmddfk.streamlit.app> · Code: <https://github.com/seaaaaaaa/Dotawise>
· Decision log with every number: [DECISIONS.md](../DECISIONS.md)

![Coach page: a short read of the game, then win chance by minute](images/coach-read.jpg)

## Contents

1. [Summary](#1-summary)
2. [Problem and goals](#2-problem-and-goals)
3. [Data](#3-data)
4. [Evaluation protocol and leakage rules](#4-evaluation-protocol-and-leakage-rules)
5. [Win-probability model](#5-win-probability-model)
6. [Explaining a game: key moments and TreeSHAP](#6-explaining-a-game-key-moments-and-treeshap)
7. [Coaching: benchmarks, shrinkage and suggestions](#7-coaching-benchmarks-shrinkage-and-suggestions)
8. [Which habits matter: double machine learning](#8-which-habits-matter-double-machine-learning)
9. [The product](#9-the-product)
10. [Engineering](#10-engineering)
11. [Limitations and bias](#11-limitations-and-bias)
12. [What I would do next](#12-what-i-would-do-next)
13. [Appendix: decision index](#13-appendix-decision-index)

---

## 1. Summary

| | |
|---|---|
| **Question** | After a game, where did it turn, how does my play compare with players who win, and which habits are worth practising? |
| **Data** | 28,054 matches on patch 7.42, Herald to Immortal, from STRATZ (crawled under 90% of every rate limit) and OpenDota |
| **Core model** | LightGBM win probability at every minute: 39 game-state and draft features, 826,167 training rows (one per match and minute), time split, my games held out |
| **Test result** | 4,208 most recent matches: log loss 0.652 → 0.391 and AUC 0.66 → 0.90 from minute 5 to 40; better than a logistic baseline at every minute (paired intervals exclude zero) |
| **Against STRATZ** | On 1,808 test matches with STRATZ's own win-chance curve: paired log-loss difference −0.015 [−0.026, −0.004] at minute 10 and −0.049 [−0.070, −0.031] at minute 40; at minute 5 the interval includes zero |
| **Explanations** | Exact TreeSHAP per key moment, grouped into 9 game concepts that add up to the swing |
| **Coaching** | Two-level Bayesian shrinkage against winners on the same hero, position and rank |
| **Causal step** | Double machine learning on 280,540 player-games: which habits go with winning after adjusting for rank, hero and draft |
| **Benchmark** | TabPFN v2 (tabular foundation model) matches LightGBM on equal data; not adopted |
| **Product** | Streamlit app (Coach, Habits, Analyse a match, Model report), hourly post-match job, public demo on OpenDota data |
| **Quality** | 197 tests (including leakage tests), ruff, CI on Python 3.11 and 3.12 |

The parts that I think matter most for an ML engineer reading this:

- **Every claim is tested the same way.** Fixed minutes, one row per match, bootstrap over
  matches, paired comparisons on the same matches. Ideas are chosen on validation and only
  confirmed on test. Several "wins" on validation turned into losses on test and were dropped.
- **Leakage is tested, not assumed.** Every per-minute feature is recomputed on truncated
  matches and checked against injected future events.
- **Negative results are kept.** Hero synergy, rank as an input, recalibration, model blending,
  TabPFN and Roshan features were all tried, measured and rejected with numbers. A rule for key
  moments was committed before its test, failed on new games, and was reverted (D49).
- **Prediction and causal questions are kept apart.** The win-probability model answers "who
  is winning now"; a separate double-ML model answers "what is a habit worth", because the first
  one would explain habits away through the gold lead they create.

## 2. Problem and goals

I play Dota 2 at Crusader (support and offlane, about 13 All Draft games a week). Existing
tools show statistics, but they don't say where a game turned or which differences from good
players actually matter. The project had two goals:

1. A coach I would use after every game, built for one player.
2. A portfolio project that shows the whole ML lifecycle honestly, including what didn't work.

The design is in [SPEC.md](../SPEC.md). It set a few rules up front that shaped everything:

- STRATZ token from an environment variable only; stay under 90% of every STRATZ limit.
- Time-based splits only; my own games fully held out of training; per-minute features use data
  up to minute t only, with tests.
- Swings are "key moments", never "your mistakes": any of the ten players can move win chance.

## 3. Data

### 3.1 Sources

| Source | Used for | Limits respected |
|---|---|---|
| **STRATZ** GraphQL | Training matches (details, per-minute arrays, events, inventories) and my own games | 15,000 calls/day, 1,500/hour, 150/minute, 8/second; the client stays under 90% of each with its own sliding windows plus the server's headers, and backs off on HTTP 429 |
| **OpenDota** REST | My games STRATZ hasn't parsed, parse requests before replays expire, Legend+ match ids, and all public-demo traffic | Under 54 calls/minute across all users; parse requests 13 s apart, at most 60 per hour |

STRATZ has no "list matches by rank" query, so the main crawl starts from the players in my
games and spreads outward: list their parsed 7.42 matches (5 players per call), queue new
players, fetch details 10 matches per call. The crawl is resumable (state in SQLite), deduplicated
by match id, writes batch files atomically, and records how each match was found.

### 3.2 Collections

| Collection | Matches kept | STRATZ calls | Purpose |
|---|---|---|---|
| Main crawl (from my games outward) | 15,002 (14,985 training-eligible) | 1,920 | Herald–Archon win probability, Crusader benchmarks |
| Per-minute inventories | for all 15,005 | 1,501 | Aegis, Cheese, Rapier, Gem; Roshan notes |
| Legend–Immortal collection (seeded by match id from OpenDota) | 13,069 | 1,561 | Every-rank model and per-rank benchmarks |
| Second seed (random Crusader matches worldwide) | 1,508 | 214 | Sampling-bias check |

Filters, applied before spending detail calls where possible: patch 7.42/7.42a, All Draft,
ranked or normal, no leavers, at least 15 minutes, and the rank bracket by the lobby's average
rank. Raw JSON is gzipped in a gitignored `data/` folder.

### 3.3 One schema for two sources

STRATZ stores each minute's own value in per-minute arrays; OpenDota stores running totals, with
other differences in buildings, kills and level-ups. Everything is converted into one schema
(STRATZ semantics), with conversion tests on matches parsed by both sources. Tables are Parquet,
queried through DuckDB: `matches`, `players`, `team_minute`, `player_minute`, `events`,
`aegis_minute`.

Two fixes found by checking against the other source:

- OpenDota has no level-up times, so "heroes with level 6" was empty on every OpenDota row.
  Level-ups are now rebuilt from per-minute XP with thresholds fitted on 2,000 STRATZ matches.
  They agree with STRATZ's own level-ups at 99.5% of minute boundaries.
- STRATZ's `towerDeaths` covers every building (towers, barracks, fillers, Ancients), not only
  towers. Buildings are now typed by id, mapped against OpenDota's building names.

Position (1–5) comes from STRATZ when available. Otherwise it is estimated from lane and farm, and
agrees with STRATZ on 96.2% of 30,000 player-games.

## 4. Evaluation protocol and leakage rules

**Splits.** One chronological split over all matches: 19,638 train, 4,208 validation (early
stopping), 4,208 test (the most recent, from 11 Dec 2026 09:55). My 23 games on the patch are
never used for training; they are scored separately.

**Scoring.** Rows within a match are strongly correlated, so metrics are computed at fixed
minutes (5, 10, 20, 30, 40), one row per match. 95% intervals come from bootstrapping matches.
Comparisons between two models are paired: both are scored on the same matches, and the bootstrap
resamples the difference.

**Selection.** For model changes, the validation block is split in two by match id: early
stopping on one half, selection on the other. The test block is only reported. This mattered:
recalibration, blends and stacking each looked best on validation and lost on test (sections 5.6
and 5.7).

**Leakage tests** (`tests/test_features*.py`, `tests/test_roshan.py`, `tests/test_respawn.py`):

- Every per-minute feature is recomputed on a match truncated at minute t, and the rows must be
  identical.
- A future event is injected, and it must appear only from the next minute.
- Draft statistics (hero win rates) are out of fold on training matches, so a match's own result
  never feeds its features.
- Inventory snapshots are aligned so that minute m uses the state at 60m seconds (checked on
  1,576 one-time purchases: an item never appears before it was bought).
- "Heroes dead now" uses the death's actual duration only to say whether a hero is dead at that
  moment; time left to respawn would reveal a later buyback and is not used.

## 5. Win-probability model

### 5.1 Formulation

One row per match and minute (826,167 training rows from 19,638 matches); label = Radiant won.
Predictions are flipped to "my team" for the page. Baseline (from SPEC): logistic regression on
gold lead and minute.

### 5.2 Features

39 features, all from Radiant's side, using only data up to minute t. Full list with windows
and leakage reasons: [FEATURES.md](../FEATURES.md).

| Group | Examples |
|---|---|
| Leads | gold lead, XP lead, kill difference, gold lead relative to total networth |
| Trajectory | change over the last 1, 3, 5 and 10 minutes; biggest and smallest lead so far |
| Heroes dead now | dead heroes per side and their networth |
| Economy shape | richest hero and top-two cores per side; Black King Bars and finished big items |
| Buildings | tier 1–3 towers, tier-4 towers and barracks lost per side |
| Items held | Cheese, Rapier and Gem (unknown when there is no inventory data) |
| Draft | sum of shrunk hero win rates per side (out of fold), and late-game lean of the draft |
| Time | the minute |

**Model:** LightGBM with extra-randomized trees and monotone constraints on the leads and
buildings, so the curve can't move the wrong way when a team gets richer (non-physical wiggles
would create fake key moments).

### 5.3 How it got here

| Version | Change | Effect (test log loss, paired) |
|---|---|---|
| v1 | Game state only (leads, kills, buildings, trend) | Beats the baseline at every minute |
| v2 (D18) | + draft strength (shrunk, out-of-fold hero win rates) | about −0.010; the biggest single gain |
| v3 (D20) | Building types instead of one mixed count | about 0; kept because it is the correct definition |
| v5 (D22) | Extra-randomized trees + lead trajectory + held items | extra trees −0.0042 [−0.0059, −0.0025]; trajectory −0.0017 [−0.0029, −0.0005] |
| every rank (D46) | Trained on Herald to Immortal (28,054 matches) instead of Herald–Archon | Better calibrated at Legend+; no change at Herald–Archon (5.5) |

A learning curve at v3 (2.6k → 5.2k → 10.5k training matches) moved test AUC by at most 0.005, so
more data of the same kind was not the lever: new information was.

### 5.4 Results on the test block

Production model `winprob_20261218_114552`, 4,208 test matches:

| Minute | Log loss [95%] | AUC | Brier | Calibration error | vs logistic baseline | vs STRATZ's curve (1,808 matches) |
|---|---|---|---|---|---|---|
| 5 | 0.652 [0.644, 0.660] | 0.660 | 0.230 | 0.011 | −0.014 [−0.020, −0.009] | −0.009 [−0.019, +0.001] |
| 10 | 0.618 [0.607, 0.630] | 0.716 | 0.215 | 0.015 | −0.011 [−0.017, −0.006] | −0.015 [−0.026, −0.004] |
| 20 | 0.513 [0.499, 0.530] | 0.823 | 0.172 | 0.009 | −0.015 [−0.021, −0.009] | −0.013 [−0.024, −0.003] |
| 30 | 0.417 [0.399, 0.433] | 0.888 | 0.136 | 0.009 | −0.013 [−0.020, −0.007] | −0.015 [−0.027, −0.002] |
| 40 | 0.391 [0.368, 0.413] | 0.903 | 0.127 | 0.021 | −0.024 [−0.035, −0.015] | −0.049 [−0.070, −0.031] |

"vs" columns: paired log-loss difference, ours minus the other model; negative means ours is
better.

![Model report: test table with intervals](images/model-report.jpg)

**Against STRATZ.** STRATZ publishes its own win-chance curve for some matches; it is stored but
never used as a feature. On the same 1,808 test matches, our model has lower log loss at minutes
10 to 40 (intervals above). At minute 5 the interval includes zero. By rank, the minute-40
difference holds for Herald–Archon (−0.035), Legend, Ancient and Divine; at minutes 10–30 it
comes from Divine (−0.03 to −0.04); for Herald–Archon alone the intervals at minutes 5–30
include zero. An earlier version of the README claimed more than the paired test supported; it
was corrected (D36), and `stratz_benchmark` now saves the paired test on every retrain.

**My own 23 held-out games:** log loss 0.69 at minute 5, falling to 0.24 at minute 40.

**Calibration.** Predicted and observed win rates line up at minutes 10, 20 and 40
(calibration error 0.009–0.021).

![Calibration curves and what the model relies on, by minute](images/calibration-shap.jpg)

### 5.5 One model for every rank (D46)

The first models were trained on Herald–Archon only. Scored on the Legend–Immortal collection,
they transferred well from minute 20 on but were overconfident early at higher ranks (minute-5
calibration slope 0.58 at Divine, where 1 is ideal). The likely cause: the draft feature was built
from Herald–Archon hero win rates.

Retrained on every rank, with one time split, and compared with a Herald–Archon-only model on the
same split and the same test matches:

| Rank | Test matches | Calibration slope, minute 5 (old → new) | Log loss change, minute 5 [95%] |
|---|---|---|---|
| Herald–Archon | 1,830 | 0.96 → 0.98 | −0.0001 [−0.0012, +0.0011] |
| Legend | 551 | 0.76 → 0.91 | −0.0023 [−0.0079, +0.0034] |
| Ancient | 645 | 0.88 → 1.04 | −0.0003 [−0.0056, +0.0047] |
| Divine | 829 | 0.58 → 0.72 | −0.0066 [−0.0113, −0.0017] |
| Immortal | 353 | 1.03 → 1.29 | −0.0009 [−0.0082, +0.0065] |

Across all ranks, minute 5 improves by −0.0018 [−0.0035, −0.0002]. Herald–Archon, where most of
my games are, doesn't change at any minute. Divine stays a little overconfident early, and the
public page says so for Divine games.

Tried and rejected in the same study:

- **Rank as an input:** changed log loss by less than 0.005 at every rank and minute. The game
  state already carries what rank would add.
- **Rank-aware recalibration** (10 parameters, fitted on validation): made test worse by 0.002
  to 0.005. Validation weeks and test weeks differ enough that anything fitted on validation
  beyond early stopping didn't carry over.

### 5.6 What didn't work

Each with its numbers in [DECISIONS.md](../DECISIONS.md):

| Idea | Result | Decision |
|---|---|---|
| Hero one-hot columns | no gain | D15 |
| Hero synergy and counter pairs | no signal (AUC 0.49 / 0.51 alone); pair noise at ~15 games is ±13 points against real effects of a few points | D19 |
| Weighting rows by 1/minutes | slightly worse at every minute | D18 |
| Match rank as a feature | no effect | D20, D46 |
| Draft statistics from the latest patch only | validation worse by 0.002–0.004 | D20 |
| Hyperparameter search (17 trials) | no better than defaults | D20 |
| Roshan and Aegis features | ±0.0004; the side that takes Roshan is usually already ahead, and the Aegis shows up in networth | D21 |
| Monotone constraints off | validation worse | D22 |
| Bagging, lower learning rate, logistic blend | about 0 | D22 |
| Respawn time and buyback cooldown | 0.001–0.002 late-game gain; real but tiny, kept as feature set `v6` | D33 |

### 5.7 Foundation-model benchmark: TabPFN (D29–D31)

TabPFN v2 is a pretrained tabular foundation model: no training on our data, just a context of
labelled rows. Its pretraining covers up to 10,000 context rows, so it got one context per
minute (10,000 training matches at that minute). These numbers are from the earlier
Herald–Archon model and its test block.

- **Level with LightGBM on equal data.** Test log loss 0.646 / 0.616 / 0.527 / 0.430 / 0.377,
  within 0.006 of production. LightGBM fitted on exactly the same per-minute rows scores about
  the same. LightGBM's edge in production comes from using every minute of every match.
- **Tuning** (D30): stacking TabPFN on LightGBM's out-of-fold prediction closed most of its
  minute-30 gap and won on validation. On test, no variant beat LightGBM, and recalibration
  fitted on validation made test worse.
- **Mixing has a ceiling** (D31): the two models' logits correlate 0.97–0.99. Even blend weights
  chosen by looking at the test answers would gain at most 0.003, below what the test block can
  resolve.
- **Not adopted:** about 100× slower, needs its own process (PyTorch and LightGBM crash together
  on macOS), and it would lose the exact TreeSHAP explanations.

The conclusion that shaped later work: the limit is information, not the model family. At
minute 30, the side the model gave over 70% still lost 9.4% of 2,168 test games. Further gains need
new inputs, not new learners.

### 5.8 Transfer checks

- **Another region (second seed, D26).** SPEC asked to check the crawl, which starts from my
  games, against a separately seeded one. A second crawl was seeded from 200 random Crusader All
  Draft matches on OpenDota, spread over the patch, skipping every player the main crawl knew
  (1,508 matches, none shared, 214 STRATZ calls):

  | | Main crawl (from my games) | Second seed |
  |---|---|---|
  | Region | 89% Southeast Asia | spread worldwide (SEA 2%) |
  | Ranked lobbies | 40% | 97% |
  | Kills by 20:00 | 31.4 | 36.8 (standardised difference +0.6) |
  | Duration, average rank, Radiant win rate, networth lead at 10 and 20 | similar | standardised difference ≤ 0.17 |
  | Hero pick rates | | correlation 0.89 with main |

  The model never saw these matches and scores about as well on them:

  | Minute | Log loss, second seed [95%] | Log loss, own test | AUC, second seed | AUC, own test |
  |---|---|---|---|---|
  | 5 | 0.642 [0.628, 0.658] | 0.652 | 0.683 | 0.660 |
  | 10 | 0.606 [0.589, 0.624] | 0.618 | 0.736 | 0.716 |
  | 20 | 0.523 [0.496, 0.551] | 0.513 | 0.818 | 0.823 |
  | 30 | 0.426 [0.398, 0.453] | 0.417 | 0.883 | 0.888 |
  | 40 | 0.397 [0.363, 0.429] | 0.391 | 0.898 | 0.903 |

  At every minute the own-test value is inside the second seed's interval.
- **Another source (OpenDota, D37).** On 149 test matches read from OpenDota instead of STRATZ
  (measured with the earlier Herald–Archon model), the paired log-loss difference was under
  0.003 at every minute and no interval excluded zero. That made a public demo on OpenDota data
  possible.

## 6. Explaining a game: key moments and TreeSHAP

### 6.1 Key moments

The three largest swings in my team's win chance, at least 3 minutes apart, at least 5 points.
Each is annotated with what happened around it: team fights, pick-offs, buildings, Roshan, and
big items finished.

I reviewed 10 games on the page (30 moments, Useful / Not useful buttons): **23 useful (77%,
Wilson 95% interval 59–88%)**. Team fights were 19 of 20 useful, pick-offs 4 of 9. Moments in
the first 10 minutes were 1 of 6, later ones 22 of 24. The early misses were small swings with
little behind them, including a 9-point swing at minute 1 with no event at all: the model
moving off its draft-only estimate.

Rule change (D27): before minute 10 a swing must be at least 15 points. On the reviewed games
this drops the 5 early misses and keeps every useful moment, so 23 of the 25 reviewed moments
still shown are useful (92%). The rule was chosen after seeing these answers, so 92% is
optimistic.

**The honest number: 70%.** I reviewed 10 more games after the rule was set. On those, **19 of
27 turning points were useful (70%, 95% interval 52–84%)**. That is the hit rate of what the
page shows, measured on games no rule was built from.

**A rule that failed its test (D49).** After 4 of those games, all 4 misses were small
pick-offs, and across the 14 games team fights were 23 of 25 useful against 5 of 10 for
pick-offs. So I set a rule, committed it before reviewing more, and wrote down the test in
advance: a swing with no team fight needs at least 20 points. On the games it came from it
raised the rate from 80% to 89%. On the next 6 games it failed. While the test ran, the Coach
page also showed the swings the rule hid, for review without knowing which way the result
should go. Those hidden swings were useful 4 of 5 times, the moments shown under the rule 7 of
12, and on the same games the old rule alone scored 11 of 15. The rule was reverted. The pattern
it was built on came from the same games and didn't hold on new ones: an example of why the
test block, and here a pre-registered review, only ever confirms.

### 6.2 What the model reacted to (D28)

LightGBM's built-in TreeSHAP gives exact per-feature contributions to each minute's log-odds.
For a swing from minute t−1 to t:

1. Take the difference in contributions between the two minutes, flipped for Dire, so positive
   always means "toward my team".
2. Sum features into 9 readable groups: gold lead, XP and levels, kills, heroes dead now,
   buildings, big items, Roshan, draft, game time. A test fails if any model feature lands in
   "Other".
3. Spread the swing in probability points over the groups in proportion to the log-odds parts.
   The parts add up exactly to the swing shown (tested).

![Turning points with what the model reacted to](images/coach-turning-points.jpg)

The page reads it as a sentence: "Mostly the gold lead (+17 of +28 points), then XP and levels
(+6); buildings pulled the other way (−1)". The label says what the *model* reacted to, not
who caused it. Cost: under 0.1 s per game.

**Globally** (share of mean |SHAP| on the test block), the gold lead carries 46–57% at every
minute. The draft falls from 30% at minute 5 to 10% at minute 40, and buildings rise from 2% to
21%.

## 7. Coaching: benchmarks, shrinkage and suggestions

### 7.1 Measures

Per role, against winning players on the same hero and position at the same rank:

- Wards: observers and sentries by 10:00 and 20:00, time of the first observer.
- Survival: deaths before 10:00 and 20:00.
- Impact: kill participation.
- Lane: last-hit and XP lead over the lane opponent at 10:00, last hits at 10:00.
- Items: time to finish the hero's key item (the big item winners on that hero most often
  finish first).

### 7.2 Two-level shrinkage (D23)

My 23 games are spread over 14 heroes and all five positions, so raw per-hero averages are
mostly noise. Each game's measure becomes a z-score against winners on that hero and position.
Then a normal-normal model:

- game z ~ N(θ_hero, σ²)
- θ_hero ~ N(θ_role, τ²_hero): each hero is pulled toward my habit in that role
- θ_role ~ N(0, τ²_role): my role habit is pulled toward the winners' average (0)

σ² and τ² are estimated by method of moments from Crusader players with at least 3 games
(Var(player mean) = τ² + σ²/n). Ward habits turn out to be the most player-specific, lane leads
the least. τ²_hero is floored at 0.1 after one case where two early Force Staffs on Silencer were
reported as "late" because of the support-wide habit.

The posterior gives "how likely am I really behind". A gap is reported only when that is at least
80% **and** my own raw average is on the worse side.

### 7.3 Suggestions (D34, D35)

![Focus suggestions on the Coach page](images/coach-focus.jpg)

- **Focus:** at least 80% likely behind (up to 3).
- **Worth watching:** 65–80% likely behind (up to 3).
- **Keep doing:** at least 80% likely ahead (up to 3).
- **From this game:** single-game notes, labelled as notes rather than habits.

Each is phrased as a target ("Target: at least +0, the average of winning Crusader offlane
players on Abaddon. Your estimate is −7."), with how sure the estimate is and,
from section 8, roughly what the gap is worth. Hero-specific suggestions are on the Coach page;
the Habits page pools each role across heroes.

A 0–100 "game score" was rejected: it would blend measures with no tested link to winning.

![Habits page: top focus across roles](images/habits.jpg)

### 7.4 Ward map (D43)

Counting wards ignores where they go. Both sources store ward positions on the same grid, so
winners' observer and sentry positions are counted on 4×4-cell squares per side, position and
stage (before 10:00, 10:00–20:00, after 20:00). The map shows where winners ward and circles
their busiest squares, the fewest holding half of their wards, with my wards on top. The map
itself is drawn by us from the data (lanes from where deaths cluster, the river from where
observers line up); no game art.

![Ward map: winners' observer spots with my wards on top](images/ward-map.jpg)

## 8. Which habits matter: double machine learning

### 8.1 Why a separate model

The benchmarks say how far I am from winners, not which gaps matter, and winners die less partly
*because* they are winning. The win-probability model can't answer this either: it sees the gold
lead, and good last-hitting matters *through* the gold lead. Once the lead is an input, last hits
look worthless. So the habit model adjusts only for what is fixed before the game starts, and
leaves game state out on purpose (adjusting for it would be a "bad control").

### 8.2 Method (D47)

Partially linear model (Chernozhukov et al., 2018), per role and measure:

- won = θ · measure + g(X) + error
- measure = m(X) + error

X = rank, position, side, hero, patch, draft strength (from the player's side). θ, the effect of
one step of the measure on win chance, is what we want.

1. LightGBM model A predicts the result from X (classifier, 250 trees, at least 100 games per
   leaf).
2. LightGBM model B predicts the measure from X (regressor, same settings).
3. Both are fitted out of fold: 5 folds grouped by match, so teammates and opponents of a game
   never straddle folds, and no game is predicted by a model that saw it.
4. θ = the slope of the result's leftover on the measure's leftover. Standard errors are
   clustered by match.

Data: 280,540 player-games in 28,054 matches, Herald to Immortal, my games excluded.

### 8.3 Checks

- **Placebo:** each estimate is repeated with the measure shuffled. All placebos are within ±0.3
  points of zero.
- **Stability:** the older and newer halves of the data agree within 1.5 points.
- **Adjusted vs unadjusted:** shown side by side. Key-item timing changes most (carry: +2.1
  unadjusted, +6.8 adjusted), because which item a hero buys, and how long it takes, depends on
  the hero.
- **Simulation** (`tests/test_impact.py`): on data with a known effect and a confounder, the
  adjusted estimate recovers the effect and the unadjusted one doesn't.

### 8.4 Results

Points of win chance per step, 95% interval (* = measured after 10:00, partly a result of how the
game went):

| Role | Largest | Others |
|---|---|---|
| Support | 1 fewer death before 10:00: **+3.6** [3.4, 3.8] | 1 more observer by 10:00 +0.6; 1 more sentry by 10:00 +0.3; key item 5 min sooner* +1.5; 10 points more kill participation* **−1.9** |
| Offlane | 500 more XP of lead at 10:00: **+6.2** [5.9, 6.4] | 10 more last hits of lead +5.7; 1 fewer death before 10:00 +4.3; key item 5 min sooner* +4.2 |
| Mid | 10 more last hits at 10:00: **+6.3** [5.9, 6.7] | last-hit lead +5.7; 1 fewer death before 10:00 +5.5; XP lead +4.5 |
| Carry | key item 5 min sooner*: **+6.8** [6.2, 7.5] | 10 more last hits at 10:00 +6.7; last-hit lead +5.8; 1 fewer death before 10:00 +5.1 |

![Habit effects table on the Model report page](images/habit-effects.jpg)

Support kill participation goes the other way. That is mostly arithmetic: when a team gets few
kills, the support is in most of them. Measures with a clear negative effect are never offered
as goals.

### 8.5 How the app uses it

Estimated gain = effect per step × my gap in steps, for clear effects only. Focus and watch goals
are ordered by this gain, and a sentence is shown when it is at least 0.5 points: "In similar
games (same rank, hero and draft strength), a gap this size went with about +4.2 points of win
chance."

**What it isn't:** an adjusted association, not proof of cause. It doesn't adjust for a player's
other skills (someone who dies less early may also position better in fights). The page says
"went with", not "will give you".

## 9. The product

### 9.1 Pages

| Page | What it shows |
|---|---|
| **Coach** | For each of my games: a short read of the game, win chance by minute, three turning points with events and SHAP drivers, review buttons, focus on that hero, this game against winners, ward map |
| **Habits** | Suggestions that hold across heroes, per role, with a weekly trend of my biggest gaps next to my win rate |
| **Analyse a match** | Any match by id, or a visitor's recent games by account; one game, or habits across their parsed games |
| **Model report** | Test metrics with intervals, calibration, SHAP reliance by minute, every-rank comparison, habit effects, every experiment, second-seed check |

### 9.2 Public demo (D38–D45, D48)

<https://dotawise-xdum5ykuyswe3y3hnmddfk.streamlit.app> runs the same app in public mode: only "Analyse a match" and
"Model report".

![Public demo: find a game by account](images/public-account.jpg)

- **OpenDota only, never STRATZ:** visitors must not spend my token's budget. One shared client
  behind a lock keeps all visitors under 54 calls a minute.
- **Compared at the match's rank:** one benchmark per medal, Guardian to Immortal. Herald games
  (too few) use Guardian, and the page says so.
- **Parsing:** an account lookup asks OpenDota to parse recent unparsed games (13 s apart, 60 per
  hour in total) and shows a live status per game: Ready, Parsing, Couldn't parse.
- **Habits across games:** a visitor's parsed games, compared at their most common rank and
  pooled per role with the same shrinkage, top focus across roles first.
- **Privacy:** players are shown by hero only; account lookups are never written to disk.
- **Small bundle, no data:** the hosted app downloads a 2 MB release asset holding the model,
  per-rank peer statistics (means, spreads, counts) and report files. It checks the sha256
  before loading, because the model is a pickle. No match, player or raw API data is published.
- **Hot reload:** the hosting service pulls new commits into a running server without
  re-importing modules. The entry point fingerprints the source and bundle files and clears
  stale modules and caches when they change (D44).

![Public demo: habits across a visitor's games](images/public-habits.jpg)

### 9.3 Automation

- **Post-match job** (hourly, launchd): parse requests, sync my games, rebuild tables if there is
  new data, fetch inventories, check the patch, write a Markdown report per game, and optionally
  post it to a private Discord channel. A quiet run takes about 13 s and 3 STRATZ calls.
- **Patch drift** (D24): a letter patch (7.42b) joins the active patch; a new major patch
  (7.43) switches the active patch, starts a fresh crawl and retrain, and the page warns until
  that finishes.

## 10. Engineering

| | |
|---|---|
| Stack | Python 3.11+ (models trained on 3.12), uv, polars, pandas, DuckDB, Parquet, LightGBM, scikit-learn, Streamlit, Plotly |
| Layout | All logic in `src/dotawise/` (about 8,400 lines); `scripts/` are thin entry points; `views/` are page scripts |
| Tests | 197 pytest tests (about 3,000 lines), including leakage, conversion, rate limiter, crawler resume, SHAP additivity, double ML on simulated data, and the public page with a stand-in OpenDota |
| CI | GitHub Actions: ruff and pytest on Python 3.11 and 3.12, with no data and no token |
| Secrets | `STRATZ_TOKEN` from the environment only, never printed or logged; `.env` is gitignored |
| Reproducibility | Models record their feature set, patch, training ranks and split; the Model report rebuilds the test block from that metadata |

Key modules: `stratz` and `ratelimit` (client and limiter), `crawl`, `normalize` (one schema),
`features` and `draft`, `winprob` and `pipeline` (training and evaluation), `moments` and
`explain` (key moments, TreeSHAP), `benchmarks` (shrinkage), `impact` (double ML), `wards`,
`coaching` (all page wording), `public` (OpenDota demo).

## 11. Limitations and bias

- **Sampling.** The main crawl starts from my games, so it leans to Southeast Asia and normal
  lobbies. The second seed shows the model transfers; the benchmarks describe my own server,
  which is the comparison I want.
- **Correlation, not cause.** Key moments mark where win chance moved; any of ten players can
  move it. Benchmarks compare with winners, and winning produces some of those numbers. The
  habit estimates adjust for what is fixed before the game, not for a player's other skills.
- **Small samples.** 23 of my games on this patch across 14 heroes. Shrinkage keeps claims
  honest but makes them slow to appear.
- **Missing data.** No ally positions over time (that needs replay playback data), so no "died
  with no ally nearby"; no stun data. The Legend–Immortal tables have no inventory snapshots.
- **Key-moment usefulness is one player's judgement.** 20 games reviewed by me: 70% useful on
  the 10 reviewed after the rules were fixed, with a wide interval (52–84%).
- **Patch-bound.** Everything is per patch; a major patch means a new crawl and retrain.

## 12. What I would do next

1. **Better turning points need new information, not new thresholds** (D49): what separates a
   useful moment from a noisy one isn't swing size or fight type at this sample size. Hero
   positions in fights (replay data) or a second reviewer would be the next step.
2. **New inputs, not new models** (D31): ally positions from replay playback data would allow
   "died with no ally nearby" and better fight features.
3. **Per-rank draft statistics** for the early game at Divine, the one place the model is still
   overconfident.
4. **Track whether practising helps:** the weekly chart tracks habits, but a proper check would
   compare my win rate before and after a habit improves, which needs months of games.
5. **A newer TabPFN** with larger contexts, once its licence step is done, as a benchmark only.

## 13. Appendix: decision index

Every decision is in [DECISIONS.md](../DECISIONS.md) with its numbers. Grouped:

| Area | Decisions |
|---|---|
| Data collection and storage | D1–D6 (crawl state, filters, seeds, stopping rule, rate limits, token), D9, D12, D13, D17, D41 |
| Schema and sources | D7 (one schema), D8 and D16 (STRATZ curve as benchmark only), D14, D37 (OpenDota accuracy) |
| Evaluation | D10 (fixed minutes, bootstrap over matches), D36 (paired STRATZ test), D26 (second seed) |
| Win-probability model | D11, D15, D18–D22, D32–D33, D46 |
| Foundation model | D29–D31 |
| Explanations | D27 (early key moments), D28 (TreeSHAP) |
| Coaching | D23 (shrinkage), D34–D35 (pages and suggestions), D43 (ward map), D47 (double ML) |
| Product and hosting | D24–D25 (patch drift, post-match job), D38–D40, D42, D44–D45, D48 |
