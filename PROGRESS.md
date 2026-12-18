# Progress

## 2026-12-17 — Day 1

Done
- Repo scaffold (uv, Python 3.12, ruff, pytest); SPEC.md renamed from dota-coach-spec.md.
- STRATZ client + 90%-of-limit rate limiter + resumable, deduplicated crawler with provenance.
- Filters (pre-match at listing, quality after details), shared by crawler and table builder.
- STRATZ↔OpenDota conversion, verified on match 9101296315 (in both sources). See DECISIONS D7.
- OpenDota client + auto_parse ported into `src/`; **hourly launchd job installed and running**.
- Table builder (Parquet + DuckDB views), my-games sync, data-quality report.
- Win-prob features with leakage tests; baseline + LightGBM + bootstrap evaluation (unit-tested on
  synthetic data).
- Key moments (top-3 swings ≥ 3 min apart, annotated with fights/towers/big items, neutral wording).
- Training pipeline (`scripts/train_winprob.py`) and Streamlit page (`src/dotawise/app.py`),
  smoke-tested end to end on the dev set + my 8 OpenDota games.
- 42 tests passing; ruff clean.

Checkpoint 1 — data ready (2026-12-17)
- 5,008 matches crawled in 14 min (627 STRATZ calls); 4,993 training-eligible (Crusader 2,622);
  0 duplicates; report in `data/quality.md`. Crawl to 15k running (`data/logs/crawl_15000.out`).
- Conversion re-checked on 6 matches parsed in both sources (D7 holds).
- Fixes from the first live run: D12 (no playbackData), D13 (anonymous account), D14 (table build).

Checkpoint 2 — minimal version (2026-12-17)
- Baseline vs LightGBM, calibration (ECE) by minute, my 22 held-out games, STRATZ benchmark:
  `uv run python scripts/train_winprob.py`. Results in DECISIONS D15–D16.
- Key moments need a ≥5-point swing. Streamlit page verified with the real model.

Model v2 (2026-12-17)
- Added heroes-dead, networth-spread, level-6, item and draft-strength features; compared four
  configurations on 10.9k matches (`scripts/compare_features.py`); chose state + draft,
  unweighted (D18). App caches now refresh when the model or tables change.
- Hero synergy/counter features built and tested; no signal at this data size, so not in the
  default model (D19). Default retrained on 13.4k matches.

15k crawl done (2026-12-17)
- 15,002 kept in 1,920 STRATZ calls; 14,985 training-eligible (Crusader 7,016, Archon 7,136,
  Guardian 785, Herald 48); 0 duplicates; 23 of my games usable.
- Default model retrained (10,489 / 2,248 / 2,248): beats the baseline at every minute (all CIs
  exclude 0); test AUC 0.660 / 0.716 / 0.813 / 0.883 / 0.910; ECE ≤ 0.031; ties STRATZ winRates
  at 5–20 and beats it at 30–40. My 23 games: log loss 0.674 → 0.248 from minute 5 to 40.

Data so far
- My 7.42 games: 23 (OpenDota list); 19 parsed on STRATZ + 3 OpenDota-only = 22 usable.
- Dev set: 27 Crusader matches from the feasibility run (not used for training).

Model v3 (2026-12-17)
- Learning curve flat beyond ~2.6k matches. Tried building types, match rank, latest-patch draft
  stats and a 17-trial LightGBM search; only building types (replacing the mixed building
  counts) kept, for correctness (D20). Roshan needs STRATZ playbackData: not tried.
- Token re-added 21:45.

Roshan (2026-12-17)
- Per-minute inventories for all 15,005 matches (`scripts/enrich.py inventory`, 1,501 calls);
  Aegis/Roshan features built and tested; no model gain even on Aegis rows (D21), so the default
  stays `v3_norank`. Roshan kills and towers-vs-barracks now appear in key-moment notes.
- The post-match job must also fetch inventories for new games (enrich runs mine first).

Next
- Checkpoint 3: Crusader benchmarks with Bayesian shrinkage, post-match job, patch-drift check
  (incl. second-seed crawl comparison), README.

Model v5 (2026-12-17)
- Default `--features v5` with LightGBM `extra_trees`. Test log loss improved at every minute
  (minute 40: 0.378 → 0.372); beats STRATZ's own win-rate curve at minute 40 (paired test, D36).
- Selection protocol for model changes: early stop on half of validation, select on the other half.

## Checkpoint 3 — coaching, automation, docs (2026-12-17)
- Positions: STRATZ position, else lane + last-hit heuristic (96.2% agreement), flagged.
- Benchmarks vs Crusader winners on the same hero and position (7,016 Crusader matches): wards,
  first ward, deaths, kill participation, lane leads at 10:00, key-item timing; two-level
  shrinkage (D23); biggest gap per hero on the page and in reports.
- Weekly habits chart (support/offlane) with win rate; key-moment review buttons and hit rate.
- Post-match job `scripts/post_match.py` (D25): quiet run ~13 s; reports in data/reports/.
  Installed 2026-12-18 as launchd agent com.dotawise.postmatch (hourly); the separate
  auto_parse agent is retired. Sub-steps run with the job's own interpreter (launchd has no uv
  on PATH).
- Patch drift (D24): live check works (7.42a, id 192, nothing to do); refresh pipeline tested
  by unit tests (letter vs major patch, new crawl round).
- README written. Second-seed bias check (D26): main sample is 89% SEA; model log loss on 1,508
  unseen worldwide matches is within 0.01 of its own test block except minute 40 (0.399 vs 0.372).
- Open: the 20-game key-moment review is mine to do on the page.

Key-moment review (2026-12-18, 10 of the 20 games SPEC asks for)
- 23 / 30 moments useful = 77% (Wilson 95% CI 59–88%).
- By kind: team fights 19/20, pick-offs 4/9, no fight 0/1.
- By time: minute ≤ 10 1/6, later 22/24. Size: median swing 19 pts useful vs 14 not useful.
- 5 of the 7 "not useful" moments are in the first 10 minutes (minutes 1, 3, 4, 9, 10); the minute-1
  swing had no event at all, so it comes from the model moving off its pre-game estimate.
- Change (D27): early swings need 15 points. Reviewed games: 5 misses dropped, 23 useful kept,
  5 new later moments shown (unreviewed). Next: review the other 10 games for an unbiased rate.

## Explanations, model report, CI (2026-12-18)
- SHAP drivers per key moment (D28): `explain.py` (grouped TreeSHAP from LightGBM's
  `pred_contrib`), `pipeline.score_and_explain`, `KeyMoment.drivers`; shown on the Coach page
  and in post-match reports ("What moved the model"). 5 new tests: exact additivity, Dire sign
  flip, attribution to the one feature that changed, every feature grouped.
- On my 23 games: 68 moments, top driver gold lead 53, XP 10, buildings 3, dead heroes 2.
- App split into two pages (`st.navigation`): Coach, and Model report (test metrics with CIs,
  calibration, SHAP reliance by minute, experiment ledger, second-seed bias check).
  `scripts/bias_check.py` now saves `data/reports/bias_check.json` for that page.
- Fix: `.gitignore` had `data/`, which also hid `src/dotawise/data/constants.json` (hero/item
  names). A fresh clone failed 40 tests. Now `/data/`; constants are committed.
- GitHub Actions CI: ruff + pytest on Python 3.11 and 3.12, no data and no token needed;
  100 tests pass on a clean copy without `data/`.

## TabPFN benchmark (2026-12-18)
- `foundation.py` (per-minute TabPFN contexts, logit blend, weight chosen on validation) with 5
  tests using a fake classifier, so CI needs no torch. `scripts/tabpfn_benchmark.py`; TabPFN in
  a child process (torch + LightGBM segfault together on macOS). Optional uv group `tabpfn`.
- Result (D29): TabPFN v2 with 10k-match contexts is level with LightGBM on equal data, within
  0.006 of production (worse at minute 30), blend no significant gain on test. Not adopted;
  shown on the Model report page. Newer TabPFN needs the user's licence login.
- Tuning (D30): `scripts/tabpfn_tune.py`, `winprob.out_of_fold` (tested: no row is predicted by
  a model that saw its match), `foundation.PerMinuteCalibrator`. Stacking won validation; on test
  nothing beats production LightGBM; recalibration fitted on validation hurt test. Closed.
- Data check for new inputs (D32): respawn timing stored for all deaths; buyback/gold on hand
  only via per-match replay rebuilds (1 match per call). 3 STRATZ calls used.
- Respawn/buyback features (D33): `respawn.py`, 6 leakage tests, feature set `v6`. Late-game gain
  ~0.001–0.002 (significant on validation, same direction on test); production stays v5;
  replay fetch for gold on hand not worth it.

## Coach page redesign (2026-12-18)
- Coach page rewritten (D34): game summary and four headline numbers, turning-point cards with a
  plain "What the model reacted to" sentence (exact SHAP list in a popover), one focus for the
  next games, this game vs winning Crusader players, details in expanders. Review buttons and
  their saved verdicts unchanged.
- `coaching.py` holds all the wording, with 12 tests (sign handling, comeback/slip, never
  crossed 50%, number formats, "no data" rows, no blame words). Checked on 6 real games through
  Streamlit's agent API; no warnings in the server log.

## More suggestions and a Habits page (2026-12-18)
- Suggestions in tiers (D35): focus, worth watching, keep doing (up to 3 each, from shrunk
  estimates) and "from this game" notes. Coach page keeps the hero-specific ones; the new Habits
  page gathers the hero-independent ones per role, top focus across roles, and the weekly trend.
- New: `benchmarks.rank_gaps` / `rank_strengths`, `coaching.suggestions` / `this_game_notes`,
  `ui.py`, `appdata.py` (shared cache), `views/habits.py`. 15 coaching tests; 128 tests in all.
  Both pages checked through the agent API and in the browser; no warnings.

## STRATZ claim corrected (2026-12-18)
- Paired test against STRATZ's own curve (D36): significant at minute 40 only. README and the
  Model report now claim only that; the report shows the paired difference with its interval.
  `pipeline.stratz_rows` + paired deltas in `stratz_benchmark`; `scripts/stratz_paired.py`.

## OpenDota accuracy check (2026-12-18)
- `source_check.py` + `scripts/opendota_check.py` (D37): 149 test matches scored from STRATZ and
  from OpenDota; no significant accuracy difference at any report minute, win chance moves
  0.5–1.0 points on average. Results on the Model report page.
- OpenDota level-ups rebuilt from XP (`normalize.LEVEL_XP`, `levels_from_xp`); `lvl6_diff` no
  longer null for OpenDota games. OpenDota client now at 54 calls/minute (90% of 60).
- Coverage before parse requests: 5%. 469 OpenDota calls, 0 STRATZ calls. 6 new tests.

## Public demo page (2026-12-18)
- "Analyse a match" page (D38): paste any match id or link; OpenDota fetch, parse request when
  needed, hero choice, story, curve, turning points with SHAP reasons, this game against winning
  Crusader players. Also in the private app.
- `public.py` (input parsing, warnings, shared rate-limited client, schema), `Benchmarks.save` /
  `load` / `match_players`, `scripts/export_public.py` (2.6 MB bundle), `DOTAWISE_PUBLIC=1`.
- Model report runs from the bundle (saved SHAP reliance table). 12 new tests; checked public
  and private apps with the agent API and in the browser.
- Hosting prepared (D39): `deploy/` entry point with pinned requirements, bundle on a GitHub
  release with a checked sha256, cache pruning. Tested from a clean Python 3.12 install of only
  `deploy/requirements.txt`: download, checksum, analysis and model report all work. 3 new tests.

## Account lookup on the public page (2026-12-18)
- "Your account" on Analyse a match (D40): friend id or profile link → last 20 All Pick games →
  pick one, hero chosen automatically. Clear messages for unknown accounts, hidden match data and
  Steam custom-URL links. Account lookups never touch the disk cache.
- `public.parse_account`, `recent_games`, `SharedOpenDota.recent_matches` / `account_status`,
  `OpenDota.request(store=False)`. 18 new tests (169 in total). Checked in the hosted entry point
  with the agent API and in the browser.

## Legend to Immortal collection (2026-12-18)
- `scripts/high_rank.py` (D41): Legend+ match ids from OpenDota's explorer by average rank, STRATZ
  details, own data folder `data/high_rank/`, shared STRATZ budget, resumable.
- Collected 13,069 Legend+ matches (2,144 Immortal) in 1,561 STRATZ calls; tables in
  `data/high_rank/tables`.
- `scripts/rank_check.py`: current model by rank. Close to its own test block at every rank;
  overconfident early only at Divine (slope 0.72 at minute 5). Details in D41.
- `DOTAWISE_MEDALS` bracket setting; detail step fills pre-match facts for seeded matches. 2 new
  tests (171 in total).

## Comparison at the match's rank (2026-12-18)
- Public Analyse page compares with winners at the match's average medal, Guardian to Immortal
  (D42); private Coach page unchanged (Crusader).
- `Benchmarks.fit(medal=…)`, `fit_by_medal`, `nearest_medal`, `public.average_medal_number`
  (Immortal when most players are), per-medal benchmarks in the bundle. 6 new tests (174 in
  total). Checked an Immortal and an Archon match in public mode and the private Coach and Analyse
  pages with the agent API.

## Ward map (2026-12-18)
- Coach and Analyse a match show a ward map (D43): winners' ward spots at the comparison rank, on
  the player's side and position, per ward type and stage, with the player's wards on top
  (filled = in the winners' busiest spots). Drawn schematically; no game art.
- `wards.py` (spots, busiest squares, summary, map), stored with each benchmark; public bundle
  rebuilt (1.8 MB), `deploy/bundle.json` now points at release
  `bundle-winprob_20261217_162041-wards` (not published yet). 6 new tests (180 in total). Checked
  in the browser (dark and light) on the private Coach page and with the agent API in public mode
  (Immortal supports on both sides, an Archon mid).

## Hosted app fix (2026-12-18)
- The hosted demo hit an ImportError after the ward-map push: the server kept the old modules
  loaded. The entry point now drops stale modules and caches when the code or bundle changes,
  and fetches a new bundle when `bundle.json` changes (D44). Reproduced and fixed on a local
  clone without restarting the server.

## Automatic parse requests (2026-12-18)
- Account lookups on Analyse a match ask OpenDota to parse recent unparsed games by themselves,
  (last 30 days), and the list shows Ready / Parsing / Couldn't parse / Not parsed, updating
  itself while parses run (D45). A first 7-day cut was wrong: one of my games parsed at 18 days. Fixed the stale parsed status (10-minute list cache, 1-hour match cache).
- `SharedOpenDota.queue_parses`/`drain`/`asked`, `public.parse_candidates`, status in
  `recent_games`. 7 new tests (187 in total).


## Every-rank model and habit effects (2026-12-18)
- **One model for every rank** (D46): trained on the main crawl plus the Legend–Immortal
  collection (28,054 matches, one time split). Early overconfidence above Archon mostly fixed
  (minute-5 calibration slope Legend 0.76 → 0.91, Ancient 0.88 → 1.04, Divine 0.58 → 0.72), no
  significant change for Herald–Archon. Rank as an input and a rank-aware recalibration were
  tested and rejected. `scripts/rank_model.py`, `scripts/rank_check.py` (now per-rank STRATZ
  comparison), `pipeline.load_all_tables`/`test_block`, `normalize.opendota_rank`.
- **Habit effects** (D47): double machine learning per role and measure on 280,540
  player-games; placebo and time-half checks. Practice goals on Coach and Habits are ordered by
  estimated win-chance gain; goals the estimates contradict (support kill participation) are
  left out. Model report shows both. `src/dotawise/impact.py`, `scripts/habit_effects.py`.

## Public habits across games (2026-12-18)
- Account lookups on Analyse a match can switch to **Habits across games**: the visitor's
  parsed games pooled per role at their most common rank, with top focus across roles first
  (D48). `public.habit_picks`/`habit_medal`/`habit_rows`, `appdata.account_habits`,
  `ui.show_account_habits`. Checked on my account in public mode (20 games, compared at Archon).

## README and project report (2026-12-19)
- README reworked around the live demo and 10 new screenshots (`docs/images/`); long detail moved
  to `docs/REPORT.md`, a full project report (data, evaluation protocol, model iterations,
  explanations, shrinkage, double ML, product, limitations, decision index).

## Key-moment review, 14 games, and the pick-off rule (2026-12-19)
- 4 more games reviewed: 8 of 12 useful (67%); all 4 misses were small pick-offs.
- Rule D49 (swings without a team fight need 20 points) set before the next 6 games, with the
  test and the keep/revert criterion written down in advance. `moments.team_fight`, 3 new tests.
- D49 test, interim (5 of 6 games): 7 of 12 useful (58%); every moment shown was a team fight, so
  the keep/revert criterion has no data yet. Unbiased rate over the 9 games reviewed after a rule
  was set: 15 of 24 (62%).
- D49 test, final (6 of 6 games): hidden swings 4 of 5 useful, shown moments 7 of 12; the D27
  rule alone 11 of 15 on the same games. Rule rejected and reverted. Shipped rule's honest hit
  rate: 19 of 27 (70%) on the 10 games reviewed after it was set. 20 games reviewed in all.
