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
