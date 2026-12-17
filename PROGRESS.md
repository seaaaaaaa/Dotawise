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

Data so far
- My 7.42 games: 23 (OpenDota list); 19 parsed on STRATZ + 3 OpenDota-only = 22 usable.
- Dev set: 27 Crusader matches from the feasibility run (not used for training).

Next
- When the 15k crawl finishes: rebuild tables, retrain, retry hero columns (D15).
- Checkpoint 3: Crusader benchmarks with Bayesian shrinkage, post-match job, patch-drift check
  (incl. second-seed crawl comparison), README.
