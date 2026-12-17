# Decisions

Newest last. Each entry: decision, why, alternatives considered.

## D1 — Crawl state in SQLite, raw details as gzipped JSON batches, tables in Parquet + DuckDB (2026-12-17)
SQLite (WAL) lets the crawler write while other processes (quality report, hourly job) read; DuckDB
allows only one read-write process per file. Raw JSON batches are append-only and re-buildable into
Parquet at any time. DuckDB is used as a query engine over Parquet views, not as the store.

## D2 — Filter on listing fields before spending detail calls (2026-12-17)
The listing query returns patch, mode, lobby and average `rank`, so the pre-match filters run before
the detail fetch. Quality filters that need the full match (leavers, duration, parse completeness)
run after. Both use one implementation (`filters.py`), shared by crawler and table builder.

## D3 — Seeds and priority (2026-12-17)
Seeds are the other players in my 7.42 matches (1 STRATZ call). Players first seen in a Crusader
match are listed before others, to raise the Crusader share needed for benchmarks while keeping
Herald–Archon for win-probability training (SPEC §3).

## D4 — Stopping rule (2026-12-17)
Stop at the target, when the frontier is empty, or when the last 50 listing calls averaged < 5 new
kept matches per call (~10x below the measured ~47).

## D5 — Rate limiting: own sliding windows at 90% + server headers (2026-12-17)
Our windows: 7/s, 135/min, 1,350/h, 13,500/day. Call timestamps are persisted in SQLite, so restarts
don't reset hour/day budgets, and the hourly job shares the same log. Independently, if any
`x-ratelimit-remaining-*` header drops below 10% of its limit, we pause. 429 → honour Retry-After,
else exponential backoff (5 s → 300 s).

## D6 — Token handling (2026-12-17)
`STRATZ_TOKEN` is read from the environment; `config.py` loads a gitignored `.env` into the
environment so scheduled jobs can see it. The token is never printed, logged, stored in state, or
placed in exception messages (tested). urllib3 logging is capped at WARNING.

## D7 — Canonical per-minute schema = STRATZ semantics; OpenDota converted into it (2026-12-17)
STRATZ is the main source (all training data, most of my games), so its values stay untouched and
OpenDota (fallback for a few of my games) is converted. Measured on match 9101296315 in both sources
(see `tests/test_normalize.py`):

| Quantity | STRATZ | OpenDota | Agreement after conversion |
|---|---|---|---|
| Player networth | `networthPerMinute[m]` (level) | `networth_t[m]` | MAE 2–13 gold |
| Team networth lead | `radiantNetworthLeads[m+1]` (extra leading entry) | rebuilt from `networth_t` | MAE 38 gold; one spike of 1,369 at one minute |
| Team XP lead | `radiantExperienceLeads[m+1]` | `radiant_xp_adv[m]` | MAE 115 XP |
| Player XP | cumsum of per-minute deltas, **excludes ~49.1 XP/min passive trickle** | `xp_t[m]` − 49.1·m | < 2% relative |
| Last hits | cumsum of per-minute deltas | `lh_t[m]` | ±1 through min 10; ≤ 4% later |
| Wards / kills | events | logs | ±2 s; OpenDota `kills_log` misses 2 of 93 kills (STRATZ matches the scoreboard) |

Corrections to SPEC §2: (a) not all STRATZ arrays are per-minute deltas — networth is a level; (b)
OpenDota `radiant_gold_adv` is gold *earned*, not networth, so it is not used; (c) STRATZ
`goldPerMinute` disagrees with OpenDota `gold_t` by 1.3–1.7× (hero-dependent) and is not used.

## D8 — STRATZ `winRates` / `predictedWinRates` stored but never used as features (2026-12-17)
They are STRATZ's own model outputs. Useful only as an external benchmark curve in evaluation.

## D9 — Hourly auto_parse via launchd (2026-12-17)
`scripts/launchd/install_autoparse.sh` installs `com.dotawise.autoparse` (StartInterval 3600,
RunAtLoad). OpenDota-only until a token exists; then it skips games STRATZ has already parsed (SPEC
§4.6). Remove: `launchctl bootout gui/$(id -u)/com.dotawise.autoparse` and delete the plist.

## D10 — Win-prob evaluation at fixed minutes, bootstrap over matches (2026-12-17)
Rows within a match are strongly correlated, so metrics are computed at minutes 5/10/20/30/40 (one
row per match) and CIs come from resampling matches. Baseline-vs-LightGBM uses a paired bootstrap.

## D11 — Monotone constraints in LightGBM (2026-12-17)
+1 on networth/XP leads, kill diff, relative lead and Dire towers lost; −1 on Radiant towers lost.
Prevents non-physical wiggles in the curve (which would create fake "key moments").

## D12 — No `playbackData` in the detail query (2026-12-17)
First live run: STRATZ rebuilds `playbackData` from the replay for uncached matches and allows only
one rebuild at a time, so a 10-match batch returned errors and null matches. Nothing used it
(towers come from `towerDeaths`), so it was removed. Roshan timings would need a one-match-at-a-time
fetch if ever wanted.

## D13 — My account is anonymous on STRATZ: ids from OpenDota, details by id (2026-12-17)
STRATZ reports `steamAccount.isAnonymous = true` for 1224782741 and returns an empty match list,
though `match(id:)` still returns full details including my steamAccountId. So `sync_me.py` takes my
7.42 match ids from OpenDota's player listing and fetches STRATZ details by id; the crawl seeds from
those stored matches. Result: 19 of 23 games parsed on STRATZ + 3 OpenDota fallbacks = 22/23 with
per-minute data (was 8 with OpenDota alone). Turning on "Expose Public Match Data" in the Dota
client would let STRATZ list them directly, but is not needed.

## D14 — Table build: parsed beats unparsed; my games skip the rank filter (2026-12-17)
A STRATZ record without a parse no longer shadows a parsed copy (a later STRATZ batch or my
OpenDota fallback). The bracket filter shapes training data only; my games are kept at any match
rank (one of mine is a Legend-average match). 22 of my 23 7.42 games are now usable.

## D15 — Win-prob model: game state only, no hero columns (2026-12-17)
On 3,982 training matches, adding 128 hero indicators did not improve held-out log loss at any
minute and was slightly worse on my games (draft signal is too thin per hero at this size). Revisit
at 15k matches. LightGBM beats the logistic baseline only clearly at minute 5 (paired CI excludes
0); networth lead carries most of the signal.

## D16 — STRATZ `winRates` as external benchmark, scored on the same rows (2026-12-17)
STRATZ `winRates` has one entry per minute (index m = minute m) for ~44% of test matches. Both
models are scored on that subset only. STRATZ is better at minutes 5–10 (likely uses the draft),
equal from minute 20.

## D17 — Crawler writes batch files atomically (2026-12-17)
Write to `.tmp` then rename, so tables can be rebuilt while the 15k crawl runs.
