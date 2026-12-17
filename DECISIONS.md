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

## D18 — Model v2: state + draft features, unweighted (2026-12-17)
On 10.9k matches (7,665 train / 1,642 val / 1,642 test), chosen by validation log loss and
confirmed with paired test bootstraps (`scripts/compare_features.py`):
- State features alone (heroes dead, networth spread, level 6, BKB/big items): ≈ no gain; the
  networth/XP leads already absorb most of a fight's effect by the next minute boundary.
- + draft strength (shrunk, out-of-fold hero win rates and long-game scores): −0.007 to −0.011
  test log loss; significant at minutes 10 and 20. Final model beats the baseline at every
  minute (CI excludes 0 except minute 30) and ties/beats STRATZ `winRates`
  (minute 5–10 tie, 20–40 better). ECE ≤ 0.031 at every minute.
- Weighting rows 1/minutes per match was slightly worse at every minute, so it is off
  (`--weighted` keeps the option).
- My 22 games: +0.01 to +0.03 log loss vs v1, all CIs span 0 → noise at this n; tracked.

## D19 — Hero synergy/counter features built, not used by default (2026-12-17)
Pair residuals beyond the heroes' own win rates (additive logit model, shrunk with 20 pseudo-games,
out-of-fold). On 13.4k matches (8,807 train): ~7,800 same-team and ~7,900 opposing pairs, median
13–17 games each. Alone on val+test they carry no signal (synergy AUC 0.49, counter 0.51, at
k_pair 5/20/80); with them the pre-game draft model's test AUC is 0.562 vs 0.561, and the full
model's test log loss changes by −0.0003 to +0.0017 (all CIs span 0). Real pair effects are a few
points; sampling noise per pair at ~15 games is ±13 points. Kept as `--features pairs` (tested) for
a much larger crawl; the default stays `full`.

Default model retrained on 13.4k matches: test AUC 0.662 / 0.719 / 0.824 / 0.892 / 0.910 at
minutes 5/10/20/30/40, ECE ≤ 0.027; ties STRATZ `winRates` at 5–10, better from 20.

## D20 — Model v3: building types; rank, patch-only draft and tuning rejected (2026-12-17)
STRATZ `towerDeaths` covers every building, not only towers: npcIds 16–24/26–34 towers tier 1–3,
25/35 tier 4, 36/37 fillers, 38–43/44–49 barracks, 50/51 Ancients (Radiant/Dire), mapped against
OpenDota building names on 5 matches parsed by both; `isRadiant` = owner (checked on 411k rows).
OpenDota buildings now map to the same ids (`normalize.od_building_npc`).
Learning curve first: 2.6k → 5.2k → 10.5k training matches changes test AUC by ≤ 0.005, so more
data of the same kind is not the lever. Then, chosen on validation (`compare_features.py`):
- Building types *replacing* the all-buildings counts (`v3_norank`, now default): validation
  identical, test −0.000 to −0.001; kept because it is the correct definition (no fillers).
  Building types *added* on top: slightly worse.
- Match rank: no effect (lobbies are almost all Crusader/Archon). Not used.
- Draft statistics from the latest patch (7.42a) only: validation worse by 0.002–0.004 (30% less
  draft data outweighs freshness). Not used; `--draft-patch latest` kept.
- LightGBM settings: 17-trial random search on validation, mean log loss 0.4984–0.4996 vs
  0.4985 for the defaults. Defaults kept (`scripts/tune_lgbm.py`).
- Roshan/Aegis: Roshan items never appear as purchases, so only STRATZ `playbackData` has them
  (one match per call). Not tried yet.
Final (test, 2,248 matches): AUC 0.661/0.717/0.813/0.883/0.910, ECE ≤ 0.027, beats baseline at
every minute, ties STRATZ `winRates` at 5–10 and beats it from 20.

## D21 — Roshan from per-minute inventories: collected, not in the model, used in notes (2026-12-17)
`playbackData.roshanEvents` has Roshan's HP but not who killed him, and is fetched one match per
call. Instead, `stats.inventoryReport` (per-minute inventory snapshots, 10 matches per call) shows
which side holds the Aegis (item 117). Snapshot i = minute i − 1: of 1,576 one-time purchases at
time s, the item first appears at snapshot ceil(s/60)+1 (86%) or +2 (14%, courier), never earlier;
so minute m uses snapshot m+1 (no future). Roshan kills = Aegis pickups (absent at m−1, present
at m); a kill whose Aegis is used within the same minute is missed.
Collected for all 15,005 STRATZ matches (`scripts/enrich.py inventory`, 1,501 calls, resumable).
Plausible: 0/1/2/3+ kills in 32/53/11/4% of matches, first Roshan median minute 37.
Model (`--features v4`): no gain. Fixed minutes: |Δ log loss| ≤ 0.0004, all CIs span 0. On test rows
where it should matter: Aegis held now (4,391 rows) −0.0007 [−0.0018, +0.0004]; after any Roshan
kill −0.0005 [−0.0019, +0.0008]. The side that takes Roshan is usually already ahead, and the
Aegis/drops show up in networth within the minute. Default stays `v3_norank`.
Used instead in key-moment notes ("The enemy took Roshan (Aegis).") and building notes now say
towers vs barracks and ignore fillers/Ancients.
