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

## D22 — Model v5: extra trees + lead trajectory, held items, dead networth (2026-12-17)
Search protocol: validation split in two by match_id parity; early stopping on the even half,
selection on the odd half (1,124 matches), paired bootstrap over matches; test only reported.
Reference v3 (val-sel log loss 0.4979, test 0.5154 over all rows).

| change | Δ val-sel [95% CI] | Δ test [95% CI] | kept |
|---|---|---|---|
| + lead trajectory (max/min lead so far, 1- and 10-min change) | −0.0002 [−0.0016, +0.0011] | −0.0017 [−0.0029, −0.0005] | yes |
| + Cheese/Rapier/Gem held, dead-hero networth | ≈0 | ≈0 extra | yes (cheap, sensible) |
| + draft win rate given the game reached minute T | worse on val buckets | +0.0012 to +0.0029 | no |
| monotone constraints off | +0.0027 [+0.0005, +0.0048] | −0.0021 | no (val worse) |
| 5-seed bagging, lr 0.01, 10–20% logistic blend | ≈0 | ≈ features alone | no |
| **extra_trees** (random split thresholds) | **−0.0023 [−0.0050, +0.0002]** | **−0.0042 [−0.0059, −0.0025]** | **yes** |
| extra_trees ± leaves 63 / min_child 50, 800 / colsample 0.5 / lr 0.05 / bagging | no better than defaults | — | no |

Extra trees alone on v3: −0.0016 val, −0.0023 test; the features add the rest. Default is now
`--features v5` with `extra_trees: True`. Retrained (full validation for early stopping):
test log loss 0.647/0.615/0.524/0.424/0.372 at 5/10/20/30/40 (v3: 0.652/0.617/0.526/0.427/0.378),
AUC 0.669/0.719/0.814/0.885/0.913, ECE ≤ 0.028; vs STRATZ on the same matches, see D36 for the
paired test (40: 0.390 vs 0.431).
Leakage tests: dead networth equals a brute-force recount at 5 minutes; trajectory uses cum_max/
cum_min and backward diffs only; held items come from snapshot m+1 (D21) with a per-side test.
Item coverage is low (Cheese/Rapier ever held in ~2% of matches, Gem ~10%).

## D23 — Benchmarks: two-level normal-normal shrinkage toward the winners' average (2026-12-17)
My 23 games spread over 14 heroes and all five positions (1–2 games per hero), so raw per-hero
averages are mostly noise. Model, in peer z-units: game z ~ N(θ, σ²); my position-group habit
θ_role ~ N(0, τ²_role); my hero value θ_hero ~ N(θ_role, τ²_hero). σ² and τ² are estimated by
method of moments from Crusader players with ≥ 3 games (anonymous players excluded):
Var(player mean) = τ² + σ²/n. Typical values: τ²_role 0.03–0.47 (wards are the most
player-specific, lane leads the least), σ² 0.6–1.2. τ²_hero came out ≈ 0 (z is already
standardised per hero), but item timings and lanes are hero-specific: without a floor, two
earlier-than-peers Force Staffs on Silencer were reported as "later" because of the support-wide
habit. Floor τ²_hero = 0.1, and a gap is never reported when my own raw average is on the better
side. Prior mean 0 = the winners' average, as SPEC asks ("blend towards the peer average"); this
is conservative: with no evidence there is no gap.
Not built: "deaths with no ally nearby" (no ally positions without replay playback) and stuns.

## D24 — Patch drift (2026-12-17)
`scripts/refresh_patch.py --check` asks STRATZ for its patch list (1 call; ids 191 = 7.42 from
12 Nov, 192 = 7.42a from 18 Nov). Newest id already active → nothing. Same major version
(7.42b) → id added to the active ids, no retrain (SPEC treats 7.42/7.42a as one patch). New major
(7.43) → active ids switch to the new patch (data/state/patch.json, read by config at start-up),
and the refresh runs: sync my games, a new crawl round (every known player re-listed; matches
skipped only for patch revived; ids still fetched at most once; the kept target counts the active
patch only), rebuild, inventories, retrain. Models record their `patch_ids`; the page warns while
the model's patch differs from the active one. A pid lock prevents two refreshes.

## D25 — Post-match job (2026-12-17)
`scripts/post_match.py`, hourly via launchd (`scripts/launchd/install_postmatch.sh`, which also
retires the separate auto_parse agent): auto_parse → sync my games → rebuild tables only if new
raw data → inventories for my new games → patch check → `data/reports/<match_id>.md`. A quiet
run takes ~13 s and 3 STRATZ calls. sync_me now saves a batch only when it holds a newly parsed
game (unparsed games are re-checked hourly and used to pile up as identical files).
Discord: SPEC suggests a DM from my own bot; a bot needs a token, gateway login and my user id.
A webhook to a private channel gives the same notification with one secret
(`DISCORD_WEBHOOK_URL` in .env, never logged) and no running bot, so that's what is built. It is
off unless the variable is set.
Sub-steps run with `sys.executable`, not `uv run`: launchd's PATH has no uv (first run failed).

## D26 — Second-seed crawl: the sample is regional, the model transfers (2026-12-17)
SPEC 5 asks to check the crawl (seeded from my games) against a separately seeded one.
Seeds: 200 Crusader All Draft matches from the OpenDota explorer, 40 from each of 5 match_id
windows over the patch (filtering on start_time timed out). Players known to the main crawl
were excluded; own state/raw/tables under data/seed2/; STRATZ calls recorded in both call
histories so the two crawls together stay under 90% of every limit. Result: 1,508 kept, 0 shared.
Differences: region (main 89% SEA, region 5; total variation 0.94), lobby (main 40% ranked vs
97%: OpenDota's public sample is mostly ranked), kills (+0.5 to +0.6 SMD, more fighting outside
SEA); duration, rank, Radiant win rate, networth leads within 0.17 SMD; hero pick rates
correlate 0.89. The v5 model on these unseen matches: log loss 0.643/0.607/0.524/0.427/0.399 at
5/10/20/30/40 vs 0.647/0.615/0.524/0.424/0.372 on its own test block. No retraining on mixed
regions: the coach is for my server, and the model already transfers. README states the bias.

## D27 — Early key moments need a 15-point swing (2026-12-18)
My review of 10 games (30 moments): 23 useful (77%, Wilson 95% CI 59–88%). Team fights 19/20,
pick-offs 4/9. By time: minute ≤ 10 1/6 useful, later 22/24. The early misses were small
pick-offs (11–14 points) and a 9-point swing at minute 1 with no event at all: the model moving
from its draft-only estimate onto the first minute of data. Rule: at minute ≤ 10 a swing must be
≥ 15 points (≥ 5 later); a skipped early swing is replaced by the next-largest later one.
On the reviewed games: the 5 early misses go, all 23 useful moments stay (the one useful early
moment was larger than 15 points), and 5 later, unreviewed moments take their place: 23/25 of
the reviewed moments still shown are useful (92%). The threshold was chosen after looking at
these verdicts, so 92% is optimistic. The honest test is the 10 games not yet reviewed and
the 5 replacement moments.

## D28 — Explain each key moment with grouped TreeSHAP (2026-12-18)
A key moment says *when* the game turned; the coach should also say *what the model reacted
to*. LightGBM's built-in TreeSHAP (`pred_contrib=True`) gives exact per-feature contributions
to the raw log-odds of each minute; no `shap` dependency. For a swing from minute t−1 to t:
1. Contribution differences (row t minus row t−1), sign-flipped when I'm Dire, so a positive
   value always means "towards my team".
2. Summed into 9 readable groups (Gold lead, XP and levels, Kills, Heroes dead right now,
   Buildings, Big items, Roshan, Draft, Game time); a test fails if any model feature lands in
   "Other".
3. Spread over the swing in probability points in proportion to the log-odds parts. The sigmoid
   is not linear, so this is an allocation, not a second SHAP run on the probability scale, but
   the parts add up exactly to the swing shown (tested), and the order and sign are those of
   exact log-odds SHAP.
Shown under each moment ("What moved the model"); parts under 1 point hidden. Wording says it
explains the model, not a player. Cost: under 0.1 s per game.
On my 23 games (68 moments) the top driver is the gold lead in 53, XP in 10, buildings in 3 and
dead heroes in 2. Dead heroes rarely lead even after team fights: at the minute-t snapshot the
kill is already in the gold and XP leads, and the dead heroes are a second, smaller part (e.g.
Monkey King 57:00, +30 pts: Gold lead +19, Heroes dead right now +6, XP +3). Globally (test
block, share of mean |SHAP|), the draft falls from 28% at minute 5 to 9% at minute 40, and
buildings rise from 1% to 19%; the gold lead stays at 45–48%. The Model report page shows this.
Rejected: KernelSHAP/`shap` (slower, approximate, extra dependency); per-feature lists (60+
features, many one-hot or near-duplicates: unreadable).

## D29 — TabPFN: matches LightGBM on equal data, not adopted (2026-12-18)
TabPFN v2 (pretrained tabular foundation model; v2.5 and later need a Prior Labs licence login,
so v2) tried as a benchmark and as a model, same time split, same v5 features. Its pretraining
covers ≤ 10,000 context rows and we have 455k training rows, so one context per minute: the
training matches' rows at that minute, one per match (`foundation.PerMinuteTabPFN`). Control:
LightGBM fitted on exactly those per-minute rows. Blend weight chosen on validation only.
Test log loss at 5/10/20/30/40 (paired difference from production LightGBM, 95% CI):
- LightGBM production: 0.647 / 0.615 / 0.524 / 0.424 / 0.372.
- LightGBM, minute rows only: 0.649 / 0.616 / 0.528 / 0.425 / 0.379 (minute 40 +0.0066
  [+0.0008, +0.0128]: pooling all minutes helps most where long games are scarce).
- TabPFN, 1k / 3k / 10k matches of context: at 10k 0.646 / 0.616 / 0.527 / 0.430 / 0.377;
  minute 5 −0.0013 [−0.0050, +0.0020], minute 30 +0.0060 [+0.0005, +0.0112], others within
  noise. Still improving from 1k to 10k (minute 5: 0.660 → 0.651 → 0.646). Minute 40 had only
  6,494 training matches. AUC is slightly higher than LightGBM's up to minute 20 (0.673 vs 0.669
  at minute 5), so the late-game gap is calibration and sharpness, not ranking.
- Blend 0.30 LightGBM + 0.70 TabPFN: best on validation at every minute, but on test no
  minute improves significantly (minute 5 −0.0016 [−0.0042, +0.0006]; minute 30 +0.0026).
  Validation picked the weight and also looked best: selection optimism, which is why the test
  block is only reported.
- My 23 games: too few to separate the models (TabPFN better at minute 20, worse at 5 and 40).
Reading: with no tuning, TabPFN equals a tuned LightGBM given the same rows; LightGBM's edge
comes from using every minute of every match. Not adopted, neither alone nor blended: no
significant test gain; ~100× slower (11.6 min for the 10k run on an M5 Pro GPU vs 7 s to train
LightGBM on all rows); torch and LightGBM segfault in one process on macOS (two OpenMP
runtimes), so it would need its own process; it would break the exact TreeSHAP key-moment
drivers (D28). Kept as a benchmark: `scripts/tabpfn_benchmark.py` (optional uv group
`tabpfn`), results on the Model report page. Worth retrying with the newest TabPFN, which
accepts larger contexts, after the licence step.

## D30 — Tuning TabPFN: stacking helps, nothing beats LightGBM on test (2026-12-18)
`scripts/tabpfn_tune.py`. Four TabPFN v2 variants, 10k-match context per minute, chosen on the
odd-id half of validation (per-minute Platt recalibration and blend weights fitted on the
even half), then only the chosen setup scored on test.
Validation (mean log loss over minutes 5–40): production LightGBM 0.5008; TabPFN base 0.4981;
16 prompts 0.4979 at twice the time; top-20 features 0.4999; stacking (v5 + LightGBM's logit,
out-of-fold for training rows via `winprob.out_of_fold`, 5 folds of whole matches) 0.4969, and
0.4962 with recalibration: chosen before looking at test.
Test, difference from production LightGBM at 5/10/20/30/40 (paired 95% CI):
- stack +recal (chosen): +0.0017, +0.0072 [+0.0009, +0.0136], +0.0020, +0.0013, +0.0033.
- stack without recalibration: −0.0009, +0.0013, +0.0007, +0.0022, +0.0037, all CIs cover 0.
  Stacking closes most of TabPFN's minute-30 gap (+0.0060 in D29 → +0.0022).
- stack +recal blended with LightGBM: +0.0018, +0.0054 [+0.0006, +0.0103], +0.0007, +0.0004,
  +0.0016.
Reading: recalibration fitted on validation made test worse; validation (earlier weeks) and test
(latest weeks) differ enough that anything fitted on validation beyond early stopping does not
carry over. Same caution for LightGBM: its validation slopes say it is underconfident at
minutes 5–10 (Platt slope 1.23, −0.0014 on validation), but that is the same kind of fit, so
production stays uncalibrated. TabPFN v2 is at its ceiling here: as good as LightGBM, never
better, 30–70× slower. Not adopted. Remaining lever: a newer TabPFN (larger contexts), which
needs the user's Prior Labs licence login.

## D31 — Model mixing has a ceiling of ≤ 0.003 log loss (2026-12-18)
Before trying more stacks or other pretrained tabular models: an upper bound from the test
predictions already made. LightGBM's and TabPFN's logits correlate 0.976 / 0.971 / 0.983 /
0.984 / 0.990 at minutes 5/10/20/30/40: the same function learned from the same 39 features.
Even with the weights chosen by looking at the test answers (an impossible best case), a
LightGBM + TabPFN + logistic-baseline blend gains 0.0025 / 0.0030 / 0.0011 / 0.0004 / 0.0002,
below what the test block can resolve (paired CIs about ±0.004), and honest weights from
validation lost (D29, D30). The limit is information, not the model family: at minute 30 the
side LightGBM gives over 70% still loses 9.4% of 2,168 test games; more data barely moved AUC
(D20); STRATZ's own curve is not significantly better at any minute (D36). So no more model mixing; further gains
need inputs the model does not have yet.

## D32 — Data for buyback, respawn and cooldown features (2026-12-18)
Checked before building anything (D31: new inputs, not new models). 3 STRATZ calls.
- Respawn: every stored death (1.29M) has `timeDead`, but it is the time actually spent dead:
  17% of deaths after minute 40 last under a quarter of the normal respawn (buyback, Aegis).
  "Dead at minute t" stays leak-free (a fact at t); "respawn time remaining" must use the
  natural timer from the hero's level, never `timeDead`, which would reveal a later buyback.
- Buyback and gold on hand: only in `players.playbackData` (`buyBackEvents`,
  `playerUpdateGoldEvents` every second), which STRATZ rebuilds from the replay on request, at
  most 1 uncached match per call: 3–6 s and 2–3 MB per match; works for the oldest crawl match.
  `buyBackEvents.cost` and `deathTimeRemaining` came back 0, so cost needs the game formula.
  The full training set would take ~15,000 calls (more than a day's 90% cap) unless reduced to
  per-minute values on the fly and run over two days, or fetched for a subsample.
- Ultimate / Black King Bar readiness: `abilityUsedEvents` / `itemUsedEvents`, same playback
  cost, plus cooldown tables by level, talents and items: the most work, last.
Plan: first the zero-call versions (natural respawn remaining; "bought back recently" detected
from deaths cut short with no Aegis), ablated as usual; fetch playback data only if they show
signal.

## D33 — Respawn time remaining and buyback cooldown: real but tiny, not adopted yet (2026-12-18)
Built from death events alone (D32 plan, zero API calls), `respawn.py`, feature set `v6`.
- Natural respawn by level learned from 1.29M deaths: the most common duration per level
  (12, 15, 18, 21, 24, 26 … 34 at level 10, 44 at 12, 54 at 17, 65 at 18, 100 from 25); 83–93%
  of deaths at levels 2–17 sit exactly on it.
- Buyback detection checked against the real buyback events of the two replay-parsed matches:
  17 of 19 found, each within 1 s. First pass had false positives only at the game's last second
  (the game ending cuts death timers short); the feature counts a buyback only once the hero is
  back (≤ 60t), so those never count. ~2.4 buybacks per match after that.
- Buyback cooldown measured, not assumed: gaps between one player's buybacks pile up at
  480–500 s; 0.8% below 480 s.
Ablation (same split; v5 = production):
- Report minutes: validation ±0.001 (both features: −0.001/−0.002 at 30/40, +0.001 at 5/10);
  test, all paired CIs cover 0; closest: both at minute 30, −0.0014 [−0.0029, +0.0000].
- Where they should act, all minutes ≥ 30, bootstrap over matches (diagnostic, chosen after the
  report-minute result): validation −0.0013 [−0.0023, −0.0004]; rows with over 60 s of respawn
  left on one side −0.0022 [−0.0036, −0.0009]. Test same direction, −0.0006 [−0.0017, +0.0004]
  and −0.0010 [−0.0022, +0.0003]; buyback-cooldown rows −0.0016 [−0.0036, +0.0005].
Reading: a real late-game signal of about 0.001–0.002, inside the D31 ceiling for new inputs of
this kind; the dead-hero count and dead networth already carry most of it. Not switched to
production on these numbers (no report-minute gain on validation, per the protocol). Fetching
gold on hand (≈15,000 replay calls) to refine buyback availability is not worth it: the cooldown
part, which these rows isolate, adds at most ~0.002.

## D34 — Coach page rewritten as a coach's read, numbers kept underneath (2026-12-18)
The old page asked the reader to decode SHAP points, shrunk estimates and 90% ranges before
learning anything. New order, top to bottom: how the game went (3–4 sentences and four numbers:
win chance at 10:00, lowest, highest, the minute it was decided), the curve, turning points as
full-width cards, one habit to practise, this game against winning Crusader players, then the
estimates table, weekly trend and method folded into expanders.
- Text comes from `coaching.py` (12 tests), not the page, so the report or a CLI can reuse it.
- Turning-point drivers read as a sentence ("Mostly the gold lead (−19 of −27 points), then XP
  and levels (−5); kills pulled the other way (+3)"), labelled "What the model reacted to".
  The exact SHAP list sits in a popover. Same numbers as D28, honest label.
- Focus: the biggest gap on this hero (D23 rule: ≥ 80% likely behind and own raw average on the
  worse side); if none, the same rule across the role; if none, "no clear gap". Phrased as a
  target with the winners' average and how sure we are, never as a fault in this game.
- "This game" table: one row per role measure, this game's value against the winners' average
  for the hero and position, "Above / About / Below average" with ±0.5 winners' spread as the
  band. A single game is noisy, so the focus box (shrunk across games) carries the advice, and
  the table only describes.
Rejected: a 0–100 "game score" (it would blend measures with no tested link to winning) and
coloured verdicts without text (colour-only meaning).

## D35 — More suggestions, and a Habits page for the ones that don't depend on the hero (2026-12-18)
One focus per game was too thin. Suggestions now come in tiers, all from the same shrunk estimates
(D23) except the one-game notes:
- **Focus**: ≥ 80% likely behind and my own raw average on the worse side (D23 rule), up to 3.
- **Worth watching**: 65–80% likely behind, same raw-average check, up to 3. 65% rather than
  lower: below that it is close to a coin flip and would mostly list noise.
- **Keep doing**: ≥ 80% likely ahead, with the raw average on the better side, up to 3.
- **From this game** (Coach page only): measures where this one game was at least one winners'
  spread worse, up to 3, labelled as a note rather than a habit; dropped when the same advice is
  already a focus or worth watching.
Split by what they depend on:
- Coach page: suggestions on this game's hero (`Benchmarks.gaps` with the hero). The D34
  fallback to the role is gone; that moved to the Habits page.
- Habits page: role-level estimates (`hero_id=None`), where each game is compared with winners
  on the hero and position played and then pooled, so the hero mix is the same on both sides.
  Top 3 focus items across all roles, then each role's tiers, the full table, and the weekly trend
  (moved from the Coach page).
Shared code: `benchmarks.rank_gaps` / `rank_strengths` (`biggest_gap` now uses `rank_gaps`),
`coaching.suggestions` / `this_game_notes`, `ui.show_suggestions`, and `appdata` for cached loaders
so both pages share one cache.

## D36 — STRATZ comparison needs a paired test; claim only what it supports (2026-12-18)
The README said the model was "better from minute 10 on" from point estimates alone. Paired
bootstrap (2,000 resamples over matches, `scripts/stratz_paired.py`, saved to
`data/reports/stratz_paired.json`) on the 926 test matches where STRATZ publishes `winRates`,
ours minus STRATZ, log loss:
- 5: +0.001 [−0.013, +0.016]; 10: −0.006 [−0.020, +0.008]; 20: −0.008 [−0.024, +0.008];
  30: −0.011 [−0.028, +0.007]; 40: −0.041 [−0.071, −0.012].
- Brier and AUC agree: only minute 40 excludes zero (Brier −0.017, AUC +0.026).
Public text (README, Model report) now claims only the minute-40 result; the table keeps the raw
numbers. `stratz_benchmark` saves these paired differences on every retrain, so the next model's
claim is checked by the same test. More test matches would be needed to resolve minutes 10–30.

## D37 — The model holds up on OpenDota data (2026-12-18)
Question for a public demo that reads visitors' matches from OpenDota: does the model, trained on
STRATZ data, still work on OpenDota's converted version of a match? `scripts/opendota_check.py`
samples 150 test-block matches (seed 0), fetches them from OpenDota and scores three versions with
the production model: STRATZ as trained, STRATZ without the inventory inputs OpenDota cannot
supply (Aegis, Cheese, Rapier, Gem), and the OpenDota conversion. 469 OpenDota calls, 0 STRATZ.
- Coverage: only 8 of 150 (5%) were parsed on OpenDota. After parse requests (13 s apart; OpenDota
  answered HTTP 429 several times, 1 request failed) 149 of 150 were.
- Accuracy, OpenDota minus STRATZ, paired over 149 matches, log loss: 5: +0.0025 [−0.0011,
  +0.0066]; 10: +0.0005 [−0.0032, +0.0041]; 20: +0.0005 [−0.0028, +0.0042]; 30: +0.0010
  [−0.0037, +0.0054]; 40: −0.0005 [−0.0095, +0.0090]. No interval excludes zero, and all are
  below 0.003 in size.
- Predictions move little: mean |change in win chance| 0.5–0.6 points at minutes 5–30, 1.0 at
  40; 90th percentile 1.0–1.4 points (2.9 at 40).
- The missing inventory inputs change nothing measurable (≤ 0.0005).
- Inputs that differ most, relative to their spread: heroes dead now (18%; OpenDota's kill log
  misses kills, D7) and dead networth (16%), XP lead and its trend (2.5–4.6%, the XP trickle
  conversion). Buildings, draft and items match exactly.
Fix made along the way: OpenDota has no level-up times, so `lvl6_diff` was null on every OpenDota
row. Level-ups are now rebuilt from per-minute XP with thresholds fitted on 2,000 training-block
STRATZ matches (`normalize.LEVEL_XP`): "level ≥ 6" agrees with STRATZ's own level-ups at 99.5% of
minute boundaries; on the 149 matches `lvl6_diff` now differs in 7% of rows instead of 100%.
For the demo: the model can be used on OpenDota matches as is; the real constraints are parse
coverage (most matches need a parse request first) and OpenDota's rate limits, which pushed back
below the published 60 calls/minute.

## D38 — Public demo: "Analyse a match" on OpenDota data (2026-12-18)
A page anyone can use with their own match id, built on D37 (the model is as accurate on
OpenDota data).
- **OpenDota only, never STRATZ.** Visitors' traffic must not spend the STRATZ token's budget,
  and STRATZ's terms are for my own use. One OpenDota client is shared by all sessions behind a
  lock (`public.SharedOpenDota`), so GETs stay under 54/minute in total.
- **Parse requests are rationed**: 3 per visit, 60 per hour in total, 13 s apart. D37 saw
  OpenDota answer 429 to parse requests sent faster.
- **One game only, no habits.** Habits need many games of one player and shrinkage priors; a
  visitor's history would need many more calls. The page keeps the story, curve, turning points
  and this game against winning Crusader players; review buttons stay on my Coach page only.
- **Mismatches are warnings, not refusals** (mode, patch, length, rank): the analysis still
  runs, with the caveat stated.
- **Privacy**: players are shown by hero only; nothing a visitor enters is stored except
  OpenDota's public match JSON in the client cache.
- **Small bundle, no data**: `scripts/export_public.py` writes the model, benchmark peer
  statistics (`Benchmarks.save`: means, spreads and counts over Crusader winners, plus the
  shrinkage priors), empty-schema Parquet files so OpenDota tables get the training column
  types, the report JSONs, and the Model report's SHAP reliance table. 2.6 MB in total.
  `DOTAWISE_PUBLIC=1` shows only "Analyse a match" and "Model report".
- Shared rendering (`ui.show_game`, `ui.show_turning_points`) keeps the Coach and Analyse pages
  identical in wording and layout.
Hosting: D39.

## D39 — Hosting the demo on Streamlit Community Cloud (2026-12-18)
- **Host**: Streamlit Community Cloud, free and deployed from the public GitHub repo. Entry point
  `deploy/streamlit_app.py` sets public mode and runs the normal app, so there is one app, not a
  copy.
- **Dependencies**: `deploy/requirements.txt` sits next to the entry point, so Community Cloud uses
  it instead of the root `uv.lock` (it searches the entry point's folder first). It lists only the
  runtime packages, pinned to the `uv.lock` versions because the model is a pickle; no dev tools,
  no TabPFN. `packages.txt` adds `libgomp1`, which LightGBM's Linux wheel loads. Python 3.12, the
  version the model was trained and checked with.
- **Bundle as a release asset, not in git**: `data/` stays gitignored. `export_public.py
  --archive` packs `models/`, `public/` and `reports/` (1.1 MB; the OpenDota cache is left out)
  and prints its sha256. It is uploaded to a GitHub release tagged `bundle-<model>`, and
  `deploy/bundle.json` names the URL and checksum. A new model only changes that file.
- **Checked before loading**: the server downloads the archive once (`st.cache_resource`),
  refuses it if the sha256 differs (the model is a pickle, so an unchecked file is never loaded),
  unpacks with tarfile's `data` filter, and swaps the folder in whole.
- **Disk**: the host keeps only the 200 newest OpenDota responses (`public.prune_cache`).
- Publishing the model file was the owner's decision (2026-12-18). It holds no match or player
  data.

## D40 — Find a game by account on the public page (2026-12-18)
Visitors rarely know a match id; they can find their profile. The Analyse page now starts with
"Your account": paste a friend id or profile link, pick a game from the list, and the analysis
runs from that account's side.
- **All Pick games only in the list**: `/players/{id}/matches?limit=20&game_mode=22`, not
  `recentMatches`. On my own account the 20 most recent games were all Event-mode games, so the
  plain recent list would have offered nothing the model was built for. Other modes are still
  reachable by match id, with the usual warning.
- **Cost**: one OpenDota call per lookup, plus one more only when the list is empty, to say why
  (unknown account, hidden match data, or no All Pick games). Inside the shared 54/minute budget.
- **Privacy**: lookups are neither read from nor written to the disk cache (`store=False`); the
  list is kept in memory for 10 minutes, up to 500 accounts. Only hero names are shown. Anyone can
  look up any account whose match data is public, as on OpenDota and Dotabuff.
- Habits across a visitor's games are still not offered (D38): each game is a full match fetch.

## D41 — Collect Legend to Immortal matches (2026-12-18)
The main crawl spreads from my games through players and stays near Crusader: 1 of 15,945 stored
matches is above Archon. To extend win chance and benchmarks to every rank, Legend+ matches are
collected separately (`scripts/high_rank.py`), so the main tables, the current model's test block
and every report stay exactly as they are until a retrain uses them on purpose.
- **Seeded by match id, details only**: OpenDota's explorer lists public matches by average rank
  (SPEC §2's "no rank-based match list" holds for STRATZ, not OpenDota). Per group 10 slices of
  the patch's match-id range, All Draft, normal or ranked, 15+ minutes; STRATZ details 10 per
  call. No player listing, so nothing spreads back into low ranks.
- **Immortal**: OpenDota's public averages stop at 75, so Divine 5 and Immortal games share the
  75 group; STRATZ's `rank` (up to 80) sets the medal.
- **Budget**: STRATZ calls are recorded in this collection's and the main crawl's history, so all
  crawls together stay under 90% of every limit. OpenDota's explorer answers 429 well below the
  API's 54/minute, so its queries are 10 s apart with longer waits after a refusal.
- **Probe** (100 matches, 10 calls): 81 kept (22 Legend, 18 Ancient, 26 Divine, 15 Immortal);
  13 not parsed on STRATZ, 5 leavers, 1 outside the bracket.
- `DOTAWISE_MEDALS` sets the kept bracket (default 1–4); the collection uses 5–8 in its own data
  folder. The detail step now fills rank, patch and mode for matches seeded without a listing.
- **Collected**: 13,069 kept (3,072 Legend, 3,388 Ancient, 4,465 Divine, 2,144 Immortal) from
  15,675 fetched in 1,561 STRATZ calls; rejected: 1,568 not parsed on STRATZ, 610 leavers, 338
  outside Legend+ by STRATZ's rank, 115 missing.
- **Current model by rank** (`scripts/rank_check.py`, `reports/rank_check.json`; Herald–Archon =
  the model's own test block, scored the same way):

  | Log loss | min 5 | min 10 | min 20 | min 30 | min 40 |
  |---|---|---|---|---|---|
  | Herald–Archon (2,248) | 0.647 | 0.615 | 0.524 | 0.424 | 0.372 |
  | Legend (3,072) | 0.653 | 0.616 | 0.519 | 0.412 | 0.428 |
  | Ancient (3,388) | 0.659 | 0.621 | 0.523 | 0.409 | 0.414 |
  | Divine (4,465) | 0.668 | 0.631 | 0.515 | 0.420 | 0.410 |
  | Immortal (2,144) | 0.655 | 0.614 | 0.499 | 0.411 | 0.399 |

  AUC is within about 0.02 of the test block at every rank and minute except minute 40
  (0.88–0.90 vs 0.91); calibration error stays 0.010–0.036. The one clear miss is early
  confidence at Divine: calibration slope 0.72 [0.63, 0.80] at minute 5 and 0.81 [0.74, 0.88] at
  minute 10 (Ancient 0.83 at minute 5), i.e. early leans are too strong there. From minute 20 the
  slope is 1 within its interval at every rank. Likely cause: the early estimate leans on draft
  strength, built from Herald–Archon hero win rates, which differ at higher ranks.
- **Conclusion**: the model transfers to Legend–Immortal from minute 20 on without changes. A
  retrain with the average medal as a pre-match input (and draft strength by rank) is worth it
  mainly for the first 10 minutes at Divine; it must not lose accuracy on Herald–Archon.

## D42 — Compare public-page games with winners at the match's rank (2026-12-18)
D41 showed the win-chance model carries over to Legend–Immortal, but the comparison section
measured every visitor against winning Crusader players, which is the wrong yardstick for a
Divine support. The public page now uses winners at the match's average medal.
- **One benchmark per medal** (`Benchmarks.fit(t, medal=…)`, `fit_by_medal`): same method as the
  Crusader one (hero + position peers, position fallback under 30 games). Guardian 785, Crusader
  7,016, Archon 7,136 (main tables); Legend 3,072, Ancient 3,388, Divine 4,465, Immortal 2,144
  (D41 tables). Herald (48) is below the 500-match floor: Herald games use Guardian, and the page
  says when it falls back.
- **Match medal from OpenDota**: the mean rank tier floors Immortal games to Divine (tiers 80 and
  75 mix to 78-79). Rule: at least half the ranked players Immortal → Immortal. On two Immortal
  games from D41 (8 and 7 of 10 at tier 80) this agrees with STRATZ; the plain mean did not.
- **My Coach page stays on Crusader** (SPEC 6.3); only the public Analyse page changes.
- **Bundle**: per-medal peer statistics under `public/benchmarks/by_medal/<n>/` (aggregates only);
  bundle 3.2 MB unpacked, 1.6 MB archive (shipped together with D43 as release
  `bundle-winprob_20261217_162041-wards`).
- The above-Archon warning now states D41's result instead of a vague caveat.

## D43 — Ward map: where winners ward, next to my wards (2026-12-18)
The ward measures (D23) count wards and time the first observer but ignore where wards go, which
matters most for a support. Both sources store ward positions on the same grid (OpenDota's
0..255 cells; STRATZ rounds to even numbers, checked on one match in both: within 2 cells), so
one set of winner spots serves the Coach page (STRATZ) and the public page (OpenDota).
- **Counts, not points**: winners' observers and sentries on 4×4-cell squares per side, position
  (1–5) and stage (before 10:00 incl. pre-game, 10:00–20:00, after 20:00), saved with each medal's
  benchmark (`ward_spots`, `ward_games`). Aggregates only: about 0.4 MB per medal; bundle 3.4 MB
  unpacked, 1.8 MB archive. Averages per game count only games that lasted into the stage.
- **Busiest spots**: counts smoothed (Gaussian, 1 square) and turned into shares; the busiest
  spots are the fewest squares holding half of the winners' wards. A ward of mine is "in their
  busiest spots" if its square is one of them. Before 10:00 that is ~30 of 1,296 squares
  (early wards bunch up); later ~100–130.
- **Same side, same position**: Radiant and Dire ward different places, so no mirroring. If a
  position has fewer than 200 winner wards in that stage, every position on that side is used and
  the page says so. Winning mids place ~1.4 observers before 10:00 (the rune ward) and few later.
- **Neutral wording**: counts and "in / outside their busiest spots", never a verdict.
- **The map is drawn by us**: lanes from where deaths cluster in our matches, the river from where
  observers line up, bases as squares; no game art.
- **Not a model input**: post-match only, like every benchmark.

## D44 — Hosted app: reload changed code without a restart (2026-12-18)
After the D41–D43 push the hosted demo failed with `ImportError: cannot import name
'get_rank_bench' from 'dotawise.appdata'`. Community Cloud pulls a new commit into the running
server: page scripts are re-read, but modules already imported (`dotawise.appdata`) stay in
`sys.modules`, and the bundle download was cached once per server, so the new bundle would not
have been fetched either. Reproduced locally by switching a clone from 0721cd0 to 2527715 under
a running server.
- `deploy/streamlit_app.py` fingerprints `src/dotawise/**/*.py` and `deploy/bundle.json` on
  every run. When the fingerprint changes (or is unknown while dotawise is already loaded, as on
  a server started before this check), it removes the dotawise modules and clears Streamlit's
  caches before importing anything.
- The bundle download is cached per bundle checksum, so a new `bundle.json` fetches the new
  bundle on the next visit.
- Checked on the same reproduction: with the fix in place, the broken server recovered without a
  restart, fetched the new bundle and showed the Immortal comparison and ward map.

## D45 — Automatic parse requests and a live parse status on the account list (2026-12-18)
Asked for: parse the recent games automatically, and fix the "Parsed" tick that didn't change
after a parse finished. Two causes for the stale tick: the account's list was kept in memory for
10 minutes, and an opened unparsed match was cached on disk for an hour (opendota.match).
- **Automatic requests**: an account lookup queues parse requests for its games that look like
  the training data (All Pick, normal or ranked, 15+ min), aren't parsed or asked yet, and
  started in the last 30 days. Newest first. First version cut at 7 days, from an untested
  note in autoparse.py that replays last about a week; one of my games parsed at 18 days, so
  the cut was wrong. Valve doesn't publish how long replays are kept, so the window is generous
  and a request that doesn't lead to a parse is shown instead of guessed in advance. A background thread sends them 13 s apart, inside the existing
  60-per-hour cap shared by all visitors, without holding the client's lock while it waits.
  A failed request still counts against the hour and is not retried.
- **Status column** ("OpenDota data") instead of the tick: Ready, Parsing (asked in the last
  20 minutes), Couldn't parse (asked earlier, still not parsed; never re-asked automatically,
  can be asked again by hand), Not parsed.
- **Live update**: while any game is Parsing, a fragment re-reads the list at most every 30 s
  (one call per account, shared by its visitors) and redraws the page when one finishes, or
  when the 20 minutes run out.
- **No stale match**: if the list (or an earlier fetch) shows a match parsed, the client
  re-fetches a cached unparsed copy instead of serving it for up to an hour.
- `DOTAWISE_AUTO_PARSE=0` turns the automatic requests off (manual requests stay).
- Checked with a stand-in OpenDota in Streamlit's test runner (Parsing → Ready, requests sent
  newest first, failures shown as Couldn't parse) and on my own account through the agent API
  with automatic requests off (11 Ready, 9 Not parsed), so no request was sent.


## D46 — One win-probability model for every rank (2026-12-18)
Asked for: make the ML side stand out. D41 found the Herald–Archon model overconfident in the
first 10 minutes at Legend, Ancient and Divine (minute-5 calibration slope 0.76, 0.88, 0.58).
- **Data**: main crawl (Herald–Archon, 14,985 kept matches) plus the Legend–Immortal collection
  (13,069), combined by `pipeline.load_all_tables` (a match in both sets is an error). One
  chronological split over all of them: 19,638 train, 4,208 validation, 4,208 test (from
  11 Dec 09:55). The rank mix is similar in each block (test: 1,830 Herald–Archon, 551 Legend,
  645 Ancient, 829 Divine, 353 Immortal). My games stay held out.
- **Compared** (`scripts/rank_model.py`, same split, same test matches, paired bootstrap):
  a Herald–Archon-only model (the old recipe), the same features trained on every rank, and
  every rank plus the lobby's average rank as an input (`v5_rank`).

  | Test log loss, every rank minus Herald–Archon only | min 5 | min 10 | min 20 | min 30 | min 40 |
  |---|---|---|---|---|---|
  | All ranks | −0.0018 [−0.0035, −0.0002] | −0.0014 | −0.0015 | −0.0008 | +0.0003 |
  | Herald–Archon | −0.0001 [−0.0012, +0.0011] | −0.0012 | −0.0005 | −0.0007 | +0.0009 |
  | Divine | −0.0066 [−0.0113, −0.0017] | −0.0018 | −0.0029 | −0.0040 | −0.0023 |
  | Immortal | −0.0009 | −0.0008 | −0.0036 | −0.0001 | +0.0071 [−0.0013, +0.0155] |

  Calibration slope at minute 5, old → every rank: Legend 0.76 → 0.91, Ancient 0.88 → 1.04,
  Divine 0.58 → 0.72, Immortal 1.03 → 1.29 (353 matches, wide interval), Herald–Archon 0.96 →
  0.98. Divine is still somewhat overconfident in the first 10 minutes, so the public page keeps
  a mild note for Divine games.
- **Rank as an input: rejected.** Against the every-rank model without it, log loss moved by
  less than 0.005 at every rank and minute; only Herald–Archon at minute 5 (+0.0012, worse)
  and Immortal at minute 10 (−0.0027, interval reaching 0) had intervals clear of zero. The
  in-game state already carries what rank would add. The OpenDota rank estimate is still filled in
  (`normalize.opendota_rank`: players' mean rank tier, 0.8 above STRATZ's rank on average with a
  spread of 3.8 over 145 matches in both sources), and adding that noise changed nothing.
- **Rank-aware recalibration: rejected.** A logistic recalibration of the logit by rank group
  and minute (`winprob.RankCalibrator`, 10 parameters), fitted on the validation block, made the
  test block worse (+0.002 to +0.005 log loss, significant at minutes 5–30) and pushed slopes
  below 1: the validation block's calibration didn't carry over to the later test block.
- **Missing inventory**: the Legend–Immortal tables have no inventory snapshots, so "inventory
  unknown" could stand in for "high rank". With Cheese/Rapier/Gem set to unknown on the whole
  test block (as on the public page), the every-rank model is within 0.0031 of the old model on
  Herald–Archon at every minute, no interval excluding zero.
- **Against STRATZ's curve** (`scripts/rank_check.py`, 1,808 test matches with a curve):
  ours minus STRATZ −0.009 [−0.019, +0.001] at minute 5, −0.015 [−0.026, −0.004] at 10,
  −0.013 [−0.024, −0.003] at 20, −0.015 [−0.027, −0.002] at 30, −0.049 [−0.070, −0.031] at 40.
  By rank, minute 40 is significant for Herald–Archon (−0.035), Legend, Ancient and Divine;
  minutes 10–30 only for Divine. Herald–Archon alone matches D36: only minute 40 is clear.
  Public text states these numbers and nothing broader.
- **Production**: `winprob_20261218_114552` (v5 features, every rank). `meta.json` records
  `tables: "all"` and the medals, so the Model report, export and rank check rebuild the test
  block from the right tables (`pipeline.test_block`); page text names the training ranks from
  the metadata. The public page no longer warns for Legend–Immortal games.

## D47 — Which habits go with winning: double machine learning (2026-12-18)
Asked for: make the ML side stand out. The benchmark gaps (D23) say how far I am from winners,
not which gaps matter; winners die less partly because they are winning, so the gaps alone
can't rank practice goals.
- **Method** (`src/dotawise/impact.py`, `scripts/habit_effects.py`): partially linear double ML
  (Chernozhukov et al. 2018) per role and measure: won = θ·measure + g(X) + e, measure = m(X) + v.
  X = what is fixed before the game: rank, position, side, hero, patch, draft strength (out of
  fold, from the player's side). g and m are LightGBM models fitted out of fold (5 folds grouped
  by match, so teammates and opponents never straddle folds); θ is the slope of the result's
  residual on the measure's residual, with standard errors clustered by match. Game state at
  10:00 is deliberately not in X: it is partly caused by the deaths and lane results being
  measured, so adjusting for it would hide them (a "bad control").
- **Data**: 280,540 player-games in 28,054 matches, Herald to Immortal, my games excluded.
- **Checks**: unadjusted slope next to the adjusted one; a placebo (measure shuffled) for every
  estimate, all within ±0.3 points; the older and newer half of the games estimated separately,
  within 1.5 points of each other (mid last hits at 10:00 the widest: 7.1 vs 5.6). Simulated data with a known effect and a confounder
  (tests/test_impact.py): the adjusted estimate recovers the effect, the unadjusted one doesn't.
- **Results** (points of win chance per step, 95% interval; * = measured after 10:00):

  | Role | Biggest | Others |
  |---|---|---|
  | Support | 1 fewer death before 10:00: +3.6 [3.4, 3.8] | 1 more observer by 10:00 +0.6 [0.3, 0.8]; 1 more sentry by 10:00 +0.3 [0.1, 0.5]; first observer 1 min earlier +0.1; key item 5 min sooner* +1.5; 10 points more kill participation* −1.9 [−2.1, −1.7] |
  | Offlane | 500 more XP of lead at 10:00: +6.2 [5.9, 6.4] | 10 more last hits of lead +5.7; 1 fewer death before 10:00 +4.3; key item 5 min sooner* +4.2 |
  | Mid | 10 more last hits at 10:00: +6.3 [5.9, 6.7] | last-hit lead +5.7; 1 fewer death before 10:00 +5.5; XP lead +4.5 |
  | Carry | key item 5 min sooner*: +6.8 [6.2, 7.5] | 10 more last hits at 10:00 +6.7; last-hit lead +5.8; 1 fewer death before 10:00 +5.1 |

  Key-item timing grows most with adjustment (carry +2.1 unadjusted → +6.8): which item a hero
  buys, and how long it takes, depends on the hero, so the raw slope mixes heroes.
- **Support kill participation goes the other way**: a larger share of the team's kills goes
  with winning less. That is mostly arithmetic: when the team gets few kills, a support is in
  most of them. Measures whose clear effect is negative are not offered as goals.
- **In the app**: focus and watch goals are ordered by estimated gain = effect × gap in steps
  (only for clear effects), with a sentence when it is at least 0.5 points ("In similar games
  (same rank, hero and draft strength), a gap this size went with about +2.4 points of win
  chance."), flagged when the measure is from after 10:00. The Model report shows the table with
  naive, placebo and halves. Effects are estimated across every rank, adjusted for rank.
- **What it isn't**: adjusted association, not proof of cause. It does not adjust for a player's
  other skills (someone who dies less may also position better in fights), and later measures
  are partly results of winning. The page says so.

## D48 — Habits across games on the public page (2026-12-18)
Asked for: the Habits view for visitors, not only one game at a time.
- An account lookup on Analyse a match now has a **Show** switch: One game (as before) or
  **Habits across games**, kept in the URL (`view=`).
- Games used: the account's listed games that are parsed (Ready) and like the training data
  (All Pick, normal or ranked, 15+ min), at most the 20 OpenDota lists. At least 3 are needed;
  with fewer, the page says how many are parsed and how many are being parsed (the automatic
  requests of D45 fill this up). Games still parsing are named as "will count once parsed".
- One rank for the comparison: the most common average medal among those games (ties go to the
  lower medal), then the nearest rank with a benchmark (D42). Every game's measures are
  standardised against winning players at that rank on the hero and position played, then pooled
  per role with the same shrinkage as the Habits page (`Benchmarks.gaps(rows, role, None)`).
- Layout follows the private Habits page: **Top focus across your roles** first (the clearest
  goals of every role, ordered by estimated win-chance gain, D47), then **By role** with games,
  win rate, heroes, focus / worth watching / keep doing, and every measure with its uncertainty.
  No weekly trend: 20 games are too few to split by week.
- Cost: one OpenDota call per parsed game not yet in the client's cache, through the shared
  throttle; the result is cached per set of games for an hour, so a finished parse gives a
  fresh result. Nothing about the visitor is stored beyond OpenDota's public match data.
- Coaching text takes the peer rank as a parameter (`peer=`), so public goals say "winning
  Archon support players" instead of "Crusader".

## D49 — Swings without a team fight need 20 points: tested on new games and rejected (2026-12-19)
Asked for: set a rule now from the key-moment reviews, then test it on games not yet reviewed.
- **Evidence** (14 games reviewed, current model): team fights 23 of 25 useful, pick-offs 5 of 10.
  On the 4 games reviewed after D27 (not used to set any rule), 8 of 12 useful (67%, 95% interval
  39–86%): team fights 5 of 5, pick-offs 3 of 7. Median swing of the useful new moments 24.5 points,
  of the not-useful ones 14.
- **Rule** (`moments.NO_FIGHT_MIN_SWING`): a swing whose window holds no team fight (3+ deaths
  within 20 s, the same test as the "Team fight" note, `moments.team_fight`) needs at least 20
  points. A swing that falls short is skipped and the next-largest one takes its place, as in D27,
  so a game can show fewer than 3 moments. Early swings that are team fights still need 15 (D27).
  The threshold of 20 was chosen before looking at what it removes.
- **Effect on the reviewed games (optimistic: the rule came from these answers)**: answered
  moments still shown go from 28/35 useful (80%, 64–90%) to 25/28 (89%, 73–96%). It drops all 4
  not-useful moments of the new games, but also 3 useful ones (Io at 66:00 and 76:00, Silencer
  at 42:00), and leaves 2 games with fewer than 3 moments.
- **Test, fixed in advance**: the next 6 games reviewed (Abaddon 13 Dec, Necrophos 13 Dec, Zeus
  9 Dec 17:35, Witch Doctor 9 Dec, Zeus 9 Dec 15:55, Crystal Maiden 8 Dec), plus the moments the
  rule newly shows in reviewed games. Report the hit rate of these new answers with a Wilson
  interval, split by team fight and no team fight. The rule is kept if moments with no team fight
  are at least as useful as before (5 of 10); otherwise revert to D27 alone.
- **Interim result (2026-12-19, 5 of the 6 test games; Necrophos and the 14 newly shown moments in
  reviewed games not answered yet)**: 7 of 12 useful (58%, 95% interval 32–81%). Every moment
  shown in these games was a team fight, because the rule removed all 4 no-fight swings (Zeus
  9 Dec 11:00, 6 points; Zeus 9 Dec 4:00 and 19:00, 15 and 13; Crystal Maiden 15:00, 11). So the
  criterion fixed above (no-fight moments at least 5 of 10 useful) has no data yet: undecided.
  Two of the moments that took the removed ones' places were small team fights marked not
  useful (Crystal Maiden 24:00 and Zeus 32:00, 7 points each). The two sets reviewed after any
  rule was set (4 games before D49, 5 after) give 15 of 24 useful (62%), well below the 92%
  measured on the games the D27 rule came from.
- **Reviewing what the rule hides**: while `moments.D49_TEST_OPEN` is True, the owner's Coach page
  shows the swings D49 hides (`moments.hidden_moments`) in a separate box under the turning
  points, with the same review buttons. They aren't on the chart and never appear on the public
  page. Turn the flag off once the test is decided.
- **Final result (2026-12-19, all 6 test games; every answer given after the rule's commit
  dfa9588)**: the swings the rule hid were rated useful 4 of 5 (80%, 95% interval 38–96%):
  Crystal Maiden 15:00, Zeus 19:00, Zeus 11:00 and Necrophos 18:00 useful, Zeus 4:00 not. The
  moments shown under the rule were 7 of 12 (58%, 32–81%), and the ones that took the hidden
  ones' places were weaker (Crystal Maiden 24:00 and Zeus 32:00 not useful). On the same 6 games
  the D27 rule alone scores 11 of 15 (73%, 48–89%). Moments without a team fight were therefore
  useful well above the 5 of 10 the rule assumed: **rule rejected and reverted** to D27 alone
  (`moments.py` as before dfa9588; the review box for hidden swings removed with it).
- **Reading**: the pick-off pattern came from the same games the rule was built on and did not
  hold on new ones. Swing size and fight type don't separate useful from not-useful moments well
  at this sample size. The honest hit rate of the shipped rule (D27) is the games reviewed after
  it was set: 4 + 6 games, **19 of 27 useful (70%, 52–84%)**, against 92% on the games it came
  from.
