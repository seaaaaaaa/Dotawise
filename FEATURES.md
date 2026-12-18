# Win-probability features

All from Radiant's perspective; P(my team) = p if I'm Radiant else 1 − p.
Leakage guard: `tests/test_features.py` recomputes features on matches truncated at minute t and
requires identical rows, and injects a future event to check it appears only from the next minute.

| Feature | Window | Why it can't leak |
|---|---|---|
| `minute` | t | the clock |
| `nw_lead` | state at t | team_minute row t (STRATZ index t+1, see D7) |
| `xp_lead` | state at t | team_minute row t |
| `kill_diff` | kills with time ≤ 60t | cumulative count of past events |
| `total_nw` | state at t | sum of player networth row t |
| `nw_lead_rel` | state at t | `nw_lead / total_nw`, both at t |
| `d_nw_3`, `d_nw_5` | t−k .. t | backward difference; null when t < k |
| `d_xp_3`, `d_xp_5` | t−k .. t | backward difference |
| `d_kills_3`, `d_kills_5` | t−k .. t | backward difference |
| `rad_towers_lost`, `dire_towers_lost` | buildings with time ≤ 60t | cumulative count of past events. Counts *every* building STRATZ reports (towers, barracks, fillers); replaced by the typed counts below in the default model (D20). |
| `h{id}` (optional, off) | pre-game | +1 Radiant pick, −1 Dire pick; known before minute 0 |

**State features** (`--features state` and `full`; `tests/test_features_state.py`):

| Feature | Window | Why it can't leak |
|---|---|---|
| `rad_dead`, `dire_dead`, `dead_diff` | deaths with s ≤ 60t < s + time_dead | uses the actual death duration only to say whether the hero is dead *at* 60t (true state, buybacks included); time left to respawn is not used because it would reveal a later buyback. OpenDota has no duration: estimated from game time (14 s + 1.5 s per minute, 6–100 s). |
| `max_nw_diff` | state at t | richest Radiant hero minus richest Dire hero, networth row t |
| `core_nw_diff` | state at t | top-two networth per side, Radiant minus Dire |
| `lvl6_diff` | level-6 times ≤ 60t | heroes with their ultimate; for OpenDota, level-ups rebuilt from per-minute XP (`normalize.LEVEL_XP`, D37) |
| `bkb_diff` | purchases ≤ 60t | Black King Bars bought |
| `big_items_diff` | purchases ≤ 60t | finished items costing ≥ 3,500 (no recipes, no Roshan drops) |

**Building features** (default `v3_norank`, replacing `*_towers_lost`; D20):

| Feature | Window | Why it can't leak |
|---|---|---|
| `rad_t_lost`, `dire_t_lost` | towers tier 1–3 destroyed ≤ 60t | cumulative count of past events (npcId 16–24 / 26–34) |
| `rad_t4_lost`, `dire_t4_lost` | tier-4 towers ≤ 60t | npcId 25 / 35 |
| `rad_rax_lost`, `dire_rax_lost` | barracks ≤ 60t | npcId 38–43 / 44–49 |

`match_rank` (lobby average rank, pre-game) is computed but not in the default model: no gain in
the Herald–Archon model (D20), and none in the every-rank model either (feature set `v5_rank`,
D46). For OpenDota matches it is the players' mean rank tier, rounded (`normalize.opendota_rank`).

**Training ranks** (D46): the production model is trained on every rank, Herald to Immortal
(main crawl plus the Legend–Immortal collection, one time split). The Legend–Immortal tables have
no inventory snapshots, so `cheese_diff`, `rapier_diff` and `gem_diff` are null (unknown) there,
as on OpenDota data.

**Draft features** (`full` and later; `src/dotawise/draft.py`):

| Feature | Window | Why it can't leak |
|---|---|---|
| `draft_wr` | pre-game | Σ logit(hero win rate) Radiant − Dire. Win rates come from training matches only, shrunk to 50% with 30 pseudo-games. Training rows use out-of-fold rates (5 folds), so a match's own result never feeds its feature. |
| `draft_late` | pre-game | Σ (shrunk win rate in games ≥ 40 min − in shorter games), Radiant − Dire. Duration is used only as a hero property learned from *other* training matches. |

Not used as features: STRATZ `winRates`/`predictedWinRates` (another model's output), match
duration, anything from `players` final stats (kills/deaths/networth at the end of the game).

**Pair features** (`--features pairs`; not in the default model, see DECISIONS D19):

| Feature | Window | Why it can't leak |
|---|---|---|
| `draft_syn` | pre-game | Σ synergy over same-team pairs, Radiant − Dire. Synergy(a,b) = (wins − expected) / (games + 20), expected from the two heroes' own win rates (additive logit). Training matches only, out-of-fold. |
| `draft_counter` | pre-game | Σ counter(r, d) over the 25 Radiant-vs-Dire pairs; same residual from r's side, antisymmetric. |

**Roshan features** (`--features v4`; not in the default model, see DECISIONS D21):

| Feature | Window | Why it can't leak |
|---|---|---|
| `rad_aegis`, `dire_aegis`, `aegis_diff` | inventory snapshot for minute t | snapshot index t+1 = game state at 60t (checked against 1,576 purchases); the Aegis is in a hero's inventory or not |
| `rad_rosh`, `dire_rosh`, `rosh_diff` | Aegis pickups up to t | cumulative count of minutes where a side newly holds the Aegis |

**v5 additions** (default model, DECISIONS D22):

| Feature | Window | Why it can't leak |
|---|---|---|
| `nw_lead_max`, `nw_lead_min` | minutes 0..t | cumulative max/min within the match |
| `d_nw_1`, `d_nw_10`, `d_kills_1` | t−1 or t−10 to t | backward differences (null before minute 10) |
| `rad_dead_nw`, `dire_dead_nw`, `dead_nw_diff` | deaths with s ≤ 60t < s + time dead; networth row t | same death window as `rad_dead`; tested against a brute-force recount |
| `cheese_diff`, `rapier_diff`, `gem_diff` | inventory snapshot t+1 (= state at 60t) | heroes per side carrying the item; null without inventory data |

Tested and rejected: `draft_wr_t` (hero win rate among games that reached the current minute).

## Respawn and buyback (D33; feature set `v6`, not in production)

| Feature | Window | Why it can't leak |
|---|---|---|
| `rad_respawn_s`, `dire_respawn_s`, `respawn_diff` | deaths with s ≤ 60t < s + time dead; level at death | seconds left on the *natural* timer for the level at death (learned table, 12 s at level 1 to 100 s from level 25), never `timeDead`, which a later buyback shortens; tested with a buyback after 60t |
| `rad_bb_cd`, `dire_bb_cd`, `bb_cd_diff` | buybacks with back time ≤ 60t < back + 480 s | buyback = death ending under 75% of its natural timer, no own-side Aegis at the minute of death, not Wraith King; counts only once the hero is back (≤ 60t). A death cut short by the game ending comes back at the end, after every row. Null for sources without death durations. Tested for each case |
