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
| `rad_towers_lost`, `dire_towers_lost` | towers with time ≤ 60t | cumulative count of past events |
| `h{id}` (optional) | pre-game | +1 Radiant pick, −1 Dire pick; known before minute 0 |

Not used as features: STRATZ `winRates`/`predictedWinRates` (another model's output), match
duration, anything from `players` final stats (kills/deaths/networth at the end of the game).
