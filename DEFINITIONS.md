# Definitions

## Matches
- **Patch**: STRATZ `gameVersionId` ∈ {191 (7.42), 192 (7.42a)}.
- **All Draft**: STRATZ `gameMode = ALL_PICK_RANKED` (Dota game_mode 22), in a normal
  (`UNRANKED`) or ranked (`RANKED`) matchmaking lobby. Turbo, event modes (e.g. Dire Tide), bots and
  custom lobbies are excluded.
- **Medal / bracket**: medal = `rank // 10` of the match's STRATZ `rank` (average rank of the
  players): 1 Herald, 2 Guardian, 3 Crusader, 4 Archon, 5 Legend… Pre-match information.
- **Win-prob training set**: Herald–Archon (medal 1–4) AND quality filters AND not my game.
- **Benchmark peers**: Crusader (medal 3), same hero and role, won the match.
- **Quality filters** (post-match, applied to all sources): duration ≥ 15 min; exactly 10 players;
  no player with leaver status `DISCONNECTED_TOO_LONG`, `ABANDONED`, `AFK`, `NEVER_CONNECTED(_TOO_LONG)`
  (a reconnected `DISCONNECTED` is fine); result present; per-minute arrays present for all 10.
  These select on match *quality*, not outcome, but they do drop stomps that end in abandons — noted
  as a bias in the README.
- **My game**: a match whose players include account 1224782741. Never in win-prob training,
  validation or test.

## Time
- **Minute m**: game clock 60·m s (horn = 0). Per-minute rows hold the **state at minute m**.
- **Event at s counts from minute ⌈s/60⌉**: a kill at 61 s first appears in minute 2's features.

## Roles (planned, checkpoint 3)
- **Position**: STRATZ `position` (POSITION_1..5). Support = 4/5, offlane = 3. If missing/UNKNOWN,
  fall back to hero + last-hit heuristic and flag `position_inferred = true`.

## Key moments (checkpoint 2)
- **Swing**: change in my team's win probability between consecutive minutes.
- **Key moment**: one of the 3 largest |swings| in a game of at least 5 points, at least 3 minutes
  apart (a quiet game can have fewer than 3), annotated with
  events in the surrounding window. Never called a "mistake": a swing can come from any player.
