# Definitions

## Matches
- **Patch**: STRATZ `gameVersionId` ∈ {191 (7.42), 192 (7.42a)}.
- **All Draft**: STRATZ `gameMode = ALL_PICK_RANKED` (Dota game_mode 22), in a normal
  (`UNRANKED`) or ranked (`RANKED`) matchmaking lobby. Turbo, event modes (e.g. Dire Tide), bots and
  custom lobbies are excluded.
- **Medal / bracket**: medal = `rank // 10` of the match's STRATZ `rank` (average rank of the
  players): 1 Herald, 2 Guardian, 3 Crusader, 4 Archon, 5 Legend, 6 Ancient, 7 Divine,
  8 Immortal (rank 80). Pre-match information.
- **Legend+ collection** (D41): a separate set of Legend–Immortal matches under
  `data/high_rank/`, seeded by match id from OpenDota's `public_matches` (`avg_rank_tier`
  50–59, 60–69, 70–74, 75–80; OpenDota caps public averages at 75, so Immortal games are in the
  75 group) and kept with the same quality filters. The medal comes from STRATZ's `rank`.
- **Win-prob training set**: Herald–Archon (medal 1–4) AND quality filters AND not my game.
- **Benchmark peers**: Crusader (medal 3), same hero and role, won the match. On the public
  page (D42): winners at the match's average medal instead, Guardian to Immortal; a medal needs
  500 kept matches (Herald has 48, so Herald games use Guardian, the nearest medal).
- **Match medal on the public page**: medal of the mean OpenDota `rank_tier` of the players who
  show one; Immortal when at least half of them are Immortal (tier 80), because a few Divine 5
  players pull an Immortal game's mean to 78-79 (STRATZ rates such games Immortal).
- **Quality filters** (post-match, applied to all sources): duration ≥ 15 min; exactly 10 players;
  no player with leaver status `DISCONNECTED_TOO_LONG`, `ABANDONED`, `AFK`, `NEVER_CONNECTED(_TOO_LONG)`
  (a reconnected `DISCONNECTED` is fine); result present; per-minute arrays present for all 10.
  These select on match *quality*, not outcome, but they do drop stomps that end in abandons — noted
  as a bias in the README.
- **My game**: a match whose players include account 1224782741. Never in win-prob training,
  validation or test.

- **Calibration slope**: coefficient of logit(p) in a logistic fit of the result, per minute;
  1 = right confidence, below 1 = overconfident, above 1 = underconfident.

## Time
- **Minute m**: game clock 60·m s (horn = 0). Per-minute rows hold the **state at minute m**.
- **Event at s counts from minute ⌈s/60⌉**: a kill at 61 s first appears in minute 2's features.

## Roles
- **Position**: STRATZ `position` (POSITION_1..5) when present. Otherwise (OpenDota fallback
  games) estimated per team: the 3 heroes with most last hits at 10:00 are cores (safe lane → 1,
  mid → 2, off lane → 3), the other 2 supports (off lane → 4, safe lane → 5); flagged
  `pos_estimated`. Agrees with STRATZ on 96.2% of 30,000 player-games (`src/dotawise/roles.py`).
- **Role group**: carry = 1, mid = 2, offlane = 3, support = 4 and 5. Coaching (weekly habits)
  covers support and offlane (SPEC 3); per-game benchmarks are shown for every role.
- **Lane opponent**: the enemy you lane against: 1 ↔ 3, 2 ↔ 2, 4 ↔ 5.

## Key moments (checkpoint 2)
- **Swing**: change in my team's win probability between consecutive minutes.
- **Key moment**: one of the 3 largest |swings| in a game of at least 5 points (at least 15
  points at minute 10 or earlier, D27; at least 20 points when the swing's window holds no team
  fight, D49), at least 3 minutes apart (a quiet game can have fewer than 3), annotated with
  events in the surrounding window. Never called a "mistake": a swing can come from any player.
- **What moved the model** (D28): the swing split into feature groups by TreeSHAP, in win-chance
  points for my team; the parts add up to the swing. It describes the model's inputs, not who
  did what.
  On the Coach page it is labelled **What the model reacted to** (D34).
- **Team fight**: at least 3 deaths within 20 seconds in a swing's window (from 30 s before the
  previous minute to the minute); otherwise the deaths are "pick-offs".
- **Turning point**: the Coach page's name for a key moment (D34).
- **Decided from**: the last minute my team's win chance crossed 50%; it stayed on one side
  afterwards ("Whole game" if it never crossed). Minute 0 (draft only) is ignored.

## Coach page wording (D34)
- **Focus**: a habit to practise, from the benchmark gap rule (≥ 80% likely behind the winners'
  average and my raw average on the worse side); up to 3 (D35).
- **Worth watching**: 65–80% likely behind, raw average on the worse side; up to 3.
- **Keep doing**: ≥ 80% likely ahead, raw average on the better side; up to 3.
- **From this game**: a measure where this one game was at least one winners' standard deviation
  worse; a note for the next game, not a habit.
- **Hero suggestions vs habits**: the Coach page uses estimates for this game's hero; the Habits
  page uses role-level estimates across all heroes (each game against winners on its own hero
  and position, then pooled).
- **Above / About / Below average** (this game vs winners): this game's value is at least half a
  winners' standard deviation better / within half / at least half worse, in the measure's good
  direction (fewer deaths, earlier timings, more wards).

## Benchmarks (checkpoint 3)
- **Peer group**: Crusader matches (average rank 31–35) that pass the match filters, current
  patch, players who **won**, on the same hero and position. Fewer than 30 such games → all heroes
  in that position (flagged). My own games are never peers.
- **Metrics** (whole-game, post-match only; never model inputs): observer wards by 10:00 and
  20:00, sentries by 10:00, first observer ward (capped at 20 min), deaths before 10:00 and 20:00,
  kill participation ((kills + assists) / team kills), last hits at 10:00, last-hit and XP lead
  over the lane opponent at 10:00, key-item timing.
- **Parse status on the public page** (D45): Ready = OpenDota has the parsed data; Parsing =
  a parse was asked in the last 20 minutes; Couldn't parse = asked more than 20 minutes ago
  and still not parsed; Not parsed = anything else. Automatic requests go only to unparsed All
  Pick normal/ranked games of 15+ minutes from the last 30 days, once each.
- **Ward map** (D43): ward positions on OpenDota's 0..255 map grid (both sources), counted on
  4×4-cell squares. Stages: before 10:00 (pre-game included), 10:00 to 20:00, after 20:00.
  Winners' **busiest spots** = after smoothing (Gaussian, 1 square), the fewest squares holding
  half of the winning players' wards of that type, side, position (all positions if fewer than
  200 wards) and stage. Post-match only.
- **Key item**: per hero and position, the big item (≥ 1,000 gold, not a recipe) bought by the
  largest share of winners, if at least 40% buy it. Timing = first purchase; games without it
  are left out of that metric.
- **z-score**: (my value − peer mean) / peer SD (SD floored at 0.25), so 0 = typical winner.
- **Estimate**: my z after two-level Bayesian shrinkage (DECISIONS D23), shown back in the
  metric's units with a 90% range.
- **Biggest gap**: the metric with the largest shrunk gap on the worse side, shown only if the
  probability of being behind is ≥ 80% **and** my own raw average is also behind. Otherwise
  "no clear gap yet".
- **Habit score** (weekly chart): mean direction-adjusted z of my games that week (up = better).
- **Habit effect** (D47): points of win chance per step of a measure (e.g. 1 fewer death before
  10:00), from double machine learning on all kept player-games except mine, Herald to Immortal.
  Adjusted for what is fixed before the game: rank, hero, position, side, patch, draft strength.
  Signed so that positive = the measure's better direction goes with winning more. **Clear** =
  95% interval (clustered by match) excludes 0. **Placebo** = the same estimate with the measure
  shuffled. Measures after 10:00 are flagged: partly a result of the game going well.
- **Estimated gain** of a practice goal: habit effect × (winners' average − my estimate) in
  steps, only for clear effects. Focus and watch goals are ordered by it; a goal whose clear
  effect is negative (support kill participation) is not offered. Shown when ≥ 0.5 points.
- **Key-moment review**: each moment marked useful / not useful on the page; hit rate = useful /
  reviewed (latest verdict per moment), stored in data/reviews/key_moments.csv.

## Analyse a match (public page, D38, D40)
- **Account input** (default): a Steam friend id (32-bit account id), a Steam64 id, `[U:1:…]`,
  or an OpenDota, STRATZ, Dotabuff or Steam `/profiles/` link. Steam `/id/<name>` links are
  refused (resolving them needs Steam's API key). Lists the account's 20 most recent All Pick
  games (OpenDota `/players/{id}/matches?game_mode=22`); picking one fixes the player, so there is
  no hero choice. The account is kept in the URL (`?account=…`), the picked game is not.
- **No games shown**: OpenDota 404 → unknown account; profile with `fh_unavailable` → match data
  hidden ("Expose Public Match Data" off in Dota 2); otherwise no All Pick games.
- **Match input**: a 9–11 digit match id, or an OpenDota, STRATZ or Dotabuff match link.
  Shareable: the match and the chosen hero are kept in the URL (`?by=…&match=…&hero=…`).
- **Parsed**: OpenDota has minute-by-minute data for the match (`opendota.is_parsed`). Unparsed
  matches can be sent for parsing: up to 3 per visit and 60 per hour across all visitors, 13 s
  apart.
- **Warnings** (shown, never blocking): not normal/ranked All Pick; patch other than 7.42
  (OpenDota patch 61); under 15 minutes; average rank (mean of the players' rank tiers) outside
  the model's training ranks (`meta["medals"]`; Herald to Immortal since D46); at Divine, a note
  that the first 10 minutes still lean toward the early leader.
- **Notes for the next game**: role measures a full spread or more below winning Crusader
  players in this one game (as "From this game" on the Coach page). The table's "Below average"
  uses half a spread, so smaller gaps show there only.
- **Position**: estimated from lanes and farm (OpenDota has no positions), as for my own
  OpenDota games.
- **Habits across games** (D48): the account's parsed All Pick games (normal or ranked, 15+ min,
  at most 20; at least 3 needed), compared at the most common average medal among them (ties go
  to the lower medal) and pooled per role like the Habits page. Top focus across roles = the
  focus goals of every role, ordered by estimated gain, top 3.
