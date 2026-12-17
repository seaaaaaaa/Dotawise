# Dota Coach — Fast-Track Spec and Claude Code Prompt

> Working title; rename any time. Save this file as `SPEC.md` in a new project folder, open Claude Code there, and paste the prompt in Part B. Part A is the design that Claude Code follows. It builds on the feasibility report from 17 December 2026 (account 1224782741, Crusader 2, patch 7.42).

---

# PART A — Design

## 1. Pitch

A personal post-match coach for Dota 2. After each game it shows the 3 moments that swung the match, compares my play with Crusader players who won on the same hero and role, and tracks whether my habits improve week by week. Built for support and offlane heroes (Tidehunter, Rubick, Nyx Assassin, Abaddon, Crystal Maiden).

## 2. Settled facts from the feasibility checks

| Item | Value |
|---|---|
| Rank | Crusader 2 |
| My games | ~13 a week; 169 in 90 days (32 ranked, 137 normal); all All Draft |
| Patch | 7.42 (live since 18 Nov 2026); STRATZ ids 191 (7.42) and 192 (7.42a) |
| My games on 7.42 | 23, all normal All Draft (none ranked) |
| Main data source | STRATZ (has 2× more of my games, parses unasked: 13 of my last 16 normal games) |
| Backup / parsing | OpenDota; parse requests succeed (8/8 within 90 s); replays expire after ~1 week |
| STRATZ token limits | 15,000 calls/day, 1,500/hour, 150/minute, 8/second |
| Collection cost | ~2,530 calls for 15,000 Crusader matches (~1.7 h); ~1,820 for Herald–Archon |
| Detail fetch | Up to 10 single-match lookups per GraphQL query (~0.9 s, ~25 KB each); complexity limit 310,000 points |
| Listing | No rank-based match list; crawl players' parsed 7.42 matches, 5 players per call, filter rank/mode after download |
| Field formats | STRATZ per-minute arrays hold each minute's own value; OpenDota's are running totals → convert to one format |
| All 9 needed fields exist | gold_t, xp_t, lh_t, purchase_log, obs_log, sen_log, kills_log, radiant_gold_adv, radiant_xp_adv |

## 3. Scope (fast track)

- Patch 7.42 and 7.42a only. Game mode: All Draft, ranked AND normal. Exclude event modes (e.g. Dire Tide), turbo, bot games and abandons.
- Win-probability training bracket: Herald–Archon (wider = more data, general patterns). Peer benchmarks: Crusader only, same hero and role.
- Roles: support (pos 4/5) and offlane (pos 3). Detect my position per game from STRATZ position/lane fields; fall back to a hero + last-hit heuristic and flag it.
- Cut for now (Future work): item suggestions, draft helper, live in-game use.

## 4. Data pipeline

1. **Crawler (STRATZ):** start from players in my games; list their parsed 7.42 matches (5 players per call); queue new players found; dedupe match ids; stop at the target (5,000 first, then 15,000) or when the yield of new matches drops. Record how each match was found (crawl provenance).
2. **Filter after download:** patch id 191/192, All Draft, ranked or normal, bracket by average rank of players; drop event modes.
3. **Details:** fetch 10 matches per GraphQL query; store raw JSON (gitignored), ~370 MB for 15,000 matches.
4. **Normalise:** convert STRATZ per-minute values to running totals (or the reverse) so STRATZ and OpenDota data share one schema. Unit-test this conversion on a match available in both.
5. **Storage:** Parquet tables (matches, players, per-minute team state, per-minute player state, events: kills, deaths, wards, purchases) + DuckDB.
6. **My games:** after each session (or hourly), fetch new games from STRATZ, and request an OpenDota parse for any game STRATZ hasn't parsed yet (reuse auto_parse.py) so no replay expires unparsed.
7. **Rate limits:** stay under 90% of every STRATZ limit; back off on 429; resumable; never log the token.

## 5. Leakage and evaluation rules

- **Time-based splits:** train on earlier 7.42 matches, test on later ones. Never random splits.
- **My own games are fully held out** of win-probability training, so the coach is evaluated on games it never trained on.
- **Win-probability features at minute t use only data up to minute t.** Add a test.
- **Bracket and patch filters use pre-match information only.**
- **Sampling caveat:** the crawl starts from my games, so the training set leans towards my region and my players' network. That is fine for coaching me, but state it in the README and check feature distributions against a second, separately seeded crawl.

## 6. Models and features

### 6.1 Win-probability model (core)
- Predicts P(my team wins) at every minute.
- Features at minute t: team gold and XP advantage, kill difference, change in advantage over the last 3/5 minutes, minute, hero picks (ids or learned embeddings), and towers/objectives if STRATZ provides them.
- Baseline: logistic regression on gold advantage + minute. Main: LightGBM.
- Metrics by minute bucket (5, 10, 20, 30, 40): log loss, Brier score, AUC, reliability plot. Bootstrap CIs. Must beat the baseline.

### 6.2 Key moments ("what swung this game")
- Find the 3 largest win-probability swings in each of my games and link them to nearby events: my deaths, team fight deaths, objectives lost, big item timings.
- Wording rule: "key moments", never "your mistakes", because a swing can be a teammate's fault.
- Validation: I review 20 of my games and mark each flagged moment as useful / not useful. Report the hit rate honestly.

### 6.3 Support and offlane benchmarks vs Crusader winners
- Compare against Crusader players who won on the same hero and role, current patch:
  - Wards: observer and sentry count by minute 10/20, first ward time.
  - Survival: deaths before minute 10 and 20; deaths with no ally nearby (if position data allows).
  - Impact: kill participation, stuns/teamfight participation if available.
  - Key item timings: e.g. Blink Dagger on Tidehunter, Force Staff/Glimmer Cape on supports.
  - Offlane laning: last hits and XP at 10 minutes vs the lane opponent.
- **Bayesian shrinkage** for my numbers: with few games per hero, blend my average towards the peer average until I have enough games. Show uncertainty ranges.
- Output: the single biggest gap per hero ("your first observer ward comes 2 minutes later than winning Crusader supports").

### 6.4 Progress tracking
- Weekly chart of the 3 biggest gaps and my win rate. Present it as habit tracking, not proof that the coach caused any MMR change.

## 7. Delivery

- Streamlit dashboard: my last games → win-probability curve with the 3 key moments marked → benchmark gaps for that hero → weekly progress.
- Optional: a short post-match summary sent as a Discord DM by a bot I own.
- Patch drift: detect a new STRATZ patch id, start a fresh crawl, retrain, and show a "model is on the previous patch" warning until it finishes.

## 8. Stack

Python 3.11+, uv, requests/httpx, Parquet + DuckDB, polars/pandas, scikit-learn, LightGBM, SHAP, Streamlit, pytest, ruff. Secrets via environment variables only.

## 9. Checkpoints (fast track, ~10–14 days)

| # | Checkpoint | Done when |
|---|---|---|
| 1 | Data ready | 5,000 filtered 7.42 matches stored; STRATZ↔OpenDota conversion tested; my games synced; data quality summary |
| 2 | Win probability | Baseline vs LightGBM by minute, calibration, held-out evaluation on my games |
| 3 | Coaching | Key moments + benchmarks with shrinkage; my 20-game review scored |
| 4 | Ship | Dashboard, post-match job, patch-drift handling, README; scale crawl to 15,000 if yield allows |

---

# PART B — Prompt for Claude Code

```
You are my senior ML engineer pair. Read SPEC.md fully first; it is the source of truth, and section 2 holds facts already measured in a feasibility check (STRATZ limits, patch ids, batching, field formats). Reuse auto_parse.py and stratz_relay.py from the feasibility folder if I copy them in.

Context: I'm a Chulalongkorn computer engineering student, Crusader 2, playing support and offlane (Tidehunter, Rubick, Nyx Assassin, Abaddon, Crystal Maiden), about 13 All Draft games a week, mostly normal. I want a coach I'll actually use after every game, and a standout ML engineering portfolio project.

How to work:
1. Follow the 4 checkpoints in SPEC.md §9. Only stop at a checkpoint unless a decision is genuinely mine.
2. At each checkpoint give me: what was built, key numbers, how to run it, leakage/bias risks, and 3 likely interview questions with short answers.
3. Keep PROGRESS.md, DECISIONS.md, DEFINITIONS.md (spike/role/bracket definitions) and FEATURES.md (feature, window, why it can't leak).
4. Secrets: read the STRATZ token from the STRATZ_TOKEN environment variable only. Never print, log or commit it. .env in .gitignore, .env.example committed.
5. Rate limits: stay under 90% of every STRATZ limit (per second, minute, hour, day); back off on 429; make the crawler resumable and deduplicated.
6. Leakage: time-based splits only; my own games fully held out of win-probability training; per-minute features use data up to minute t only; add tests for this.
7. Wording: present swings as "key moments", never as my mistakes.
8. Code standards: Python 3.11+, uv, type hints, pytest, ruff; logic in src/, notebooks only call it; data in gitignored data/ as Parquet + DuckDB.
9. If something in SPEC.md turns out wrong or impossible, tell me and propose an alternative instead of silently changing it.

Start with Checkpoint 1: propose the repo structure, the table schemas, and the crawl plan (seed players, stopping rule, expected calls), then wait for my approval before crawling.
```
