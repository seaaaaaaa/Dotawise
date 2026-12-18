"""Legend-and-above matches, to extend the model and benchmarks past Archon (DECISIONS D41).

    uv run python scripts/high_rank.py --per-band 3000          # seed, then fetch details
    uv run python scripts/high_rank.py --per-band 20 --max-calls 10   # a small probe

The main crawl spreads from my games through players, so it stays near Crusader (1 match above
Archon). This collection seeds match ids directly from OpenDota's public_matches by average rank
(All Draft, normal or ranked, 15+ minutes), spread over the patch by match_id, and fetches the
details from STRATZ 10 per call with the usual filters, keeping Legend..Immortal. OpenDota caps
public averages at 75, so Immortal games sit in the "75" seed group; STRATZ's own `rank` (up to
80) decides the medal.

Own state, raw data and tables under data/high_rank/ (build them with
DOTAWISE_DATA_DIR=data/high_rank DOTAWISE_MEDALS=5,6,7,8 uv run python scripts/build_tables.py).
STRATZ calls also count in the main crawl's history, so all crawls together stay under 90% of
every limit. Resumable and deduplicated: rerunning skips matches already seeded or fetched.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_DATA = Path(os.environ.get("DOTAWISE_DATA_DIR", ROOT / "data"))
HIGH = MAIN_DATA / "high_rank"
os.environ["DOTAWISE_DATA_DIR"] = str(HIGH)  # before any dotawise import reads config
os.environ["DOTAWISE_MEDALS"] = "5,6,7,8"

# OpenDota avg_rank_tier ranges per seed group (tier = medal * 10 + stars)
BANDS: dict[str, tuple[int, int]] = {
    "legend": (50, 59),
    "ancient": (60, 69),
    "divine": (70, 74),
    "divine5_immortal": (75, 80),
}
WINDOWS = 10  # slices of the patch's match_id range, so seeds spread over the patch
EXPLORER_GAP = 10.0  # seconds between explorer queries: it answers 429 well below 54/minute
SEED_MARGIN = 1.3  # extra seeds per band for unparsed, leaver and short matches


def patch_range() -> tuple[int, int]:
    """First kept 7.42 match id of the main crawl, and OpenDota's newest public match id."""
    import polars as pl

    from dotawise.opendota import OpenDota

    m = pl.read_parquet(MAIN_DATA / "tables" / "matches.parquet").filter(pl.col("keep"))
    newest = OpenDota().request("GET", "/publicMatches", ttl=0, store=False)
    return int(m["match_id"].min()), max(int(r["match_id"]) for r in newest)


def seed_sql(lo: int, hi: int, band: tuple[int, int], limit: int) -> str:
    a, b = band
    return (
        "SELECT match_id FROM public_matches "
        f"WHERE match_id >= {lo} AND match_id < {hi} AND avg_rank_tier BETWEEN {a} AND {b} "
        "AND game_mode = 22 AND lobby_type IN (0, 7) AND duration >= 900 "
        f"ORDER BY match_id LIMIT {limit}"
    )


def explorer_rows(od, sql: str, tries: int = 3) -> list[dict] | None:
    """Rows of one explorer query, or None if OpenDota keeps refusing (the window is skipped and
    picked up on the next run)."""
    import requests

    for k in range(tries):
        time.sleep(EXPLORER_GAP)
        try:
            return od.request("GET", "/explorer", {"sql": sql}, ttl=0, store=False, retries=1)[
                "rows"
            ]
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 429:
                raise
            time.sleep(60 * (k + 1))
    return None


def seed(con: sqlite3.Connection, main_con: sqlite3.Connection, per_band: int) -> int:
    from dotawise.opendota import OpenDota

    log = logging.getLogger("high_rank")
    lo, hi = patch_range()
    step = (hi - lo) // WINDOWS
    per_window = math.ceil(per_band * SEED_MARGIN / WINDOWS)
    known = {r[0] for r in main_con.execute("SELECT match_id FROM matches")}
    od = OpenDota()
    now = time.time()
    added = 0
    for name, band in BANDS.items():
        n_band = 0
        for w in range(WINDOWS):
            sql = seed_sql(lo + w * step, lo + (w + 1) * step, band, per_window)
            rows = explorer_rows(od, sql)
            if rows is None:
                log.warning("OpenDota refused %s window %d; rerun to fill it", name, w)
                continue
            for r in rows:
                mid = int(r["match_id"])
                if mid in known:
                    continue
                cur = con.execute(
                    "INSERT OR IGNORE INTO matches(match_id, status, found_depth, first_seen_at) "
                    "VALUES (?, 'pending', 0, ?)",
                    (mid, now),
                )
                n_band += cur.rowcount
            con.commit()
        log.info("seeded %d new %s matches", n_band, name)
        added += n_band
    return added


def medal_counts(con: sqlite3.Connection) -> dict[str, int]:
    names = {5: "Legend", 6: "Ancient", 7: "Divine", 8: "Immortal"}
    rows = con.execute(
        "SELECT MIN(rank / 10, 8), COUNT(*) FROM matches WHERE status = 'kept' GROUP BY 1"
    ).fetchall()
    return {names.get(int(k), str(k)): n for k, n in rows if k is not None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-band", type=int, default=3000, help="target kept matches per band")
    ap.add_argument("--max-calls", type=int, default=None, help="stop after this many STRATZ calls")
    args = ap.parse_args()
    HIGH.mkdir(parents=True, exist_ok=True)
    (MAIN_DATA / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(MAIN_DATA / "logs" / "high_rank.log"),
        ],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    log = logging.getLogger("high_rank")

    from dotawise import crawl
    from dotawise.config import STATE_DB, TRAIN_MEDALS
    from dotawise.ratelimit import RateLimiter
    from dotawise.stratz import StratzClient

    assert str(STATE_DB).startswith(str(HIGH)) and {5, 6, 7, 8} == TRAIN_MEDALS
    con = crawl.connect(STATE_DB)
    main_con = sqlite3.connect(MAIN_DATA / "crawl_state.sqlite", timeout=30)
    seed(con, main_con, args.per_band)

    since = time.time() - 86400
    history = sorted(crawl.call_history(con, since) + crawl.call_history(main_con, since))

    def on_call(t: float) -> None:
        crawl.record_call(con, t)
        crawl.record_call(main_con, t)  # the main crawl's limiter sees these calls too

    client = StratzClient(RateLimiter(history=history, on_call=on_call))
    crawler = crawl.Crawler(client, con)
    calls = 0
    while con.execute("SELECT 1 FROM matches WHERE status = 'pending' LIMIT 1").fetchone():
        if args.max_calls is not None and calls >= args.max_calls:
            break
        crawler.detail_step()  # details only: no player listing in this collection
        calls += 1
        if calls % 25 == 0:
            s = crawl.stats(con)
            log.info("pending=%d rejected=%d kept by medal %s", s.pending, s.rejected,
                     medal_counts(con))  # fmt: skip
    reasons = con.execute(
        "SELECT reason, COUNT(*) FROM matches WHERE status = 'rejected' GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    log.info("done: %d STRATZ calls; kept by medal %s; rejected %s", calls, medal_counts(con),
             dict(reasons))  # fmt: skip


if __name__ == "__main__":
    main()
