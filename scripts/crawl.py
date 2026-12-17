"""Run the STRATZ training-data crawl.

uv run python scripts/crawl.py --target 5000          # seeds from my games on first run
uv run python scripts/crawl.py --target 15000         # resumes where it stopped
uv run python scripts/crawl.py --status               # progress only, no API calls
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
import time

from dotawise.config import LOG_DIR, MY_ACCOUNT_ID, PATCH_IDS, STRATZ_RAW
from dotawise.crawl import (
    Crawler,
    add_players,
    call_history,
    connect,
    record_call,
    start_new_round,
    stats,
)
from dotawise.filters import is_crusader
from dotawise.ratelimit import RateLimiter
from dotawise.stratz import StratzClient


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_DIR / "crawl.log")],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)  # never log request headers


def stored_my_matches() -> list[dict]:
    """My STRATZ match details saved by scripts/sync_me.py (any parse state)."""
    out: list[dict] = []
    for f in sorted((STRATZ_RAW / "mine").glob("*.json.gz")):
        with gzip.open(f, "rt") as fh:
            out += [m for m in json.load(fh)["matches"] if m]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--min-yield", type=float, default=5.0)
    ap.add_argument(
        "--new-round",
        action="store_true",
        help="new patch: re-list known players for the active patch ids (DECISIONS D24)",
    )
    args = ap.parse_args()
    setup_logging()
    log = logging.getLogger("crawl")

    con = connect()
    if args.status:
        print(stats(con))
        return

    limiter = RateLimiter(
        history=call_history(con, time.time() - 86400),
        on_call=lambda t: record_call(con, t),
    )
    client = StratzClient(limiter)

    seeded = con.execute("SELECT COUNT(*) FROM players").fetchone()[0]
    if not seeded:
        log.info("Seeding from the players of my 7.42 matches")
        # STRATZ hides my match list (anonymous account), so seed from my games stored by
        # scripts/sync_me.py; fall back to the live listing if none are stored (DECISIONS D13).
        mine = stored_my_matches() or client.player_matches(MY_ACCOUNT_ID, take=100)
        if not mine:
            log.error("No matches of mine to seed from: run scripts/sync_me.py first")
            return
        n = 0
        for m in mine:
            prio = 0 if is_crusader(m.get("rank")) else 1
            ids = [p.get("steamAccountId") for p in m.get("players") or []]
            n += add_players(con, [i for i in ids if i != MY_ACCOUNT_ID], 0, int(m["id"]), prio)
        log.info("Seeded %d players from %d of my matches", n, len(mine))

    if args.new_round:
        n_p, n_m = start_new_round(con, PATCH_IDS)
        log.info(
            "New round for patch ids %s: %d players re-queued, %d matches revived",
            PATCH_IDS,
            n_p,
            n_m,
        )
    crawler = Crawler(client, con, min_yield=args.min_yield)
    reason = crawler.run(args.target, max_calls=args.max_calls)
    log.info("Stopped: %s. %s. Session calls: %d", reason, stats(con), client.calls)


if __name__ == "__main__":
    main()
