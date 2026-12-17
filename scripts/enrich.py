"""Fetch extra STRATZ fields for already-crawled matches (resumable).

    uv run python scripts/enrich.py inventory              # all kept matches, mine first
    uv run python scripts/enrich.py inventory --max-calls 5
    uv run python scripts/enrich.py inventory --mine-only  # post-match job

Order: my games first, then every other kept match in a fixed random order, so a partial run is
a uniform sample across time.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import numpy as np
import polars as pl

from dotawise.config import LOG_DIR, TABLES_DIR
from dotawise.crawl import call_history, connect, record_call
from dotawise.enrich import FRAGMENTS, run, todo
from dotawise.ratelimit import RateLimiter
from dotawise.stratz import StratzClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=sorted(FRAGMENTS))
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--mine-only", action="store_true", help="only my games (post-match job)")
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_DIR / "enrich.log")],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)  # never log request headers
    log = logging.getLogger("enrich")

    m = pl.read_parquet(TABLES_DIR / "matches.parquet").filter(
        pl.col("keep") & (pl.col("source") == "stratz")
    )
    mine = m.filter(pl.col("is_mine"))["match_id"].to_list()
    rest = m.filter(~pl.col("is_mine"))["match_id"].to_numpy().copy()
    np.random.default_rng(0).shuffle(rest)
    candidates = mine if args.mine_only else [*mine, *rest.tolist()]

    con = connect()
    log.info(
        "%s: %d candidates, %d to fetch",
        args.name,
        len(candidates),
        len(todo(con, args.name, candidates)),
    )
    limiter = RateLimiter(
        history=call_history(con, time.time() - 86400), on_call=lambda t: record_call(con, t)
    )
    s = run(StratzClient(limiter), con, args.name, candidates, max_calls=args.max_calls)
    log.info("finished %s: %s", args.name, s)


if __name__ == "__main__":
    main()
