"""Second, separately seeded crawl for the sampling-bias check (SPEC 5; DECISIONS D26).

    uv run python scripts/second_seed.py --target 1500

The main crawl starts from my games, so its matches lean towards my region and player network.
This crawl starts instead from random Crusader All Draft matches on OpenDota (spread across the
patch), skips every player the main crawl already knows, and keeps its own state, raw data and
tables under data/seed2/. STRATZ calls are counted against the main call history too, so both
crawls together stay under 90% of every limit.
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
import time

from dotawise.config import DATA_DIR

SEED2 = DATA_DIR / "seed2"
MAIN_DB = DATA_DIR / "crawl_state.sqlite"


def opendota_seed_matches(per_window: int = 40, windows: int = 5) -> list[int]:
    """Crusader All Draft match ids from OpenDota, spread over the patch by match_id range
    (match_id is indexed; filtering on start_time times out)."""
    import polars as pl

    from dotawise.opendota import OpenDota

    m = pl.read_parquet(DATA_DIR / "tables" / "matches.parquet").filter(pl.col("keep"))
    lo_id, hi_id = int(m["match_id"].min()), int(m["match_id"].max())
    step = (hi_id - lo_id) // windows
    od = OpenDota()
    ids: list[int] = []
    for w in range(windows):
        lo, hi = lo_id + w * step, lo_id + (w + 1) * step
        sql = (
            "SELECT match_id FROM public_matches WHERE match_id >= "
            f"{lo} AND match_id < {hi} AND avg_rank_tier BETWEEN 31 AND 35 "
            f"AND game_mode = 22 AND lobby_type IN (0, 7) ORDER BY match_id LIMIT {per_window}"
        )
        ids += [int(r["match_id"]) for r in od.request("GET", "/explorer", {"sql": sql})["rows"]]
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1500)
    args = ap.parse_args()
    os.environ["DOTAWISE_DATA_DIR"] = str(SEED2)  # before dotawise.crawl reads config
    SEED2.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(DATA_DIR / "logs" / "second_seed.log"),
        ],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    log = logging.getLogger("second_seed")

    import importlib

    import dotawise.config as cfg

    importlib.reload(cfg)
    import dotawise.crawl as crawl

    importlib.reload(crawl)
    from dotawise.ratelimit import RateLimiter
    from dotawise.stratz import StratzClient

    assert str(cfg.STATE_DB).startswith(str(SEED2)), cfg.STATE_DB
    con = crawl.connect(SEED2 / "crawl_state.sqlite")
    main_con = sqlite3.connect(MAIN_DB, timeout=30)
    since = time.time() - 86400
    history = sorted(crawl.call_history(con, since) + crawl.call_history(main_con, since))

    def on_call(t: float) -> None:
        crawl.record_call(con, t)
        crawl.record_call(main_con, t)  # the main crawl's limiter sees these calls too

    client = StratzClient(RateLimiter(history=history, on_call=on_call))

    if not con.execute("SELECT COUNT(*) FROM players").fetchone()[0]:
        known = {r[0] for r in main_con.execute("SELECT steam_id FROM players")}
        seeds = opendota_seed_matches()
        log.info("OpenDota: %d Crusader All Draft seed matches across the patch", len(seeds))
        n = 0
        for k in range(0, len(seeds), cfg.DETAIL_BATCH):
            for mid, m in client.match_details(seeds[k : k + cfg.DETAIL_BATCH]).items():
                if not m:
                    continue
                sids = [p.get("steamAccountId") for p in m.get("players") or []]
                fresh = [s for s in sids if s and s not in known and s != cfg.MY_ACCOUNT_ID]
                n += crawl.add_players(con, fresh, 0, mid, priority=0)
        log.info("Seeded %d players not known to the main crawl", n)

    reason = crawl.Crawler(client, con).run(args.target)
    log.info("Stopped: %s. %s. Calls this session: %d", reason, crawl.stats(con), client.calls)


if __name__ == "__main__":
    main()
