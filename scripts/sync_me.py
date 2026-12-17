"""Sync my own games on the current patch.

My match ids come from STRATZ's player listing, or from OpenDota when STRATZ hides it (my account
is anonymous on STRATZ, so its listing is empty; DECISIONS D13). STRATZ details are then fetched by
id, 10 per call. For games STRATZ has not parsed, OpenDota's parse is saved as a fallback.

    uv run python scripts/sync_me.py            # then: uv run python scripts/build_tables.py
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import sys
import time

from dotawise.config import (
    DETAIL_BATCH,
    MY_ACCOUNT_ID,
    OPENDOTA_RAW,
    PATCH_IDS,
    PATCH_START_TS,
    STRATZ_RAW,
)
from dotawise.opendota import OpenDota, is_parsed

log = logging.getLogger("sync_me")


def stratz_sync() -> tuple[set[int], set[int], dict[int, int]]:
    """Return (all my 7.42 ids, ids STRATZ has parsed, id -> gameVersionId)."""
    from dotawise.crawl import call_history, connect, record_call
    from dotawise.ratelimit import RateLimiter
    from dotawise.stratz import StratzClient

    con = connect()
    limiter = RateLimiter(
        history=call_history(con, time.time() - 86400), on_call=lambda t: record_call(con, t)
    )
    c = StratzClient(limiter)
    mine: list[dict] = []
    for skip in range(0, 500, 100):
        page = c.player_matches(MY_ACCOUNT_ID, take=100, skip=skip)
        mine += page
        if len(page) < 100:
            break
    if mine:
        ids = {int(m["id"]) for m in mine if m.get("parsedDateTime")}
        all_ids = {int(m["id"]) for m in mine}
    else:
        log.info("STRATZ hides my match list (anonymous account); taking ids from OpenDota")
        ids = all_ids = opendota_my_ids()
    version: dict[int, int] = {int(m["id"]): m.get("gameVersionId") for m in mine}
    out = STRATZ_RAW / "mine"
    out.mkdir(parents=True, exist_ok=True)
    have: set[int] = set()
    for f in out.glob("*.json.gz"):
        with gzip.open(f, "rt") as fh:
            for m in json.load(fh)["matches"]:
                if m and m.get("parsedDateTime") and (m.get("players") or [{}])[0].get("stats"):
                    have.add(int(m["id"]))
    todo = sorted(ids - have)
    for k in range(0, len(todo), DETAIL_BATCH):
        batch = todo[k : k + DETAIL_BATCH]
        details = c.match_details(batch)

        def parsed(m: dict | None) -> bool:
            return bool(
                m and m.get("parsedDateTime") and (m.get("players") or [{}])[0].get("stats")
            )

        # Save only batches with newly parsed games: unparsed ones are re-checked every hour
        # and would otherwise pile up as identical files (and force a table rebuild).
        if any(parsed(m) for m in details.values()):
            fname = out / f"mine_{int(time.time() * 1000)}_{batch[0]}.json.gz"
            with gzip.open(fname, "wt") as fh:
                json.dump({"fetched_at": time.time(), "matches": list(details.values())}, fh)
        for i, m in details.items():
            if m:
                version[i] = m.get("gameVersionId")
            if m and m.get("parsedDateTime") and (m.get("players") or [{}])[0].get("stats"):
                have.add(i)
    log.info(
        "STRATZ: %d of my games on patch %s, %d parsed and stored (%d calls)",
        len(all_ids),
        PATCH_IDS,
        len(have & all_ids),
        c.calls,
    )
    return all_ids, have, version


def opendota_my_ids() -> set[int]:
    """My match ids since the active patch started, from OpenDota's player listing."""
    start_742 = PATCH_START_TS
    days = int((time.time() - start_742) / 86400) + 1
    ms = OpenDota().request(
        "GET",
        f"/players/{MY_ACCOUNT_ID}/matches",
        {"date": days, "project": ["match_id", "start_time", "game_mode"]},
    )
    return {int(m["match_id"]) for m in ms if m["start_time"] >= start_742}


def opendota_sync(ids: set[int] | None, stratz_have: set[int], version: dict[int, int]) -> None:
    od = OpenDota()
    if ids is None:  # no token
        ids = opendota_my_ids()
    out = OPENDOTA_RAW / "mine"
    out.mkdir(parents=True, exist_ok=True)
    saved = 0
    for mid in sorted(ids - stratz_have):
        m = od.match(mid)
        if is_parsed(m):
            m["_stratz_game_version_id"] = version.get(mid)
            (out / f"{mid}.json").write_text(json.dumps(m))
            saved += 1
    log.info(
        "OpenDota: checked %d of my games without STRATZ data; %d parsed there, saved as fallback",
        len(ids - stratz_have),
        saved,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    if os.environ.get("STRATZ_TOKEN", "").strip():
        ids, have, version = stratz_sync()
        opendota_sync(ids, have, version)
    else:
        log.warning("STRATZ_TOKEN not set: OpenDota-only sync")
        opendota_sync(None, set(), {})


if __name__ == "__main__":
    main()
