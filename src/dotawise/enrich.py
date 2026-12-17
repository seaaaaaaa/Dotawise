"""Fetch extra STRATZ fields for matches already crawled (e.g. per-minute inventories for Aegis).

Resumable and deduplicated like the crawl: progress lives in the same SQLite state DB (table
`enrich`), raw responses go to data/raw/stratz/enrich_<name>/ as gzipped JSON batches written
atomically, and every call goes through the shared rate limiter and call log (90% of each limit).
"""

from __future__ import annotations

import gzip
import json
import logging
import sqlite3
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from .config import STRATZ_RAW
from .stratz import ComplexityError, StratzClient

log = logging.getLogger(__name__)

ENRICH_SCHEMA = """
CREATE TABLE IF NOT EXISTS enrich (
    name TEXT NOT NULL,
    match_id INTEGER NOT NULL,
    status TEXT NOT NULL,          -- done | missing
    fetched_at REAL,
    PRIMARY KEY (name, match_id)
);
"""

# Per-minute inventory snapshots (Aegis = item 117, Cheese = 33). Validated by a live probe.
INVENTORY_FRAGMENT = """
fragment E on MatchType {
  id
  players {
    playerSlot isRadiant
    stats { inventoryReport { item0 { itemId } item1 { itemId } item2 { itemId }
      item3 { itemId } item4 { itemId } item5 { itemId }
      backPack0 { itemId } backPack1 { itemId } backPack2 { itemId } } }
  }
}"""

FRAGMENTS = {"inventory": INVENTORY_FRAGMENT}


def enrich_query(fragment: str, ids: Sequence[int]) -> str:
    body = " ".join(f"m{i}: match(id: {int(mid)}) {{ ...E }}" for i, mid in enumerate(ids))
    return f"query {{ {body} }}\n{fragment}"


def todo(con: sqlite3.Connection, name: str, candidates: Sequence[int]) -> list[int]:
    con.executescript(ENRICH_SCHEMA)
    done = {r[0] for r in con.execute("SELECT match_id FROM enrich WHERE name = ?", (name,))}
    seen: set[int] = set()
    out = []
    for mid in candidates:
        if mid not in done and mid not in seen:
            seen.add(mid)
            out.append(int(mid))
    return out


def run(
    client: StratzClient,
    con: sqlite3.Connection,
    name: str,
    candidates: Sequence[int],
    batch: int = 10,
    max_calls: int | None = None,
    raw_root: Path = STRATZ_RAW,
) -> dict[str, int]:
    """Fetch `name` fields for candidates not done yet. Returns counts for this session."""
    fragment = FRAGMENTS[name]
    out_dir = raw_root / f"enrich_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    queue = todo(con, name, candidates)
    stats = {"done": 0, "missing": 0, "calls": 0, "remaining": len(queue)}
    i = 0
    while i < len(queue):
        if max_calls is not None and stats["calls"] >= max_calls:
            break
        ids = queue[i : i + batch]
        try:
            data = client.query(enrich_query(fragment, ids))
        except ComplexityError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            log.warning("query too complex; enrich batch reduced to %d", batch)
            continue
        stats["calls"] += 1
        now = time.time()
        matches = [data.get(f"m{k}") for k in range(len(ids))]
        fname = out_dir / f"batch_{int(now * 1000)}_{ids[0]}.json.gz"
        tmp = fname.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            json.dump({"fetched_at": now, "ids": ids, "matches": matches}, f)
        tmp.replace(fname)
        for mid, m in zip(ids, matches, strict=True):
            status = "done" if m else "missing"
            stats[status] += 1
            con.execute(
                "INSERT OR REPLACE INTO enrich(name, match_id, status, fetched_at)"
                " VALUES (?,?,?,?)",
                (name, mid, status, now),
            )
        con.commit()
        i += len(ids)
        stats["remaining"] = len(queue) - i
        if stats["calls"] % 20 == 0:
            log.info("enrich %s: %s", name, stats)
    return stats


def iter_enriched(name: str, raw_root: Path = STRATZ_RAW) -> Iterator[dict[str, Any]]:
    for f in sorted((raw_root / f"enrich_{name}").glob("*.json.gz")):
        with gzip.open(f, "rt") as fh:
            for m in json.load(fh)["matches"]:
                if m:
                    yield m
