"""Raw JSON -> canonical Parquet tables (+ DuckDB views).

Sources, in priority order (first wins per match_id):
  1. data/raw/stratz/mine/      my games, STRATZ details
  2. data/raw/stratz/details/   crawl batches
  3. data/raw/opendota/mine/    my games STRATZ hasn't parsed (OpenDota fallback)

Every match row gets: is_mine, keep (passes filters.detail_reason), reject_reason, medal,
is_crusader. Training code must use `keep AND NOT is_mine`; see DEFINITIONS.md.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from .config import (
    ALL_DRAFT_MODE,
    ALLOWED_LOBBIES,
    BAD_LEAVER,
    MIN_DURATION_S,
    MY_ACCOUNT_ID,
    OPENDOTA_RAW,
    STRATZ_RAW,
    TABLES_DIR,
)
from .filters import detail_reason, medal
from .normalize import Tables, opendota_to_canonical, stratz_to_canonical

log = logging.getLogger(__name__)
TABLE_NAMES = ("matches", "players", "team_minute", "player_minute", "events")


def iter_batches(folder: Path) -> Iterator[dict[str, Any]]:
    for f in sorted(folder.glob("*.json.gz")):
        with gzip.open(f, "rt") as fh:
            body = json.load(fh)
        for m in body.get("matches") or []:
            if m:
                yield m


def canonical_reason(t: Tables) -> str | None:
    """Filters for OpenDota-sourced matches (no STRATZ rank, so no bracket check)."""
    m = t["matches"][0]
    if m["game_mode"] != ALL_DRAFT_MODE:
        return f"mode:{m['game_mode']}"
    if m["lobby_type"] not in ALLOWED_LOBBIES:
        return f"lobby:{m['lobby_type']}"
    if (m["duration_s"] or 0) < MIN_DURATION_S:
        return "short"
    if any((p["leaver_status"] or "NONE") in BAD_LEAVER for p in t["players"]):
        return "leaver"
    return None


def _add(acc: Tables, t: Tables) -> None:
    for k in TABLE_NAMES:
        acc[k].extend(t[k])


UNPARSED_REASONS = {"no_leads", "unparsed_player"}


def build_tables(
    stratz_dirs: tuple[Path, ...] = (STRATZ_RAW / "mine", STRATZ_RAW / "details"),
    opendota_mine: Path = OPENDOTA_RAW / "mine",
    out_dir: Path = TABLES_DIR,
    my_account_id: int = MY_ACCOUNT_ID,
) -> dict[str, int]:
    acc: Tables = {k: [] for k in TABLE_NAMES}
    seen: set[int] = set()
    meta: list[dict[str, Any]] = []

    def register(mid: int, reason: str | None, steam_ids: list[Any], rank: Any) -> None:
        mine = my_account_id in {s for s in steam_ids if s}
        if mine and reason == "bracket":
            reason = None  # the rank filter shapes training data; my games are all kept
        meta.append(
            {
                "match_id": mid,
                "keep": reason is None,
                "reject_reason": reason,
                "is_mine": mine,
                "medal": medal(rank),
            }
        )

    # An unparsed record must not shadow a parsed one of the same match, from either source.
    od_ids = {int(f.stem) for f in opendota_mine.glob("*.json")}
    parsed_ids = od_ids | {
        int(m["id"])
        for folder in stratz_dirs
        for m in iter_batches(folder)
        if detail_reason(m) not in UNPARSED_REASONS | {"missing"}
    }

    for folder in stratz_dirs:
        for m in iter_batches(folder):
            mid = int(m["id"])
            if mid in seen:
                continue
            reason = detail_reason(m)
            if reason == "missing" or (reason in UNPARSED_REASONS and mid in parsed_ids):
                continue
            seen.add(mid)
            try:
                _add(acc, stratz_to_canonical(m))
            except (KeyError, TypeError, ValueError) as e:
                log.warning("skipping malformed STRATZ match %s: %s", mid, e)
                continue
            register(mid, reason, [p.get("steamAccountId") for p in m["players"]], m.get("rank"))

    for f in sorted(opendota_mine.glob("*.json")):
        m = json.loads(f.read_text())
        mid = int(m["match_id"])
        if mid in seen:
            continue
        seen.add(mid)
        t = opendota_to_canonical(m, game_version_id=m.get("_stratz_game_version_id"))
        _add(acc, t)
        register(mid, canonical_reason(t), [p.get("account_id") for p in m["players"]], None)

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    meta_df = pl.DataFrame(meta) if meta else None
    for name in TABLE_NAMES:
        df = pl.DataFrame(acc[name], infer_schema_length=None) if acc[name] else pl.DataFrame()
        if name == "matches" and meta_df is not None and df.height:
            df = df.join(meta_df, on="match_id", how="left").with_columns(
                (pl.col("medal") == 3).alias("is_crusader")
            )
        df.write_parquet(out_dir / f"{name}.parquet")
        counts[name] = df.height
    return counts


def connect(tables_dir: Path = TABLES_DIR) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with one view per Parquet table."""
    con = duckdb.connect()
    for name in TABLE_NAMES:
        p = tables_dir / f"{name}.parquet"
        if p.exists():
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{p.as_posix()}')")
    return con
