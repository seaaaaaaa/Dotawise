"""Resumable, deduplicated STRATZ crawl (SPEC §4.1).

State lives in SQLite (data/crawl_state.sqlite) so the crawl can stop and resume at any point
and other processes can read progress while it runs. Raw detail responses are appended as
gzipped JSON batches under data/raw/stratz/details/.

Loop:
  - if >= DETAIL_BATCH matches await details: fetch them (10 per call), apply detail filters,
    store raw JSON, and enqueue their players (Crusader matches' players get priority);
  - else: list matches for the next 5 queued players and keep those passing the pre-match
    filter.
Stop when the kept-match target is met, the frontier is exhausted, or the yield of new kept
matches over the last `yield_window` listing calls falls below `min_yield` per call.
"""

from __future__ import annotations

import gzip
import json
import logging
import sqlite3
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import DETAIL_BATCH, LIST_BATCH, PATCH_IDS, STATE_DB, STRATZ_RAW
from .filters import detail_reason, is_crusader, listing_reason
from .stratz import ComplexityError

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
  steam_id INTEGER PRIMARY KEY,
  status TEXT NOT NULL DEFAULT 'queued',      -- queued | listed
  priority INTEGER NOT NULL DEFAULT 1,        -- 0 = seen in a Crusader match (listed first)
  depth INTEGER NOT NULL,                     -- 0 = seed (from my games)
  found_via_match INTEGER,                    -- provenance: match that introduced the player
  added_at REAL NOT NULL,
  listed_at REAL,
  n_listed INTEGER
);
CREATE INDEX IF NOT EXISTS players_queue ON players(status, priority, depth, added_at);
CREATE TABLE IF NOT EXISTS matches (
  match_id INTEGER PRIMARY KEY,
  status TEXT NOT NULL,                       -- skipped | pending | kept | rejected
  reason TEXT,
  rank INTEGER, game_version_id INTEGER, lobby_type TEXT, game_mode TEXT,
  start_time INTEGER, duration INTEGER,
  found_via_player INTEGER,                   -- provenance: whose listing surfaced it
  found_depth INTEGER,
  first_seen_at REAL NOT NULL,
  fetched_at REAL,
  raw_file TEXT
);
CREATE INDEX IF NOT EXISTS matches_status ON matches(status);
CREATE TABLE IF NOT EXISTS calls (ts REAL NOT NULL, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS calls_ts ON calls(ts);
CREATE TABLE IF NOT EXISTS listing_log (
  ts REAL NOT NULL, n_players INTEGER, n_returned INTEGER, n_new INTEGER, n_new_kept INTEGER
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class StratzLike(Protocol):
    def list_player_matches(self, steam_ids: Sequence[int]) -> list[dict[str, Any]]: ...
    def match_details(self, match_ids: Sequence[int]) -> dict[int, dict[str, Any] | None]: ...


def connect(path: Path = STATE_DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def call_history(con: sqlite3.Connection, since: float) -> list[float]:
    return [r[0] for r in con.execute("SELECT ts FROM calls WHERE ts > ?", (since,))]


def record_call(con: sqlite3.Connection, ts: float, kind: str = "stratz") -> None:
    con.execute("INSERT INTO calls(ts, kind) VALUES (?, ?)", (ts, kind))
    con.commit()


def add_players(
    con: sqlite3.Connection,
    steam_ids: Iterable[int | None],
    depth: int,
    via_match: int | None,
    priority: int = 1,
) -> int:
    """Queue unseen players; upgrade priority of already-queued ones. Returns # new."""
    now = time.time()
    new = 0
    for sid in steam_ids:
        if not sid:  # anonymous profiles come back as null/0
            continue
        cur = con.execute(
            "INSERT OR IGNORE INTO players(steam_id, priority, depth, found_via_match, added_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (int(sid), priority, depth, via_match, now),
        )
        if cur.rowcount:
            new += 1
        elif priority == 0:
            con.execute(
                "UPDATE players SET priority = 0 WHERE steam_id = ? AND status = 'queued'",
                (int(sid),),
            )
    con.commit()
    return new


@dataclass
class CrawlStats:
    kept: int
    pending: int
    rejected: int
    skipped: int
    queued_players: int
    listed_players: int
    calls_total: int


def stats(con: sqlite3.Connection, patch_ids: Sequence[int] = PATCH_IDS) -> CrawlStats:
    """Counts; `kept` covers the active patch only, so a new-patch round has its own target."""
    by_status = dict(con.execute("SELECT status, COUNT(*) FROM matches GROUP BY status").fetchall())
    marks = ",".join("?" * len(patch_ids))
    kept = con.execute(
        f"SELECT COUNT(*) FROM matches WHERE status='kept' AND game_version_id IN ({marks})",
        tuple(patch_ids),
    ).fetchone()[0]
    p = dict(con.execute("SELECT status, COUNT(*) FROM players GROUP BY status").fetchall())
    calls = con.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    return CrawlStats(
        kept=kept,
        pending=by_status.get("pending", 0),
        rejected=by_status.get("rejected", 0),
        skipped=by_status.get("skipped", 0),
        queued_players=p.get("queued", 0),
        listed_players=p.get("listed", 0),
        calls_total=calls,
    )


def start_new_round(con: sqlite3.Connection, patch_ids: Sequence[int]) -> tuple[int, int]:
    """New patch: list every known player again, and revive matches skipped only for patch.

    Returns (players re-queued, matches revived). Deduplication is unchanged: a match id is
    still fetched at most once.
    """
    players = con.execute("UPDATE players SET status='queued' WHERE status='listed'").rowcount
    marks = ",".join("?" * len(patch_ids))
    revived = con.execute(
        f"UPDATE matches SET status='pending', reason=NULL "
        f"WHERE status='skipped' AND reason='patch' AND game_version_id IN ({marks})",
        tuple(patch_ids),
    ).rowcount
    con.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('round_patch_ids', ?)",
        (json.dumps(list(patch_ids)),),
    )
    con.execute("DELETE FROM listing_log")  # yield stop rule restarts for the new round
    con.commit()
    return players, revived


class Crawler:
    def __init__(
        self,
        client: StratzLike,
        con: sqlite3.Connection,
        raw_dir: Path = STRATZ_RAW / "details",
        detail_batch: int = DETAIL_BATCH,
        list_batch: int = LIST_BATCH,
        yield_window: int = 50,
        min_yield: float = 5.0,
    ) -> None:
        self.client = client
        self.con = con
        self.raw_dir = raw_dir
        self.detail_batch = detail_batch
        self.list_batch = list_batch
        self.yield_window = yield_window
        self.min_yield = min_yield

    # ---- one step of each kind ----------------------------------------------------------

    def list_step(self) -> int:
        """List the next batch of queued players. Returns # new kept (pending) matches."""
        rows = self.con.execute(
            "SELECT steam_id, depth FROM players WHERE status = 'queued' "
            "ORDER BY priority, depth, added_at LIMIT ?",
            (self.list_batch,),
        ).fetchall()
        if not rows:
            return 0
        depth_of = dict(rows)
        result = self.client.list_player_matches(list(depth_of))
        now = time.time()
        n_returned = n_new = n_kept = 0
        counts: dict[int, int] = {}
        for p in result:
            sid = int(p["steamAccountId"])
            ms = p.get("matches") or []
            counts[sid] = len(ms)
            for m in ms:
                n_returned += 1
                reason = listing_reason(m)
                status = "skipped" if reason else "pending"
                cur = self.con.execute(
                    "INSERT OR IGNORE INTO matches(match_id, status, reason, rank, game_version_id,"
                    " lobby_type, game_mode, start_time, duration, found_via_player, found_depth,"
                    " first_seen_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        int(m["id"]),
                        status,
                        reason,
                        m.get("rank"),
                        m.get("gameVersionId"),
                        m.get("lobbyType"),
                        m.get("gameMode"),
                        m.get("startDateTime"),
                        m.get("durationSeconds"),
                        sid,
                        depth_of.get(sid, 0),
                        now,
                    ),
                )
                if cur.rowcount:
                    n_new += 1
                    n_kept += status == "pending"
        for sid in depth_of:
            self.con.execute(
                "UPDATE players SET status='listed', listed_at=?, n_listed=? WHERE steam_id=?",
                (now, counts.get(sid, 0), sid),
            )
        self.con.execute(
            "INSERT INTO listing_log VALUES (?,?,?,?,?)",
            (now, len(depth_of), n_returned, n_new, n_kept),
        )
        self.con.commit()
        return n_kept

    def detail_step(self) -> int:
        """Fetch details for up to `detail_batch` pending matches. Returns # kept."""
        rows = self.con.execute(
            "SELECT match_id, found_depth FROM matches WHERE status = 'pending' "
            "ORDER BY first_seen_at LIMIT ?",
            (self.detail_batch,),
        ).fetchall()
        if not rows:
            return 0
        ids = [r[0] for r in rows]
        depth_of = dict(rows)
        try:
            details = self.client.match_details(ids)
        except ComplexityError:
            if self.detail_batch == 1:
                raise
            self.detail_batch = max(1, self.detail_batch // 2)
            log.warning("query too complex; detail batch reduced to %d", self.detail_batch)
            return 0
        now = time.time()
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        fname = self.raw_dir / f"batch_{int(now * 1000)}_{ids[0]}.json.gz"
        tmp = fname.with_suffix(".tmp")  # write then rename: readers never see a partial file
        with gzip.open(tmp, "wt") as f:
            json.dump({"fetched_at": now, "matches": [details.get(i) for i in ids]}, f)
        tmp.replace(fname)
        kept = 0
        for mid in ids:
            m = details.get(mid)
            reason = detail_reason(m)
            status = "rejected" if reason else "kept"
            self.con.execute(
                "UPDATE matches SET status=?, reason=?, fetched_at=?, raw_file=? WHERE match_id=?",
                (status, reason, now, fname.name, mid),
            )
            if m:  # matches seeded by id (no listing) get their pre-match facts here
                self.con.execute(
                    "UPDATE matches SET rank=COALESCE(rank, ?), "
                    "game_version_id=COALESCE(game_version_id, ?), "
                    "lobby_type=COALESCE(lobby_type, ?), game_mode=COALESCE(game_mode, ?), "
                    "start_time=COALESCE(start_time, ?), duration=COALESCE(duration, ?) "
                    "WHERE match_id=?",
                    (m.get("rank"), m.get("gameVersionId"), m.get("lobbyType"),
                     m.get("gameMode"), m.get("startDateTime"), m.get("durationSeconds"), mid),
                )  # fmt: skip
            if m and reason is None:
                kept += 1
                prio = 0 if is_crusader(m.get("rank")) else 1
                add_players(
                    self.con,
                    (p.get("steamAccountId") for p in m.get("players") or []),
                    depth=depth_of[mid] + 1,
                    via_match=mid,
                    priority=prio,
                )
        self.con.commit()
        return kept

    # ---- main loop ------------------------------------------------------------------------

    def recent_yield(self) -> float | None:
        rows = self.con.execute(
            "SELECT n_new_kept FROM listing_log ORDER BY rowid DESC LIMIT ?", (self.yield_window,)
        ).fetchall()
        if len(rows) < self.yield_window:
            return None
        return sum(r[0] for r in rows) / len(rows)

    def run(self, target: int, max_calls: int | None = None) -> str:
        """Crawl until `target` kept matches. Returns the stop reason."""
        calls = 0
        while True:
            s = stats(self.con)
            if s.kept >= target:
                return "target"
            if max_calls is not None and calls >= max_calls:
                return "max_calls"
            if s.pending >= self.detail_batch or (s.pending and not s.queued_players):
                self.detail_step()
            elif s.queued_players:
                y = self.recent_yield()
                if y is not None and y < self.min_yield and not s.pending:
                    return "low_yield"
                self.list_step()
            else:
                return "exhausted"
            calls += 1
            if calls % 25 == 0:
                s = stats(self.con)
                log.info(
                    "kept=%d pending=%d rejected=%d queued_players=%d calls=%d yield=%s",
                    s.kept,
                    s.pending,
                    s.rejected,
                    s.queued_players,
                    s.calls_total,
                    f"{self.recent_yield():.1f}" if self.recent_yield() is not None else "-",
                )
