"""Public demo: analyse any visitor's match from OpenDota (DECISIONS D38).

Nothing here touches STRATZ. A visitor's match is fetched from OpenDota, converted to the
canonical tables (D7) and scored by the saved model; D37 showed the model is as accurate on
OpenDota data. The page ships only small artifacts (model, benchmark peer statistics, the tables'
empty schema, report JSONs), written by scripts/export_public.py.

OpenDota is shared by every visitor, so one client is shared behind a lock: GETs stay under 54 a
minute (opendota.MIN_INTERVAL), parse requests are spaced PARSE_SPACING apart and capped per hour.
An account lookup queues parse requests for its unparsed games from the last AUTO_PARSE_DAYS days;
a background thread sends them, inside the same spacing and hourly cap (D45).
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import shutil
import tarfile
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import requests

from .config import DATA_DIR, MEDAL_NAMES, MIN_DURATION_S
from .normalize import constants, slot_index
from .opendota import STEAM64_OFFSET, OpenDota, is_parsed
from .source_check import opendota_tables
from .tables import TABLE_NAMES

PUBLIC_DIR = DATA_DIR / "public"
SCHEMA_DIR = PUBLIC_DIR / "schema"
BENCH_DIR = PUBLIC_DIR / "benchmarks"
RANK_BENCH_DIR = BENCH_DIR / "by_medal"  # one folder per medal number (D42)

OD_TRAIN_PATCHES = frozenset({61})  # OpenDota's patch index for 7.42 (all 230 cached matches)
OD_ALL_DRAFT = 22
OD_LOBBIES = {0: "normal", 7: "ranked"}
TRAIN_GAME_VERSION = 191  # STRATZ id for 7.42: sets the XP trickle and level thresholds
MEDALS = list(MEDAL_NAMES)
PARSE_SPACING = 13.0  # seconds between parse requests (autoparse.PARSE_SPACING)
PARSES_PER_HOUR = 60  # across all visitors
CACHE_KEEP = 200  # newest OpenDota responses kept on the host's disk (each ~1-3 MB)
BUNDLE_MARK = ".bundle_sha256"
BUNDLE_PARTS = ("models", "public", "reports")  # what the release archive holds (D39)
PARSES_PER_SESSION = 3
ACCOUNT_TTL = 600.0  # seconds a visitor's recent-games list is kept in memory (never on disk)
ACCOUNT_KEEP = 500
# Automatic requests only for games this recent. Valve doesn't publish how long replays are kept;
# a game of mine parsed at 18 days (D45), so the window is generous and failures are shown.
AUTO_PARSE_DAYS = 30
PARSE_WATCH_S = 20 * 60  # a requested parse counts as in progress for this long
PARSE_CHECK_S = 30.0  # how often a waiting page re-reads the account's list (shared)
AUTO_PARSE = os.environ.get("DOTAWISE_AUTO_PARSE", "1") != "0"
READY, PARSING, NOT_PARSED, FAILED = "Ready", "Parsing", "Not parsed", "Couldn't parse"

log = logging.getLogger(__name__)


def parse_match_id(text: str) -> int | None:
    """A match id from what a visitor pastes: the id itself, or an OpenDota, STRATZ or Dotabuff
    match link. Dota match ids are 9 to 11 digits."""
    s = (text or "").strip()
    m = re.search(r"matches?/(\d{9,11})", s) or re.fullmatch(r"(\d{9,11})", s)
    return int(m.group(1)) if m else None


def parse_account(text: str) -> int | None:
    """A Dota account id (Steam friend id) from what a visitor pastes: the id, a Steam64 id, or an
    OpenDota, STRATZ, Dotabuff or Steam profile link (D40). Steam custom-URL links
    (steamcommunity.com/id/<name>) need Steam's API to resolve, so they give None."""
    s = (text or "").strip()
    m = re.search(r"players?/(\d{1,10})(?!\d)", s) or re.search(r"profiles/(\d{17})(?!\d)", s)
    if m is None:
        m = re.fullmatch(r"\[?U:1:(\d{1,10})\]?", s) or re.fullmatch(r"(\d{1,10}|\d{17})", s)
    if m is None:
        return None
    n = int(m.group(1))
    if n > STEAM64_OFFSET:
        n -= STEAM64_OFFSET
    return n if 0 < n < 2**32 else None


def is_steam_custom_url(text: str) -> bool:
    return re.search(r"steamcommunity\.com/id/[^/\s]+", text or "") is not None


GAME_MODES = {1: "All Pick", 22: "All Pick", 2: "Captains Mode", 3: "Random Draft",
              4: "Single Draft", 5: "All Random", 16: "Captains Draft", 18: "Ability Draft",
              19: "Event", 23: "Turbo"}  # fmt: skip


def recent_games(
    rows: list[dict[str, Any]],
    known_parsed: set[int] | frozenset[int] = frozenset(),
    asked: set[int] | frozenset[int] = frozenset(),
    failed: set[int] | frozenset[int] = frozenset(),
) -> pl.DataFrame:
    """One row per game from OpenDota's /players/{id}/matches, for the visitor to pick from.
    `fits` marks games like the training data: All Pick (All Draft), normal or ranked, 15+ min.
    `status`: Ready (parsed; also when this server saw it parsed since the list was read),
    Parsing (asked in the last PARSE_WATCH_S), Couldn't parse (asked earlier, still not parsed:
    usually the replay is gone), or Not parsed."""
    names = constants()["hero_dname"]
    out = []
    for r in rows:
        slot = slot_index(r.get("player_slot"), 0)
        radiant = slot < 5
        mode = int(r.get("game_mode") or 0)
        lobby = int(r.get("lobby_type") or 0)
        mid = int(r["match_id"])
        start = int(r.get("start_time") or 0)
        parsed = r.get("version") is not None or mid in known_parsed
        if parsed:
            status = READY
        elif mid in asked:
            status = PARSING
        elif mid in failed:
            status = FAILED
        else:
            status = NOT_PARSED
        out.append(
            {
                "match_id": mid,
                "slot": slot,
                "hero": names.get(int(r.get("hero_id") or 0), "Unknown hero"),
                "result": "Win" if bool(r.get("radiant_win")) == radiant else "Loss",
                "played": datetime.fromtimestamp(start, UTC),
                "minutes": int(r.get("duration") or 0) // 60,
                "mode": GAME_MODES.get(mode, "Other"),
                "lobby": {0: "Normal", 7: "Ranked"}.get(lobby, "Other"),
                "kda": f"{r.get('kills', 0)}/{r.get('deaths', 0)}/{r.get('assists', 0)}",
                "parsed": parsed,
                "status": status,
                "fits": mode == OD_ALL_DRAFT
                and lobby in OD_LOBBIES
                and int(r.get("duration") or 0) >= MIN_DURATION_S,
            }
        )
    schema = {"match_id": pl.Int64, "slot": pl.Int64, "hero": pl.String, "result": pl.String,
              "played": pl.Datetime("us", "UTC"), "minutes": pl.Int64, "mode": pl.String,
              "lobby": pl.String, "kda": pl.String, "parsed": pl.Boolean, "status": pl.String,
              "fits": pl.Boolean}  # fmt: skip
    return pl.DataFrame(out, schema=schema)


def parse_candidates(games: pl.DataFrame, now: float | None = None) -> list[int]:
    """Games worth an automatic parse request, newest first: like the training data, not parsed
    or asked yet, and from the last AUTO_PARSE_DAYS days."""
    now = time.time() if now is None else now
    since = datetime.fromtimestamp(now - AUTO_PARSE_DAYS * 86400, UTC)
    return (
        games.filter(
            pl.col("fits") & (pl.col("status") == NOT_PARSED) & (pl.col("played") >= since)
        )
        .sort("played", descending=True)["match_id"]
        .to_list()
    )


def medal_of(rank_tier: int | None) -> str | None:
    if not rank_tier or not 1 <= rank_tier // 10 <= len(MEDALS):
        return None
    return MEDALS[rank_tier // 10 - 1]


def average_medal_number(raw: dict[str, Any]) -> int | None:
    """Medal number (1 Herald .. 8 Immortal) of the players' mean rank tier (the ones that show a
    rank), like STRATZ's average. Immortal (tier 80) has no stars, so a few Divine 5 players pull
    an Immortal game's mean to 78-79: when at least half are Immortal the match is Immortal, as
    STRATZ rates it (D42)."""
    ranks = [p["rank_tier"] for p in raw.get("players") or [] if p.get("rank_tier")]
    if not ranks:
        return None
    if 2 * sum(r >= 80 for r in ranks) >= len(ranks):
        return 8
    m = round(sum(ranks) / len(ranks)) // 10
    return m if 1 <= m <= len(MEDALS) else None


# ---------------------------------------------------------------- habits across games (D48)
MIN_HABIT_GAMES = 3  # fewer parsed games than this: no habits section, only the prompt to parse


def habit_picks(games: pl.DataFrame) -> list[tuple[int, int]]:
    """(match_id, slot) of the account's games that can feed habits: parsed (Ready) and like the
    training data (`fits`). Newest first, as listed."""
    g = games.filter(pl.col("fits") & (pl.col("status") == READY))
    return list(zip(g["match_id"].to_list(), g["slot"].to_list(), strict=True))


def habit_medal(raws: list[dict[str, Any]]) -> int | None:
    """One rank to compare an account's games with: the most common average medal among them
    (ties go to the lower medal).
    None when no game shows ranks."""
    medals = [m for m in (average_medal_number(r) for r in raws) if m is not None]
    if not medals:
        return None
    return min(set(medals), key=lambda m: (-medals.count(m), m))


def habit_rows(
    picks: list[tuple[dict[str, Any], int]], like: dict[str, pl.DataFrame], bench: Any
) -> pl.DataFrame:
    """The account's player in each parsed game, as standardised long rows (Benchmarks
    .match_players), ready for Benchmarks.gaps(rows, role, None). `picks`: (raw match, slot)."""
    parts = []
    for raw, slot in picks:
        t = match_tables(raw, like)
        rows = bench.match_players(t, int(raw["match_id"])).filter(pl.col("slot") == slot)
        if rows.height:
            parts.append(rows)
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


def average_medal(raw: dict[str, Any]) -> str | None:
    m = average_medal_number(raw)
    return MEDALS[m - 1] if m else None


def rank_span(medals: list[int] | tuple[int, ...]) -> str:
    """'Herald to Immortal' for the medal numbers a model was trained on (meta["medals"])."""
    ms = sorted(m for m in medals if 1 <= m <= len(MEDALS))
    return f"{MEDALS[ms[0] - 1]} to {MEDALS[ms[-1] - 1]}" if ms else "Herald to Archon"


def trained_medals(meta: dict[str, Any] | None) -> list[int]:
    """Medal numbers in a model's training data; models from before D46 were Herald..Archon."""
    return list((meta or {}).get("medals") or [1, 2, 3, 4])


def match_warnings(raw: dict[str, Any], medals: list[int] | None = None) -> list[str]:
    """Ways this match differs from the games the model was trained and tested on. Shown above
    the analysis; none of them blocks it. `medals`: the model's training ranks (trained_medals)."""
    out = []
    if raw.get("game_mode") != OD_ALL_DRAFT or raw.get("lobby_type") not in OD_LOBBIES:
        out.append(
            "This isn't a normal or ranked All Pick match. The model was trained on those only, "
            "so treat its estimates as rough."
        )
    if raw.get("patch") not in OD_TRAIN_PATCHES:
        out.append(
            "This match is from a different patch than the model (7.42). Hero and item balance "
            "differ, so the estimates may be off."
        )
    if (raw.get("duration") or 0) < MIN_DURATION_S:
        out.append("Games under 15 minutes aren't in the training data.")
    medals = medals or [1, 2, 3, 4]
    num = average_medal_number(raw)
    if num is not None and num not in medals:
        out.append(
            f"The average rank here is {MEDALS[num - 1]}. The model was trained on "
            f"{rank_span(medals)} games, so treat its estimates as rough."
        )
    elif num == 7 and 7 in medals:
        out.append(
            "At Divine the model still leans a little toward the early leader in the first "
            "10 minutes; from minute 20 it is as accurate as at other ranks."
        )
    return out


@dataclass(frozen=True)
class Player:
    slot: int
    hero_id: int
    hero: str
    is_radiant: bool

    @property
    def label(self) -> str:
        return f"{self.hero} ({'Radiant' if self.is_radiant else 'Dire'})"


def players_of(t: dict[str, pl.DataFrame]) -> list[Player]:
    """The ten players by slot, named by hero only (no player names on a public page)."""
    names = constants()["hero_dname"]
    rows = t["players"].sort("slot").select("slot", "hero_id", "is_radiant").to_dicts()
    return [
        Player(int(r["slot"]), int(r["hero_id"]), names.get(int(r["hero_id"]), str(r["hero_id"])),
               bool(r["is_radiant"]))
        for r in rows
    ]  # fmt: skip


def load_schema(schema_dir: Path = SCHEMA_DIR) -> dict[str, pl.DataFrame]:
    """Empty frames with the training tables' columns and types (saved by export_public)."""
    return {
        k: pl.read_parquet(f) for k in TABLE_NAMES if (f := schema_dir / f"{k}.parquet").exists()
    }  # noqa: E501


def save_schema(t: dict[str, pl.DataFrame], schema_dir: Path = SCHEMA_DIR) -> None:
    schema_dir.mkdir(parents=True, exist_ok=True)
    for k in TABLE_NAMES:
        if k in t:
            t[k].clear().write_parquet(schema_dir / f"{k}.parquet")


def match_tables(raw: dict[str, Any], like: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Canonical tables for one parsed OpenDota match, in the training tables' schema."""
    gv = TRAIN_GAME_VERSION if raw.get("patch") in OD_TRAIN_PATCHES else None
    t = opendota_tables([raw], {int(raw["match_id"]): gv}, like=like)
    for k, ref in like.items():  # same column types as training, so the features code agrees
        if k in t:
            t[k] = t[k].select([pl.col(c).cast(dt, strict=False) for c, dt in ref.schema.items()]
                               + [c for c in t[k].columns if c not in ref.schema])  # fmt: skip
    return t


class SharedOpenDota:
    """One OpenDota client for all visitors: a lock around every call, spaced parse requests,
    an hourly cap on them, and a background queue for automatic parse requests (D45)."""

    def __init__(
        self,
        od: OpenDota | None = None,
        per_hour: int = PARSES_PER_HOUR,
        background: bool = True,
    ) -> None:
        self.od = od or OpenDota()
        self.lock = threading.Lock()
        self.per_hour = per_hour
        self.background = background  # False: tests call drain() themselves
        self.parses: deque[float] = deque()
        self.requested: dict[int, float] = {}  # match id -> when its parse was requested
        self.queue: deque[int] = deque()
        self.queued: set[int] = set()
        self.parsed_ids: set[int] = set()  # seen parsed by this server
        self.worker: threading.Thread | None = None
        self.recent: dict[int, tuple[float, list[dict[str, Any]]]] = {}

    def match(self, match_id: int, fresh: bool = False) -> dict[str, Any] | None:
        """The match; re-fetched when a cached unparsed copy is out of date (the account list
        or an earlier fetch showed it parsed)."""
        with self.lock:
            out = self.od.match(match_id, fresh=fresh)
            if not fresh and out and not is_parsed(out) and match_id in self.parsed_ids:
                out = self.od.match(match_id, fresh=True)
            if out and is_parsed(out):
                self.parsed_ids.add(match_id)
            cache_dir = getattr(self.od, "cache_dir", None)
            if cache_dir is not None:
                prune_cache(cache_dir)
            return out

    def recent_matches(self, account_id: int, max_age: float = ACCOUNT_TTL) -> list[dict[str, Any]]:
        """The account's last 20 All Pick games, the mode the model learned from ([] if it hides
        match data or has none). Kept in memory for up to `max_age` seconds, never on disk."""
        with self.lock:
            now = time.time()
            hit = self.recent.get(account_id)
            if hit and now - hit[0] < max_age:
                return hit[1]
            path = f"/players/{account_id}/matches"
            params = {"limit": 20, "game_mode": OD_ALL_DRAFT}
            rows = self.od.request("GET", path, params, ttl=0, store=False) or []
            self.recent[account_id] = (now, rows)
            self.parsed_ids.update(int(r["match_id"]) for r in rows if r.get("version") is not None)
            if len(self.recent) > ACCOUNT_KEEP:  # drop the oldest lookups
                for k, _ in sorted(self.recent.items(), key=lambda kv: kv[1][0])[:-ACCOUNT_KEEP]:
                    del self.recent[k]
            return rows

    def account_status(self, account_id: int) -> str:
        """Why an account shows no games: 'unknown', 'private' or 'no_games'."""
        with self.lock:
            try:
                p = self.od.request("GET", f"/players/{account_id}", ttl=0, store=False) or {}
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code == 404:
                    return "unknown"
                raise
        prof = p.get("profile")
        if not prof:
            return "unknown"
        return "private" if prof.get("fh_unavailable") else "no_games"

    # ------------------------------------------------------------ parse requests

    def parse_budget_left(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        while self.parses and now - self.parses[0] > 3600:
            self.parses.popleft()
        return self.per_hour - len(self.parses)

    def _post_parse(self, match_id: int) -> None:
        """Send one parse request (caller holds the lock and has checked the budget)."""
        self.od.request("POST", f"/request/{match_id}", ttl=0)
        now = time.time()
        self.parses.append(now)
        self.requested[match_id] = now
        for m in [m for m, t in self.requested.items() if now - t > 86400]:
            del self.requested[m]  # a day later a parse is either done or failed

    def request_parse(self, match_id: int) -> str:
        """'requested', 'already' (queued, or asked in the last PARSE_WATCH_S), or 'busy'
        (hourly cap reached). A request that didn't lead to a parse can be repeated by hand."""
        with self.lock:
            recent = time.time() - self.requested.get(match_id, -1e18) < PARSE_WATCH_S
            if recent or match_id in self.queued:
                return "already"
            if self.parse_budget_left() <= 0:
                return "busy"
            wait = (self.parses[-1] + PARSE_SPACING - time.time()) if self.parses else 0
            if wait > 0:
                time.sleep(wait)
            self._post_parse(match_id)
            return "requested"

    def queue_parses(self, match_ids: list[int]) -> int:
        """Queue automatic parse requests (newest first), as many as the hourly cap leaves room
        for; a background thread sends them. Returns how many were added."""
        with self.lock:
            new = [
                m
                for m in dict.fromkeys(match_ids)
                if m not in self.requested and m not in self.queued and m not in self.parsed_ids
            ]
            new = new[: max(self.parse_budget_left() - len(self.queue), 0)]
            self.queue.extend(new)
            self.queued.update(new)
            if new and self.background and self.worker is None:
                self.worker = threading.Thread(
                    target=self.drain, name="opendota-parse-queue", daemon=True
                )
                self.worker.start()
            return len(new)

    def drain(self) -> None:
        """Send queued parse requests PARSE_SPACING apart, without holding the lock while
        waiting. Ends when the queue is empty."""
        while True:
            with self.lock:
                if not self.queue:
                    self.worker = None
                    return
                wait = (self.parses[-1] + PARSE_SPACING - time.time()) if self.parses else 0
            if wait > 0:
                time.sleep(wait)
                continue
            with self.lock:
                mid = self.queue.popleft()
                self.queued.discard(mid)
                if mid in self.requested or mid in self.parsed_ids:
                    continue
                if self.parse_budget_left() <= 0:
                    self.queued.difference_update(self.queue)
                    self.queue.clear()
                    continue
                try:
                    self._post_parse(mid)
                except requests.RequestException as e:
                    log.warning("parse request for a match failed: %s", type(e).__name__)
                    self.parses.append(time.time())  # still wait before the next one

    def asked(self, match_ids: list[int], now: float | None = None) -> set[int]:
        """Of these, the games queued or asked in the last PARSE_WATCH_S and not seen parsed."""
        now = time.time() if now is None else now
        with self.lock:
            return {
                m
                for m in match_ids
                if m not in self.parsed_ids
                and (m in self.queued or now - self.requested.get(m, -1e18) < PARSE_WATCH_S)
            }

    def failed(self, match_ids: list[int], now: float | None = None) -> set[int]:
        """Of these, the games asked more than PARSE_WATCH_S ago (within a day) and still not
        seen parsed: usually the replay is no longer available."""
        now = time.time() if now is None else now
        with self.lock:
            return {
                m
                for m in match_ids
                if m in self.requested
                and m not in self.parsed_ids
                and m not in self.queued
                and now - self.requested[m] >= PARSE_WATCH_S
            }

    def known_parsed(self) -> set[int]:
        with self.lock:
            return set(self.parsed_ids)


def prune_cache(cache_dir: Path, keep: int = CACHE_KEEP) -> int:
    """Delete all but the `keep` newest cached responses, so a hosted demo's disk stays small.
    Returns how many files were deleted."""
    files = sorted(cache_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in files[keep:]:
        f.unlink(missing_ok=True)
    return max(len(files) - keep, 0)


def write_bundle_archive(bundle: Path, archive: Path) -> str:
    """Pack the parts of an exported bundle the demo needs into a .tar.gz; returns its sha256."""
    with tarfile.open(archive, "w:gz") as tar:
        for part in BUNDLE_PARTS:
            tar.add(bundle / part, arcname=part)
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def _download(url: str) -> bytes:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def ensure_bundle(
    dest: Path, url: str, sha256: str, fetch: Callable[[str], bytes] = _download
) -> bool:
    """Make sure the public bundle with this checksum is unpacked at `dest` (D39).

    Downloads the release archive only when `dest` holds no bundle or another version, checks its
    sha256 before unpacking (the model is a pickle, so an unchecked file must never be loaded), and
    swaps the folder in whole. Returns True when it downloaded."""
    mark = dest / BUNDLE_MARK
    if mark.exists() and mark.read_text().strip() == sha256:
        return False
    data = fetch(url)
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ValueError(f"bundle checksum mismatch: expected {sha256[:12]}, got {got[:12]}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".bundle-"))
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(tmp, filter="data")  # refuses absolute paths, "..", links outside
    (tmp / BUNDLE_MARK).write_text(sha256)
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return True


__all__ = [
    "GAME_MODES",
    "Player",
    "SharedOpenDota",
    "average_medal",
    "average_medal_number",
    "ensure_bundle",
    "is_parsed",
    "is_steam_custom_url",
    "load_schema",
    "match_tables",
    "match_warnings",
    "rank_span",
    "trained_medals",
    "parse_candidates",
    "parse_account",
    "parse_match_id",
    "players_of",
    "prune_cache",
    "recent_games",
    "MIN_HABIT_GAMES",
    "habit_medal",
    "habit_picks",
    "habit_rows",
    "save_schema",
    "write_bundle_archive",
]
