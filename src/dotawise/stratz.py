"""STRATZ GraphQL client and the queries this project uses.

The token comes only from the STRATZ_TOKEN environment variable (config.py loads a gitignored
.env into the environment). It is never printed, logged, stored, or included in exceptions.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

import requests

from .config import LIST_TAKE, PATCH_IDS
from .ratelimit import RateLimiter

URL = "https://api.stratz.com/graphql"
log = logging.getLogger(__name__)


class StratzError(RuntimeError):
    pass


class ComplexityError(StratzError):
    """Query exceeded STRATZ's complexity budget: retry with a smaller batch."""


class MissingTokenError(StratzError):
    pass


_PATCHES = ", ".join(str(p) for p in PATCH_IDS)

LIST_QUERY = f"""
query($ids: [Long]!) {{
  players(steamAccountIds: $ids) {{
    steamAccountId
    matches(request: {{take: {LIST_TAKE}, gameVersionIds: [{_PATCHES}], isParsed: true}}) {{
      id rank bracket averageRank gameVersionId lobbyType gameMode startDateTime durationSeconds
    }}
  }}
}}"""

# Players of one account's recent matches (used for seeding and for syncing my games).
MY_MATCHES_QUERY = f"""
query($id: Long!, $take: Int!, $skip: Int!) {{
  player(steamAccountId: $id) {{
    matches(request: {{take: $take, skip: $skip, gameVersionIds: [{_PATCHES}]}}) {{
      id rank bracket gameVersionId lobbyType gameMode startDateTime durationSeconds
      parsedDateTime players {{ steamAccountId }}
    }}
  }}
}}"""

DETAIL_FRAGMENT = """
fragment D on MatchType {
  id didRadiantWin durationSeconds startDateTime endDateTime gameVersionId lobbyType gameMode
  bracket rank averageRank actualRank regionId parsedDateTime firstBloodTime numHumanPlayers
  radiantNetworthLeads radiantExperienceLeads radiantKills direKills winRates predictedWinRates
  towerDeaths { time npcId isRadiant attacker }
  pickBans { isPick heroId order isRadiant bannedHeroId }
  players {
    steamAccountId playerSlot heroId isRadiant isVictory position lane role roleBasic
    kills deaths assists leaverStatus numLastHits numDenies goldPerMinute experiencePerMinute
    networth level imp partyId intentionalFeeding
    stats {
      networthPerMinute goldPerMinute experiencePerMinute lastHitsPerMinute deniesPerMinute
      heroDamagePerMinute campStack level
      itemPurchases { time itemId }
      wards { time type positionX positionY }
      killEvents { time target positionX positionY isSolo isGank }
      deathEvents { time attacker positionX positionY timeDead goldLost isBurst }
      assistEvents { time target }
    }
  }
}"""


def detail_query(match_ids: Sequence[int]) -> str:
    """One query holding up to ~10 aliased single-match lookups (the batch query is admin-only)."""
    body = " ".join(f"m{i}: match(id: {int(mid)}) {{ ...D }}" for i, mid in enumerate(match_ids))
    return "query { " + body + " }" + DETAIL_FRAGMENT


class StratzClient:
    def __init__(
        self,
        limiter: RateLimiter,
        token: str | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 6,
    ) -> None:
        tok = token if token is not None else os.environ.get("STRATZ_TOKEN", "").strip()
        if not tok:
            raise MissingTokenError(
                "STRATZ_TOKEN is not set. Put it in .env (gitignored) or export it in your shell."
            )
        self._session = session or requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {tok}",
                "User-Agent": "STRATZ_API",
                "Content-Type": "application/json",
            }
        )
        del tok
        self.limiter = limiter
        self.sleep = sleep
        self.max_retries = max_retries
        self.calls = 0

    def __repr__(self) -> str:  # never expose headers
        return f"StratzClient(calls={self.calls})"

    def query(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = json.dumps({"query": query, "variables": variables or {}})
        delay = 5.0
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire()
            self.calls += 1
            try:
                r = self._session.post(URL, data=payload, timeout=120)
            except requests.RequestException as e:
                if attempt == self.max_retries:
                    raise StratzError(f"network error: {e.__class__.__name__}") from None
                log.warning("network error (%s), retry in %.0fs", e.__class__.__name__, delay)
                self.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            self.limiter.observe_headers(r.headers)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == self.max_retries:
                    raise StratzError(f"HTTP {r.status_code} after {attempt + 1} attempts")
                ra = r.headers.get("Retry-After", "")
                pause = float(ra) if ra.replace(".", "", 1).isdigit() else delay
                log.warning("HTTP %s, backing off %.0fs", r.status_code, pause)
                self.sleep(pause)
                delay = min(delay * 2, 300)
                continue
            if r.status_code in (401, 403):
                raise StratzError(f"HTTP {r.status_code}: token rejected or missing permission")
            try:
                body = r.json()
            except ValueError:
                raise StratzError(f"HTTP {r.status_code}: non-JSON response") from None
            errors = body.get("errors") or []
            if errors:
                msgs = "; ".join(str(e.get("message", ""))[:200] for e in errors)
                if "complex" in msgs.lower():
                    raise ComplexityError(msgs)
                if body.get("data") is None:
                    raise StratzError(f"GraphQL error: {msgs}")
                log.warning("partial GraphQL errors: %s", msgs)
            if r.status_code != 200:
                raise StratzError(f"HTTP {r.status_code}")
            return body.get("data") or {}
        raise StratzError("unreachable")

    # ---- typed helpers -------------------------------------------------------------------

    def list_player_matches(self, steam_ids: Sequence[int]) -> list[dict[str, Any]]:
        data = self.query(LIST_QUERY, {"ids": [int(s) for s in steam_ids]})
        return [p for p in (data.get("players") or []) if p]

    def player_matches(self, steam_id: int, take: int = 100, skip: int = 0) -> list[dict]:
        data = self.query(MY_MATCHES_QUERY, {"id": int(steam_id), "take": take, "skip": skip})
        return ((data.get("player") or {}).get("matches")) or []

    def match_details(self, match_ids: Sequence[int]) -> dict[int, dict[str, Any] | None]:
        data = self.query(detail_query(match_ids))
        return {int(mid): data.get(f"m{i}") for i, mid in enumerate(match_ids)}
