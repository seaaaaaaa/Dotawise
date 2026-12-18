"""OpenDota client (ported from the feasibility check's dota_feasibility.py).

Free tier: we stay under 54 requests/minute (90% of 60), back off on 429/5xx (honouring
Retry-After), and cache GET bodies under data/raw/opendota/cache/. Parsed matches are cached
forever.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from .config import OPENDOTA_RAW

API = "https://api.opendota.com/api"
CACHE_DIR = OPENDOTA_RAW / "cache"
MIN_INTERVAL = 60 / 54  # 90% of the free tier's 60 per minute
HOUR = 3600
STEAM64_OFFSET = 76561197960265728

log = logging.getLogger(__name__)


def is_parsed(m: dict[str, Any] | None) -> bool:
    if not m:
        return False
    if m.get("version") is not None:
        return True
    return any(p.get("gold_t") for p in m.get("players") or [])


def normalise_account_id(raw: str | int) -> int:
    n = int(str(raw).strip())
    return n - STEAM64_OFFSET if n > STEAM64_OFFSET else n


class OpenDota:
    def __init__(self, cache_dir: Path = CACHE_DIR, refresh: bool = False) -> None:
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "dotawise/0.1"
        self.cache_dir = cache_dir
        self.refresh = refresh
        self.last = 0.0
        self.calls = 0
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, method: str, path: str, params: Any) -> Path:
        key = f"{method} {path} {json.dumps(params or {}, sort_keys=True)}"
        digest = hashlib.sha1(key.encode()).hexdigest()[:12]
        safe = path.strip("/").replace("/", "_")[:60]
        return self.cache_dir / f"{safe}__{method.lower()}__{digest}.json"

    def peek(self, path: str, params: Any = None) -> Any:
        cp = self._cache_path("GET", path, params)
        return json.loads(cp.read_text())["body"] if cp.exists() else None

    def _throttle(self) -> None:
        wait = self.last + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.last = time.monotonic()

    def request(
        self,
        method: str,
        path: str,
        params: Any = None,
        ttl: float = 6 * HOUR,
        retries: int = 5,
        store: bool = True,
    ) -> Any:
        """`store=False` neither reads nor writes the disk cache (used for visitors' account
        lookups, so no account id is left on the host's disk)."""
        cp = self._cache_path(method, path, params)
        if (
            method == "GET"
            and store
            and ttl > 0
            and not self.refresh
            and cp.exists()
            and time.time() - cp.stat().st_mtime < ttl
        ):
            return json.loads(cp.read_text())["body"]
        delay = 2.0
        for attempt in range(retries + 1):
            self._throttle()
            self.calls += 1
            try:
                r = self.s.request(method, API + path, params=params, timeout=30)
            except requests.RequestException as e:
                if attempt == retries:
                    raise
                log.warning(
                    "network error on %s (%s), retry in %.0fs", path, type(e).__name__, delay
                )
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == retries:
                    r.raise_for_status()
                ra = r.headers.get("Retry-After", "")
                pause = float(ra) if ra.replace(".", "", 1).isdigit() else delay
                log.warning("HTTP %s on %s, backing off %.0fs", r.status_code, path, pause)
                time.sleep(pause)
                delay = min(delay * 2, 120)
                continue
            rem = r.headers.get("X-Rate-Limit-Remaining-Minute")
            if rem and rem.isdigit() and int(rem) <= 2:
                time.sleep(20)
            r.raise_for_status()
            body = r.json()
            if not store:
                return body
            cp.write_text(
                json.dumps(
                    {
                        "fetched_at": datetime.now(UTC).isoformat(),
                        "method": method,
                        "path": path,
                        "params": params,
                        "body": body,
                    }
                )
            )
            return body
        raise RuntimeError("unreachable")

    def match(self, match_id: int, fresh: bool = False) -> dict[str, Any] | None:
        path = f"/matches/{match_id}"
        cached = None if (fresh or self.refresh) else self.peek(path)
        if cached and is_parsed(cached):
            return cached
        return self.request("GET", path, ttl=0 if fresh else HOUR)
