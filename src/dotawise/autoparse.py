"""Request OpenDota parses for my recent unparsed games before their replays expire (~1 week).

Ported from the feasibility check's auto_parse.py. Each run:
  1. asks OpenDota to refresh my match history;
  2. lists my matches from the last `days` days;
  3. skips matches already parsed on OpenDota, or on STRATZ when a token is available
     (SPEC §4.6: only games STRATZ hasn't parsed need an OpenDota parse);
  4. requests parses, spaced out, and re-checks once.
State lives in data/parse_state.json (attempts, last request, parsed flags).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

from .config import DATA_DIR
from .opendota import OpenDota, is_parsed

STATE_FILE = DATA_DIR / "parse_state.json"
PARSE_SPACING = 13  # OpenDota throttled after ~5 quick parse requests
RETRY_AFTER = 3600
MAX_ATTEMPTS = 3

log = logging.getLogger(__name__)


def load_state(path: Path = STATE_FILE) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(state: dict[str, dict[str, Any]], path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True))


def stratz_parsed_ids(account_id: int) -> set[int] | None:
    """Match ids STRATZ has parsed among my recent games, or None if no token is set."""
    import os

    if not os.environ.get("STRATZ_TOKEN", "").strip():
        return None
    from .crawl import call_history, connect, record_call
    from .ratelimit import RateLimiter
    from .stratz import StratzClient, StratzError

    con = connect()  # shares the crawl's call log, so both count against one budget
    limiter = RateLimiter(
        history=call_history(con, time.time() - 86400), on_call=lambda t: record_call(con, t)
    )
    try:
        ms = StratzClient(limiter).player_matches(account_id, take=30)
    except StratzError as e:
        log.warning("STRATZ check failed (%s); requesting OpenDota parses for all", e)
        return None
    return {int(m["id"]) for m in ms if m.get("parsedDateTime")}


def select_todo(
    matches: list[dict[str, Any]],
    state: dict[str, dict[str, Any]],
    now: int,
    stratz_parsed: set[int] | None,
) -> list[str]:
    todo: list[str] = []
    for m in matches:
        mid = str(m["match_id"])
        st = state.setdefault(mid, {"start_time": m["start_time"], "attempts": 0, "parsed": False})
        if m.get("version") is not None:
            st["parsed"] = True
        if stratz_parsed is not None and int(mid) in stratz_parsed:
            st["stratz_parsed"] = True
        if st["parsed"] or st.get("stratz_parsed"):
            continue
        if st["attempts"] >= MAX_ATTEMPTS or now - st.get("last_request", 0) < RETRY_AFTER:
            continue
        todo.append(mid)
    return todo


def run_once(account_id: int, days: int = 7, check_after: int = 90) -> dict[str, int]:
    od = OpenDota()
    state = load_state()
    now = int(time.time())
    try:
        od.request("POST", f"/players/{account_id}/refresh", ttl=0)
        time.sleep(10)
    except requests.HTTPError as e:
        log.warning("refresh failed (%s); continuing", e.response.status_code)

    matches = od.request(
        "GET",
        f"/players/{account_id}/matches",
        {"date": days, "project": ["match_id", "start_time", "version", "hero_id"]},
        ttl=0,
    )
    stratz = stratz_parsed_ids(account_id)
    todo = select_todo(matches, state, now, stratz)
    log.info(
        "%d matches in last %dd; to request: %d; STRATZ check: %s",
        len(matches),
        days,
        len(todo),
        "on" if stratz is not None else "off (no token)",
    )
    submitted: list[str] = []
    for i, mid in enumerate(todo):
        if i:
            time.sleep(PARSE_SPACING)
        st = state[mid]
        st["attempts"] += 1
        st["last_request"] = int(time.time())
        try:
            od.request("POST", f"/request/{mid}", ttl=0)
            submitted.append(mid)
            log.info("requested parse for %s (attempt %d)", mid, st["attempts"])
        except requests.HTTPError as e:
            log.warning("parse request failed for %s (%s)", mid, e.response.status_code)
        save_state(state)

    ok = 0
    if submitted and check_after > 0:
        time.sleep(check_after)
        for mid in submitted:
            done = is_parsed(od.match(int(mid), fresh=True))
            state[mid]["parsed"] = done
            ok += done
    cutoff = now - 30 * 86400
    for mid in [k for k, v in state.items() if v.get("start_time", now) < cutoff]:
        del state[mid]
    save_state(state)
    covered = sum(
        1
        for m in matches
        if state.get(str(m["match_id"]), {}).get("parsed")
        or state.get(str(m["match_id"]), {}).get("stratz_parsed")
    )
    log.info(
        "done: %d requested, %d confirmed; coverage %d/%d",
        len(submitted),
        ok,
        covered,
        len(matches),
    )
    return {"total": len(matches), "covered": covered, "requested": len(submitted), "ok": ok}
