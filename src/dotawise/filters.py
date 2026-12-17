"""Match filters. One implementation, used by the crawler and the table builder.

`listing_reason` uses only pre-match facts (patch, mode, lobby, average rank) and runs before
we spend a detail call. `detail_reason` adds data-quality checks that need the full match
(leavers, duration, parse completeness); see DEFINITIONS.md for why these are acceptable.
"""

from __future__ import annotations

from typing import Any

from .config import (
    ALL_DRAFT_MODE,
    ALLOWED_LOBBIES,
    BAD_LEAVER,
    CRUSADER_MEDAL,
    MIN_DURATION_S,
    PATCH_IDS,
    TRAIN_MEDALS,
)


def medal(rank: int | None) -> int | None:
    """STRATZ rank 10..80 -> medal 1 (Herald) .. 8 (Immortal). None/0 = unknown."""
    if not rank or rank < 10:
        return None
    return min(rank // 10, 8)


def is_crusader(rank: int | None) -> bool:
    return medal(rank) == CRUSADER_MEDAL


def listing_reason(m: dict[str, Any]) -> str | None:
    """Return why a listed match is rejected, or None if it should be fetched."""
    if m.get("gameVersionId") not in PATCH_IDS:
        return "patch"
    if m.get("gameMode") != ALL_DRAFT_MODE:
        return f"mode:{m.get('gameMode')}"
    if m.get("lobbyType") not in ALLOWED_LOBBIES:
        return f"lobby:{m.get('lobbyType')}"
    if medal(m.get("rank")) not in TRAIN_MEDALS:
        return "bracket"
    return None


def detail_reason(m: dict[str, Any] | None) -> str | None:
    """Return why a fetched match is unusable, or None if it is kept."""
    if not m:
        return "missing"
    pre = listing_reason(m)
    if pre:
        return pre
    if (m.get("durationSeconds") or 0) < MIN_DURATION_S:
        return "short"
    players = m.get("players") or []
    if len(players) != 10:
        return "players!=10"
    if any((p.get("leaverStatus") or "NONE") in BAD_LEAVER for p in players):
        return "leaver"
    if m.get("didRadiantWin") is None:
        return "no_result"
    leads = m.get("radiantNetworthLeads") or []
    if len(leads) < MIN_DURATION_S // 60:
        return "no_leads"
    for p in players:
        st = p.get("stats") or {}
        if not st.get("networthPerMinute") or not st.get("experiencePerMinute"):
            return "unparsed_player"
    return None
