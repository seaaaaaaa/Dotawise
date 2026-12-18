"""Project-wide constants and paths. Facts measured in the feasibility check live here (SPEC §2)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)  # fills os.environ; nothing is printed

DATA_DIR = Path(os.environ.get("DOTAWISE_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
STRATZ_RAW = RAW_DIR / "stratz"
OPENDOTA_RAW = RAW_DIR / "opendota"
TABLES_DIR = DATA_DIR / "tables"
HIGH_TABLES_DIR = DATA_DIR / "high_rank" / "tables"  # Legend..Immortal collection (D41)
MODELS_DIR = DATA_DIR / "models"
STATE_DB = DATA_DIR / "crawl_state.sqlite"
LOG_DIR = DATA_DIR / "logs"

MY_ACCOUNT_ID = int(os.environ.get("DOTAWISE_ACCOUNT_ID", "1224782741"))
# Public demo (D38): only the "Analyse a match" and "Model report" pages, run from the small
# bundle scripts/export_public.py writes (point DOTAWISE_DATA_DIR at it).
PUBLIC = os.environ.get("DOTAWISE_PUBLIC", "") == "1"

# Patch 7.42 / 7.42a on STRATZ (SPEC §2). After a new major patch the refresh job
# (scripts/refresh_patch.py) writes the active ids to data/state/patch.json (DECISIONS D24).
STATE_DIR = DATA_DIR / "state"
PATCH_STATE = STATE_DIR / "patch.json"
DEFAULT_PATCH_IDS: tuple[int, ...] = (191, 192)
DEFAULT_PATCH_START_TS = 1795478400  # 2026-11-18 00:00 UTC, 7.42a (SPEC §2)


def _patch_state() -> dict:
    import json

    try:
        return json.loads(PATCH_STATE.read_text())
    except (FileNotFoundError, ValueError):
        return {}


PATCH_IDS: tuple[int, ...] = tuple(_patch_state().get("patch_ids") or DEFAULT_PATCH_IDS)
PATCH_START_TS: int = int(_patch_state().get("patch_start_ts") or DEFAULT_PATCH_START_TS)

# STRATZ token limits (SPEC §2) and the 90% ceiling we stay under (non-negotiable).
STRATZ_LIMITS: dict[str, tuple[float, int]] = {
    # name: (window seconds, limit)
    "second": (1.0, 8),
    "minute": (60.0, 150),
    "hour": (3600.0, 1500),
    "day": (86400.0, 15000),
}
LIMIT_FRACTION = 0.9

# Match filters (see DEFINITIONS.md). All are pre-match facts except the quality filters.
ALL_DRAFT_MODE = "ALL_PICK_RANKED"  # Dota game_mode 22 = All Draft (ranked or normal lobby)
ALLOWED_LOBBIES = frozenset({"UNRANKED", "RANKED"})  # normal matchmaking, ranked matchmaking
# Medals the crawl keeps, from the match's average `rank`: Herald..Archon. The Legend+ collection
# (scripts/high_rank.py, D41) sets DOTAWISE_MEDALS=5,6,7,8 for its own data folder.
TRAIN_MEDALS = frozenset(int(x) for x in os.environ.get("DOTAWISE_MEDALS", "1,2,3,4").split(","))
CRUSADER_MEDAL = 3
MEDAL_NAMES = (
    "Herald", "Guardian", "Crusader", "Archon", "Legend", "Ancient", "Divine", "Immortal"
)  # fmt: skip
BAD_LEAVER = frozenset(
    {"DISCONNECTED_TOO_LONG", "ABANDONED", "AFK", "NEVER_CONNECTED", "NEVER_CONNECTED_TOO_LONG"}
)
MIN_DURATION_S = 15 * 60

DETAIL_BATCH = 10  # single-match lookups per GraphQL query (SPEC §2; 11 is the ceiling)
LIST_BATCH = 5  # players per listing call (SPEC §2)
LIST_TAKE = 100
