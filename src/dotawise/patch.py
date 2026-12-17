"""Patch drift (SPEC 7; DECISIONS D24).

The hourly job asks STRATZ for its patch list (1 call). If the newest id is not active:
  - same major version (7.42 -> 7.42b): a letter patch; its id is added to the active ids and
    the model keeps running (SPEC treats 7.42 and 7.42a as one patch);
  - new major version (7.42 -> 7.43): the active ids switch to the new patch, and the refresh
    job runs a new crawl round, rebuilds tables and retrains. Until a model trained on the new
    patch exists, the page warns that the model is on the previous patch.
State lives in data/state/patch.json (config.PATCH_STATE).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .config import DEFAULT_PATCH_IDS, PATCH_STATE

QUERY = "{ constants { gameVersions { id name asOfDateTime } } }"


def major(name: str | None) -> str | None:
    m = re.match(r"^(\d+\.\d+)", name or "")
    return m.group(1) if m else None


def load_state() -> dict[str, Any]:
    try:
        return json.loads(PATCH_STATE.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def save_state(state: dict[str, Any]) -> None:
    PATCH_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATCH_STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(PATCH_STATE)


def classify(versions: list[dict[str, Any]], active: list[int]) -> dict[str, Any]:
    """Compare STRATZ's newest patch with the active ids.

    Returns {"kind": "none" | "letter" | "major", "live": {...}, "active_major": str}.
    """
    by_id = {int(v["id"]): v for v in versions}
    live = by_id[max(by_id)]
    active_major = major(by_id.get(max(active), {}).get("name")) if active else None
    if int(live["id"]) in active:
        kind = "none"
    elif active_major and major(live["name"]) == active_major:
        kind = "letter"
    else:
        kind = "major"
    return {"kind": kind, "live": live, "active_major": active_major}


def apply(versions: list[dict[str, Any]], state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Update the patch state from STRATZ's version list; returns the new state."""
    state = dict(state if state is not None else load_state())
    active = [int(i) for i in state.get("patch_ids") or DEFAULT_PATCH_IDS]
    c = classify(versions, active)
    live = c["live"]
    state.update(
        checked_at=int(time.time()),
        live_id=int(live["id"]),
        live_name=live["name"],
        patch_ids=active,
    )
    state.setdefault("patch_names", {})
    for v in versions:
        if int(v["id"]) in active:
            state["patch_names"][str(v["id"])] = v["name"]
    if c["kind"] == "letter":
        state["patch_ids"] = sorted({*active, int(live["id"])})
        state["patch_names"][str(live["id"])] = live["name"]
    elif c["kind"] == "major":
        state["previous_patch_ids"] = active
        state["patch_ids"] = [int(live["id"])]
        state["patch_names"] = {str(live["id"]): live["name"]}
        state["patch_start_ts"] = int(live.get("asOfDateTime") or time.time())
        state["refresh"] = {"status": "needed", "since": int(time.time())}
    state["last_change"] = c["kind"] if c["kind"] != "none" else state.get("last_change")
    return state


def check(client: Any) -> dict[str, Any]:
    """One STRATZ call; updates and returns the saved state."""
    versions = client.query(QUERY)["constants"]["gameVersions"]
    state = apply(versions)
    save_state(state)
    return state


def model_warning(meta: dict[str, Any] | None, state: dict[str, Any] | None = None) -> str | None:
    """Text for the page when the model predates the active patch, else None."""
    state = state if state is not None else load_state()
    active = set(state.get("patch_ids") or DEFAULT_PATCH_IDS)
    trained = set((meta or {}).get("patch_ids") or DEFAULT_PATCH_IDS)
    if active & trained:
        return None
    names = state.get("patch_names") or {}
    new = ", ".join(names.get(str(i), str(i)) for i in sorted(active))
    status = (state.get("refresh") or {}).get("status", "needed")
    doing = {
        "needed": "Collecting matches for it starts with the next hourly job.",
        "running": "New matches are being collected and the model retrained.",
        "failed": "The automatic refresh failed; see data/logs/refresh_patch.log.",
    }.get(status, "")
    return (
        f"Patch {new} is live, but the win-chance model was trained on the previous patch, so "
        f"its numbers may be off. {doing}"
    )
