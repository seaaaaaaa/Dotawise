"""Convert STRATZ and OpenDota match JSON into one canonical schema (SPEC §4.4).

Canonical conventions (measured on match 9101296315, present in both sources; see DECISIONS.md):

* Minute m means game clock 60*m seconds; m runs 0..duration//60.
* All per-minute values are *states at minute m* (running totals or levels), never per-minute
  deltas, so features at minute t can be read from row t alone.
* networth: STRATZ `networthPerMinute[m]` == OpenDota `networth_t[m]` (MAE <= 13 gold).
* team leads: STRATZ `radiantNetworthLeads` / `radiantExperienceLeads` have one extra leading
  entry, so index m+1 is minute m. OpenDota's `radiant_gold_adv` is *gold earned*, not
  networth, so for OpenDota we rebuild the networth lead from `networth_t`.
* xp: STRATZ `experiencePerMinute[j]` is XP gained in minute j and excludes a uniform passive
  trickle (~49.1 XP/min on 7.42). Canonical xp = STRATZ units (cumsum, trickle excluded);
  OpenDota `xp_t` has the trickle subtracted. Team XP lead is unaffected (it cancels).
* last hits / denies: canonical = cumsum of STRATZ per-minute values == OpenDota `lh_t`/`dn_t`
  (within +-1 through minute 10; a few % drift later).
* gold earned is NOT canonical: STRATZ `goldPerMinute` disagrees with OpenDota `gold_t` by
  hero-dependent factors (1.3-1.7x), so we don't use it.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from typing import Any

import numpy as np

XP_TRICKLE_PER_MIN: dict[int, float] = {191: 49.1, 192: 49.1}  # STRATZ gameVersionId -> XP/min
DEFAULT_TRICKLE = 49.1
# XP (STRATZ semantics, i.e. OpenDota xp_t minus trickle) at which a hero has reached each level,
# for OpenDota matches, which have no level-up times. Fitted on 2,000 training-block STRATZ 7.42
# matches against their level-up events (DECISIONS D37): "level >= 6" agrees at 99.5% of minute
# boundaries, the exact level at 90%, within one level at 100%.
LEVEL_XP: dict[int, int] = {
    2: 186, 3: 503, 4: 955, 5: 1658, 6: 2406, 7: 3222, 8: 4158, 9: 5187, 10: 6333,
    11: 7522, 12: 8793, 13: 10146, 14: 11594, 15: 13083, 16: 14695, 17: 16341, 18: 18083,
    19: 19922, 20: 21810, 21: 23955, 22: 26264, 23: 28796, 24: 31530, 25: 34425, 26: 38383,
    27: 43317, 28: 49076, 29: 55864, 30: 62940,
}  # fmt: skip


def levels_from_xp(xp: list[float | None]) -> list[tuple[int, int]]:
    """(time_s, level) level-ups from per-minute XP: first minute boundary at or above each
    threshold. Minute granularity, so a level-up counts at the next full minute."""
    out, reached = [], 1
    for mm, v in enumerate(xp):
        if v is None:
            continue
        while reached + 1 in LEVEL_XP and v >= LEVEL_XP[reached + 1]:
            reached += 1
            out.append((60 * mm, reached))
    return out


Tables = dict[str, list[dict[str, Any]]]


@cache
def constants() -> dict[str, dict[str, Any]]:
    raw = resources.files("dotawise").joinpath("data/constants.json").read_text()
    c = json.loads(raw)
    heroes = {int(k): v for k, v in c["heroes"].items()}
    return {
        "hero_name": heroes,
        "hero_id": {v: k for k, v in heroes.items()},
        "item_id": c["items"],
        "item_name": {v: k for k, v in c["items"].items()},
        "item_cost": c.get("item_cost", {}),
        "item_dname": c.get("item_dname", {}),
        "hero_dname": {int(k): v for k, v in c.get("hero_dname", {}).items()},
    }


_LANES = {"top": 0, "mid": 1, "bot": 2}


def od_building_npc(key: str) -> int | None:
    """OpenDota building key -> STRATZ towerDeaths npcId (DECISIONS D20).

    STRATZ: Radiant towers tier 1-3 = 16-24 (tier-major, top/mid/bot), tier 4 = 25; Dire 26-35;
    fillers 36/37; Radiant barracks 38-43, Dire 44-49; Ancients 50/51. Mapped from 5 matches
    parsed by both sources. Barracks order within a side is not certain, but only the category
    (tower tier / barracks / ancient) is used."""
    side = 0 if "goodguys" in key else 1 if "badguys" in key else None
    if side is None:
        return None
    lane = next((v for k, v in _LANES.items() if key.endswith("_" + k)), None)
    if "tower4" in key:
        return 25 + 10 * side
    for tier in (1, 2, 3):
        if f"tower{tier}" in key and lane is not None:
            return 16 + 10 * side + 3 * (tier - 1) + lane
    if "rax" in key and lane is not None:
        return 38 + 6 * side + (3 if "range" in key else 0) + lane
    if "fort" in key:
        return 50 + side
    if "fillers" in key:
        return 36 + side
    return None


def slot_index(player_slot: int | None, fallback: int) -> int:
    if player_slot is None:
        return fallback
    return player_slot if player_slot < 128 else player_slot - 128 + 5


def _levels(arr: list[int] | None, n: int) -> list[float | None]:
    """Level-valued array (index m == minute m), padded with None."""
    arr = list(arr or [])
    return [float(arr[m]) if m < len(arr) else None for m in range(n)]


def _cum_from_deltas(arr: list[int] | None, n: int) -> list[float | None]:
    """Deltas per minute j (minute j..j+1) -> state at minute m = sum(arr[:m])."""
    arr = list(arr or [])
    if not arr:
        return [None] * n
    cs = np.concatenate([[0], np.cumsum(arr)])
    return [float(cs[m]) if m < len(cs) else None for m in range(n)]


def _empty() -> Tables:
    return {"matches": [], "players": [], "team_minute": [], "player_minute": [], "events": []}


def _team_kills(events: list[dict[str, Any]], n: int) -> tuple[list[int], list[int]]:
    rad = np.zeros(n, dtype=int)
    dire = np.zeros(n, dtype=int)
    for e in events:
        if e["kind"] != "kill":
            continue
        m = max(0, -(-e["time_s"] // 60))  # ceil: a kill at 61 s counts from minute 2
        if m < n:
            (rad if e["is_radiant"] else dire)[m] += 1
    return list(np.cumsum(rad)), list(np.cumsum(dire))


def _finish(t: Tables, mid: int, n: int, nw_lead: list, xp_lead: list) -> Tables:
    rk, dk = _team_kills(t["events"], n)
    for m in range(n):
        t["team_minute"].append(
            {
                "match_id": mid,
                "minute": m,
                "nw_lead": nw_lead[m],
                "xp_lead": xp_lead[m],
                "radiant_kills": int(rk[m]),
                "dire_kills": int(dk[m]),
            }
        )
    t["events"].sort(key=lambda e: (e["time_s"], e["kind"]))
    return t


# --------------------------------------------------------------------------- STRATZ


def stratz_to_canonical(m: dict[str, Any], source: str = "stratz") -> Tables:
    t = _empty()
    mid = int(m["id"])
    dur = int(m.get("durationSeconds") or 0)
    n = dur // 60 + 1
    players = sorted(
        enumerate(m.get("players") or []),
        key=lambda ip: slot_index(ip[1].get("playerSlot"), ip[0]),
    )
    hero_slot: dict[int, int] = {}
    for fallback, p in players:
        slot = slot_index(p.get("playerSlot"), fallback)
        hero_slot[int(p["heroId"])] = slot
    t["matches"].append(
        {
            "match_id": mid,
            "source": source,
            "start_time": m.get("startDateTime"),
            "duration_s": dur,
            "n_minutes": n,
            "game_version_id": m.get("gameVersionId"),
            "lobby_type": m.get("lobbyType"),
            "game_mode": m.get("gameMode"),
            "rank": m.get("rank"),
            "bracket": m.get("bracket"),
            "region_id": m.get("regionId"),
            "radiant_win": m.get("didRadiantWin"),
            "parsed_time": m.get("parsedDateTime"),
            "stratz_win_rates": json.dumps(m.get("winRates")) if m.get("winRates") else None,
            "stratz_pred_win_rates": (
                json.dumps(m.get("predictedWinRates")) if m.get("predictedWinRates") else None
            ),
        }
    )
    for fallback, p in players:
        slot = slot_index(p.get("playerSlot"), fallback)
        st = p.get("stats") or {}
        is_rad = bool(p.get("isRadiant"))
        t["players"].append(
            {
                "match_id": mid,
                "slot": slot,
                "steam_id": p.get("steamAccountId"),
                "hero_id": int(p["heroId"]),
                "is_radiant": is_rad,
                "won": (bool(m["didRadiantWin"]) == is_rad)
                if m.get("didRadiantWin") is not None
                else None,
                "position": p.get("position"),
                "lane": p.get("lane"),
                "role": p.get("role"),
                "kills": p.get("kills"),
                "deaths": p.get("deaths"),
                "assists": p.get("assists"),
                "last_hits": p.get("numLastHits"),
                "denies": p.get("numDenies"),
                "networth": p.get("networth"),
                "level": p.get("level"),
                "leaver_status": p.get("leaverStatus"),
                "party_id": p.get("partyId"),
                "imp": p.get("imp"),
            }
        )
        nw = _levels(st.get("networthPerMinute"), n)
        xp = _cum_from_deltas(st.get("experiencePerMinute"), n)
        lh = _cum_from_deltas(st.get("lastHitsPerMinute"), n)
        dn = _cum_from_deltas(st.get("deniesPerMinute"), n)
        for mm in range(n):
            t["player_minute"].append(
                {
                    "match_id": mid,
                    "slot": slot,
                    "minute": mm,
                    "networth": nw[mm],
                    "xp": xp[mm],
                    "lh": lh[mm],
                    "dn": dn[mm],
                }
            )
        base = {"match_id": mid, "slot": slot, "hero_id": int(p["heroId"]), "is_radiant": is_rad}
        for w in st.get("wards") or []:
            t["events"].append(
                {
                    **base,
                    "time_s": int(w["time"]),
                    "kind": "obs" if w.get("type") == 0 else "sen",
                    "x": w.get("positionX"),
                    "y": w.get("positionY"),
                }
            )
        for it in st.get("itemPurchases") or []:
            t["events"].append(
                {**base, "time_s": int(it["time"]), "kind": "purchase", "item_id": it.get("itemId")}
            )
        for k in st.get("killEvents") or []:
            t["events"].append(
                {
                    **base,
                    "time_s": int(k["time"]),
                    "kind": "kill",
                    "target_hero_id": k.get("target"),
                    "x": k.get("positionX"),
                    "y": k.get("positionY"),
                }
            )
        for d in st.get("deathEvents") or []:
            t["events"].append(
                {
                    **base,
                    "time_s": int(d["time"]),
                    "kind": "death",
                    "x": d.get("positionX"),
                    "y": d.get("positionY"),
                    # Seconds actually spent dead (buyback shortens it). Only "dead at minute t"
                    # is derived from it, which is exact; time-left-to-respawn would leak buyback.
                    "time_dead": d.get("timeDead"),
                }
            )
        # stats.level[i] = game time (s) at which level i+1 was reached.
        for i, ts in enumerate(st.get("level") or []):
            if ts is not None:
                t["events"].append({**base, "time_s": int(ts), "kind": "level", "level": i + 1})
    if not any(e["kind"] == "death" for e in t["events"]):
        _deaths_from_kills(t, hero_slot)
    for td in m.get("towerDeaths") or []:
        t["events"].append(
            {
                "match_id": mid,
                "time_s": int(td["time"]),
                "kind": "tower_lost",
                "is_radiant": bool(td.get("isRadiant")),
                "npc_id": td.get("npcId"),
            }
        )
    leads_nw = list(m.get("radiantNetworthLeads") or [])
    leads_xp = list(m.get("radiantExperienceLeads") or [])
    nw_lead = [float(leads_nw[mm + 1]) if mm + 1 < len(leads_nw) else None for mm in range(n)]
    xp_lead = [float(leads_xp[mm + 1]) if mm + 1 < len(leads_xp) else None for mm in range(n)]
    return _finish(t, mid, n, nw_lead, xp_lead)


def _deaths_from_kills(t: Tables, hero_slot: dict[int, int]) -> None:
    by_slot = {p["slot"]: p for p in t["players"]}
    for e in [e for e in t["events"] if e["kind"] == "kill"]:
        s = hero_slot.get(e.get("target_hero_id") or -1)
        if s is None:
            continue
        v = by_slot[s]
        t["events"].append(
            {
                "match_id": e["match_id"],
                "slot": s,
                "hero_id": v["hero_id"],
                "is_radiant": v["is_radiant"],
                "time_s": e["time_s"],
                "kind": "death",
                "x": e.get("x"),
                "y": e.get("y"),
            }
        )


# --------------------------------------------------------------------------- OpenDota

_LOBBY = {0: "UNRANKED", 7: "RANKED"}
_MODE = {22: "ALL_PICK_RANKED", 1: "ALL_PICK", 23: "TURBO"}


def opendota_rank(m: dict[str, Any]) -> int | None:
    """Lobby rank on STRATZ's scale (32 = Crusader 2, 80 = Immortal) from the players' OpenDota
    rank tiers: their mean, rounded. On 145 matches in both sources it was 0.8 above STRATZ's
    rank on average, spread 3.8 (D46). None when no player shows a rank."""
    tiers = [min(int(p["rank_tier"]), 80) for p in m.get("players") or [] if p.get("rank_tier")]
    return int(round(sum(tiers) / len(tiers))) if tiers else None


def opendota_to_canonical(m: dict[str, Any], game_version_id: int | None = None) -> Tables:
    c = constants()
    t = _empty()
    mid = int(m["match_id"])
    dur = int(m.get("duration") or 0)
    n = dur // 60 + 1
    trickle = XP_TRICKLE_PER_MIN.get(game_version_id or -1, DEFAULT_TRICKLE)
    ps = sorted(m.get("players") or [], key=lambda p: p["player_slot"])
    t["matches"].append(
        {
            "match_id": mid,
            "source": "opendota",
            "start_time": m.get("start_time"),
            "duration_s": dur,
            "n_minutes": n,
            "game_version_id": game_version_id,
            "lobby_type": _LOBBY.get(m.get("lobby_type"), str(m.get("lobby_type"))),
            "game_mode": _MODE.get(m.get("game_mode"), str(m.get("game_mode"))),
            "rank": opendota_rank(m),
            "bracket": None,
            "region_id": m.get("region"),
            "radiant_win": m.get("radiant_win"),
            "parsed_time": None,
            "stratz_win_rates": None,
            "stratz_pred_win_rates": None,
        }
    )
    hero_slot: dict[int, int] = {}
    rad_nw = np.zeros(n)
    dire_nw = np.zeros(n)
    for i, p in enumerate(ps):
        slot = slot_index(p["player_slot"], i)
        hid = int(p["hero_id"])
        hero_slot[hid] = slot
        is_rad = p["player_slot"] < 128
        t["players"].append(
            {
                "match_id": mid,
                "slot": slot,
                "steam_id": p.get("account_id"),
                "hero_id": hid,
                "is_radiant": is_rad,
                "won": (bool(m["radiant_win"]) == is_rad)
                if m.get("radiant_win") is not None
                else None,
                "position": None,
                "lane": {1: "SAFE_LANE", 2: "MID_LANE", 3: "OFF_LANE", 4: "JUNGLE"}.get(
                    p.get("lane_role")
                ),
                "role": None,
                "kills": p.get("kills"),
                "deaths": p.get("deaths"),
                "assists": p.get("assists"),
                "last_hits": p.get("last_hits"),
                "denies": p.get("denies"),
                "networth": p.get("net_worth"),
                "level": p.get("level"),
                "leaver_status": {0: "NONE", 1: "DISCONNECTED"}.get(
                    p.get("leaver_status"), "ABANDONED"
                ),
                "party_id": p.get("party_id"),
                "imp": None,
            }
        )
        nw = _levels(p.get("networth_t"), n)
        xp_raw = _levels(p.get("xp_t"), n)
        xp = [None if v is None else v - trickle * mm for mm, v in enumerate(xp_raw)]
        lh = _levels(p.get("lh_t"), n)
        dn = _levels(p.get("dn_t"), n)
        for mm in range(n):
            t["player_minute"].append(
                {
                    "match_id": mid,
                    "slot": slot,
                    "minute": mm,
                    "networth": nw[mm],
                    "xp": xp[mm],
                    "lh": lh[mm],
                    "dn": dn[mm],
                }
            )
            if nw[mm] is not None:
                (rad_nw if is_rad else dire_nw)[mm] += nw[mm]
        base = {"match_id": mid, "slot": slot, "hero_id": hid, "is_radiant": is_rad}
        for ts, lvl in levels_from_xp(xp):
            t["events"].append({**base, "time_s": ts, "kind": "level", "level": lvl})
        for kind, key in (("obs", "obs_log"), ("sen", "sen_log")):
            for w in p.get(key) or []:
                t["events"].append(
                    {
                        **base,
                        "time_s": int(w["time"]),
                        "kind": kind,
                        "x": w.get("x"),
                        "y": w.get("y"),
                    }
                )
        for it in p.get("purchase_log") or []:
            t["events"].append(
                {
                    **base,
                    "time_s": int(it["time"]),
                    "kind": "purchase",
                    "item_id": c["item_id"].get(it["key"]),
                }
            )
        for k in p.get("kills_log") or []:
            t["events"].append(
                {
                    **base,
                    "time_s": int(k["time"]),
                    "kind": "kill",
                    "target_hero_id": c["hero_id"].get(k["key"]),
                }
            )
        for d in p.get("deaths_log") or []:
            t["events"].append({**base, "time_s": int(d["time"]), "kind": "death"})
    if not any(e["kind"] == "death" for e in t["events"]):
        _deaths_from_kills(t, hero_slot)
    for o in m.get("objectives") or []:
        key = str(o.get("key") or "")
        if o.get("type") == "building_kill" and ("goodguys" in key or "badguys" in key):
            t["events"].append(
                {
                    "match_id": mid,
                    "time_s": int(o["time"]),
                    "kind": "tower_lost",  # any building, as in STRATZ towerDeaths (D20)
                    "is_radiant": "goodguys" in key,
                    "npc_id": od_building_npc(key),
                }
            )
    have_nw = all(p.get("networth_t") for p in ps)
    nw_lead = [float(rad_nw[mm] - dire_nw[mm]) if have_nw else None for mm in range(n)]
    xa = list(m.get("radiant_xp_adv") or [])
    xp_lead = [float(xa[mm]) if mm < len(xa) else None for mm in range(n)]
    return _finish(t, mid, n, nw_lead, xp_lead)
