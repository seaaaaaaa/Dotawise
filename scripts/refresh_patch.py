"""Patch-drift refresh (DECISIONS D24).

    uv run python scripts/refresh_patch.py            # check; refresh only if a new major patch
    uv run python scripts/refresh_patch.py --check    # check only

On a new major patch: new crawl round for the new patch ids (5,000 kept matches), rebuild tables,
collect inventories, retrain. Each step is a separate process so the new patch ids from
data/state/patch.json are picked up by config. A lock in the state file prevents two runs.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time

from dotawise.config import LOG_DIR, ROOT
from dotawise.patch import check, load_state, save_state

log = logging.getLogger("refresh_patch")

STEPS = [
    ["scripts/sync_me.py"],
    ["scripts/crawl.py", "--target", "5000", "--new-round"],
    ["scripts/build_tables.py"],
    ["scripts/enrich.py", "inventory"],
    ["scripts/build_tables.py"],
    ["scripts/train_winprob.py"],
]


def stratz_client():
    from dotawise.crawl import call_history, connect, record_call
    from dotawise.ratelimit import RateLimiter
    from dotawise.stratz import StratzClient

    con = connect()
    return StratzClient(
        RateLimiter(
            history=call_history(con, time.time() - 86400), on_call=lambda t: record_call(con, t)
        )
    )


def refresh() -> bool:
    state = load_state()
    r = state.get("refresh") or {}
    if r.get("status") == "running" and _alive(r.get("pid")):
        log.info("Refresh already running (pid %s)", r.get("pid"))
        return False
    state["refresh"] = {"status": "running", "pid": os.getpid(), "since": int(time.time())}
    save_state(state)
    for step in STEPS:
        log.info("Running %s", " ".join(step))
        # --new-round only once: a resumed refresh must not re-queue everyone again
        if "--new-round" in step and r.get("round_started"):
            step = [s for s in step if s != "--new-round"]
        res = subprocess.run([sys.executable, *step], cwd=ROOT)
        if "--new-round" in step:
            state = load_state()
            state["refresh"]["round_started"] = True
            save_state(state)
        if res.returncode != 0:
            state = load_state()
            state["refresh"].update(status="failed", failed_step=" ".join(step))
            save_state(state)
            log.error("Step failed: %s", " ".join(step))
            return False
    state = load_state()
    state["refresh"] = {"status": "done", "finished": int(time.time())}
    save_state(state)
    log.info("Refresh finished")
    return True


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check and record the live patch")
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "refresh_patch.log"),
        ],
    )
    state = check(stratz_client())
    log.info(
        "Live patch %s (id %s); active ids %s; last change: %s",
        state["live_name"],
        state["live_id"],
        state["patch_ids"],
        state.get("last_change"),
    )
    if not args.check and (state.get("refresh") or {}).get("status") in (
        "needed",
        "failed",
        "running",
    ):
        refresh()


if __name__ == "__main__":
    main()
