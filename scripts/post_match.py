"""Hourly post-match job (SPEC 4.6, 7).

    uv run python scripts/post_match.py

1. Request OpenDota parses for my recent unparsed games (auto_parse), so no replay expires.
2. Sync my games from STRATZ (OpenDota fallback).
3. If there are new games: rebuild tables, collect their inventories, rebuild again.
4. Check the live patch; on a new major patch start scripts/refresh_patch.py in the background.
5. Write data/reports/<match_id>.md for each new game; post it to Discord if
   DISCORD_WEBHOOK_URL is set (optional; DECISIONS D25).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time

import polars as pl

from dotawise.config import (
    DATA_DIR,
    LOG_DIR,
    MY_ACCOUNT_ID,
    OPENDOTA_RAW,
    ROOT,
    STRATZ_RAW,
    TABLES_DIR,
)

log = logging.getLogger("post_match")
REPORTS = DATA_DIR / "reports"


def run(*args: str) -> bool:
    log.info("running %s", " ".join(args))
    return subprocess.run([sys.executable, *args], cwd=ROOT).returncode == 0


def my_ids_in_tables() -> set[int]:
    f = TABLES_DIR / "matches.parquet"
    if not f.exists():
        return set()
    m = pl.read_parquet(f, columns=["match_id", "is_mine", "keep"])
    return set(m.filter(pl.col("is_mine") & pl.col("keep"))["match_id"].to_list())


def raw_snapshot() -> set[tuple[str, int]]:
    """(name, size) of my raw game files; changes only when a sync stored something new."""
    files = [*(STRATZ_RAW / "mine").glob("*.json.gz"), *(OPENDOTA_RAW / "mine").glob("*.json")]
    return {(f.name, f.stat().st_size) for f in files}


def post_discord(text: str) -> None:
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return
    import requests

    r = requests.post(url, json={"content": text[:1990]}, timeout=20)
    log.info("Discord webhook: HTTP %s", r.status_code)  # never log the URL (it is a secret)


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "post_match.log"),
        ],
    )
    has_token = bool(os.environ.get("STRATZ_TOKEN", "").strip())
    before = my_ids_in_tables()

    run("scripts/auto_parse.py")
    raw_before = raw_snapshot()
    run("scripts/sync_me.py")
    if raw_snapshot() != raw_before or not before:
        run("scripts/build_tables.py")
    else:
        log.info("No new raw data; tables unchanged")
    new = sorted(my_ids_in_tables() - before)
    log.info("%d new game(s) of mine in the tables", len(new))
    if new and has_token:
        run("scripts/enrich.py", "inventory", "--mine-only")
        run("scripts/build_tables.py")

    if has_token:
        from dotawise.patch import load_state

        run("scripts/refresh_patch.py", "--check")
        if (load_state().get("refresh") or {}).get("status") in ("needed", "failed"):
            log.info("New major patch: starting the refresh in the background")
            out = (LOG_DIR / "refresh_patch.out").open("a")
            subprocess.Popen(
                [sys.executable, "scripts/refresh_patch.py"],
                cwd=ROOT,
                stdout=out,
                stderr=out,
                start_new_session=True,
            )

    if not new:
        return
    from dotawise.benchmarks import Benchmarks
    from dotawise.pipeline import latest_model_dir, load_tables
    from dotawise.report import summary
    from dotawise.winprob import load

    d = latest_model_dir()
    if d is None:
        log.warning("No model yet; skipping reports")
        return
    t = load_tables()
    model = load(d)
    bench = Benchmarks().fit(t)
    mine = bench.my_games(t, MY_ACCOUNT_ID)
    REPORTS.mkdir(parents=True, exist_ok=True)
    for mid in new:
        text = summary(t, model, bench, mid, mine)
        (REPORTS / f"{mid}.md").write_text(text + "\n")
        log.info("report written: data/reports/%d.md", mid)
        post_discord(text)
    (REPORTS / "last_run.json").write_text(json.dumps({"ts": int(time.time()), "new": new}))


if __name__ == "__main__":
    main()
