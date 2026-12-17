"""Hourly job: make sure my new games get parsed before replays expire.

uv run python scripts/auto_parse.py               # account from DOTAWISE_ACCOUNT_ID
uv run python scripts/auto_parse.py --days 7 --check-after 90
"""

from __future__ import annotations

import argparse
import logging
import sys

from dotawise.autoparse import run_once
from dotawise.config import LOG_DIR, MY_ACCOUNT_ID


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--account-id", type=int, default=MY_ACCOUNT_ID)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--check-after", type=int, default=90)
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "auto_parse.log"),
        ],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    run_once(args.account_id, args.days, args.check_after)


if __name__ == "__main__":
    main()
