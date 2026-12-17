"""Score the same test matches from STRATZ and from OpenDota (DECISIONS D37).

    uv run python scripts/opendota_check.py --n 300

Samples test-block matches (seeded), fetches them from OpenDota (cached; ~54 calls/minute, no
STRATZ calls), and compares the production model's predictions on three versions: STRATZ as
trained, STRATZ without the inventory inputs OpenDota lacks, and the OpenDota conversion.
Saves data/reports/opendota_check.json for the Model report page.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import polars as pl
import requests

from dotawise.autoparse import PARSE_SPACING
from dotawise.config import DATA_DIR
from dotawise.opendota import OpenDota, is_parsed
from dotawise.pipeline import latest_model_dir, load_tables
from dotawise.source_check import (
    compare,
    input_gaps,
    opendota_tables,
    scored,
    without_inventory,
)
from dotawise.winprob import load


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--request-parses",
        action="store_true",
        help="ask OpenDota to parse sampled matches it hasn't parsed, then stop",
    )
    ap.add_argument(
        "--refetch", action="store_true", help="re-check unparsed matches instead of the cache"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    d = latest_model_dir()
    if d is None:
        raise SystemExit("No trained model.")
    model = load(d)
    meta = json.loads((d / "meta.json").read_text())
    t = load_tables()
    m = t["matches"]
    test = m.filter(
        pl.col("keep")
        & ~pl.col("is_mine")
        & (pl.col("start_time") >= meta["boundaries"]["test_start"])
    )
    ids = test["match_id"].sample(args.n, seed=args.seed, shuffle=True).to_list()

    od = OpenDota()
    raws, status = [], {"parsed": 0, "unparsed": 0, "missing": 0}
    for i, mid in enumerate(ids, 1):
        try:
            cached = od.peek(f"/matches/{mid}")
            r = od.match(mid, fresh=args.refetch and not is_parsed(cached))
        except requests.HTTPError:
            r = None
        if r is None or not r.get("players"):
            status["missing"] += 1
        elif is_parsed(r):
            status["parsed"] += 1
            raws.append(r)
        else:
            status["unparsed"] += 1
        if i % 25 == 0:
            logging.info("%d/%d fetched, %s, %d calls", i, len(ids), status, od.calls)
    logging.info("done: %s, %d OpenDota calls", status, od.calls)
    if args.request_parses:
        todo = [mid for mid in ids if not is_parsed(od.peek(f"/matches/{mid}"))]
        for mid in todo:
            time.sleep(PARSE_SPACING)  # OpenDota throttles quick parse requests (autoparse.py)
            try:
                od.request("POST", f"/request/{mid}", ttl=0)
            except requests.HTTPError as e:
                logging.warning("parse request failed for %s (%s)", mid, e.response.status_code)
        logging.info("requested %d parses, %d OpenDota calls; rerun with --refetch later",
                     len(todo), od.calls)  # fmt: skip
        return
    if not raws:
        raise SystemExit("No parsed matches to compare yet.")

    ok = [int(r["match_id"]) for r in raws]
    gv = dict(m.select("match_id", "game_version_id").iter_rows())
    versions = {
        "stratz": t,
        "stratz_no_inv": without_inventory(t),
        "opendota": opendota_tables(raws, gv, like=t),
    }
    res = compare(model, versions, ok)
    a = scored(model, versions["stratz_no_inv"], ok)
    b = scored(model, versions["opendota"], ok)
    gaps = input_gaps(a, b, model.features)
    out = {
        "model": d.name,
        "sampled": len(ids),
        "coverage": status,
        "opendota_calls": od.calls,
        **res,
        "input_gaps_no_inv_vs_opendota": gaps.to_dicts(),
    }
    dest = DATA_DIR / "reports" / "opendota_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))

    print(f"\ncoverage of {len(ids)} sampled test matches: {status}")
    for name, r in res["metrics"].items():
        print(name.ljust(14), " ".join(f"{b}:{v['log_loss']['value']:.3f}"
                                       for b, v in r.items() if "log_loss" in v))  # fmt: skip
    for name, r in res["minus_reference"].items():
        print(f"{name} - stratz", {b: (round(v["delta"], 4), [round(c, 4) for c in v["ci"]])
                                   for b, v in r.items()})  # fmt: skip
    for name, r in res["abs_gap_to_reference"].items():
        print(f"|p - p_stratz| {name}", {b: round(v["mean"], 4) for b, v in r.items()})
    print(gaps.head(12))
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
