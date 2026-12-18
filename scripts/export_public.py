"""Write the small, self-contained data folder the public demo runs from (DECISIONS D38).

    uv run python scripts/export_public.py [--out data/public_bundle] [--archive]
    DOTAWISE_DATA_DIR=data/public_bundle DOTAWISE_PUBLIC=1 uv run streamlit run src/dotawise/app.py

--archive also packs data/public_bundle.tar.gz and prints its sha256: upload it as a GitHub
release asset and put the URL and checksum in deploy/bundle.json for the hosted demo (D39).

Contents: the latest model, the benchmark peer statistics (aggregates over Crusader winners, and
over each medal's winners from Guardian to Immortal, D42; Legend+ from data/high_rank/tables),
the tables' empty schema, the report JSONs, and the model report's SHAP reliance table. No match,
player or raw API data, no STRATZ token.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import polars as pl

from dotawise.benchmarks import Benchmarks, fit_by_medal
from dotawise.config import DATA_DIR
from dotawise.explain import reliance_by_minute
from dotawise.pipeline import latest_model_dir, load_tables, model_frame
from dotawise.public import save_schema, write_bundle_archive
from dotawise.winprob import load

HIGH_TABLES = DATA_DIR / "high_rank" / "tables"

REPORTS = ("bias_check.json", "opendota_check.json", "stratz_paired.json", "tabpfn_benchmark.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA_DIR / "public_bundle")
    ap.add_argument("--archive", action="store_true", help="also write <out>.tar.gz")
    args = ap.parse_args()
    out: Path = args.out
    d = latest_model_dir()
    if d is None:
        raise SystemExit("No trained model.")
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    shutil.copytree(d, out / "models" / d.name)
    (out / "models" / "LATEST").write_text(d.name)

    t = load_tables()
    save_schema(t, out / "public" / "schema")
    Benchmarks().fit(t).save(out / "public" / "benchmarks")
    sets = [t] + ([load_tables(HIGH_TABLES)] if (HIGH_TABLES / "matches.parquet").exists() else [])
    for med, b in fit_by_medal(*sets).items():
        b.save(out / "public" / "benchmarks" / "by_medal" / str(med))
        print(f"benchmark medal {med}: {b.n_matches:,} matches")

    rep = out / "reports"
    rep.mkdir()
    for f in REPORTS:
        if (DATA_DIR / "reports" / f).exists():
            shutil.copy(DATA_DIR / "reports" / f, rep / f)
    model = load(d)
    n_test = json.loads((d / "meta.json").read_text())["n_matches"]["test"]
    m = t["matches"].filter(pl.col("keep") & ~pl.col("is_mine")).sort("start_time")
    ids = m["match_id"].tail(n_test).to_list()  # the test block, as on the Model report page
    rel = reliance_by_minute(model, model_frame(t, model, ids))
    for target in (rep, DATA_DIR / "reports"):
        rel.write_parquet(target / f"reliance_{d.name}.parquet")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"wrote {out} ({size / 1e6:.1f} MB, model {d.name})")
    if args.archive:
        archive = out.with_name(out.name + ".tar.gz")
        sha = write_bundle_archive(out, archive)
        print(f"wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB) sha256 {sha}")


if __name__ == "__main__":
    main()
