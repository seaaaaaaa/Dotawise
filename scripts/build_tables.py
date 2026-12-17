"""Rebuild data/tables/*.parquet from raw JSON.  uv run python scripts/build_tables.py

Also writes aegis_minute.parquet from inventory enrichment (scripts/enrich.py inventory), if any.
"""

from dotawise.config import TABLES_DIR
from dotawise.enrich import iter_enriched
from dotawise.roshan import aegis_table
from dotawise.tables import build_tables

if __name__ == "__main__":
    for name, n in build_tables().items():
        print(f"{name:14s} {n:>10,d} rows")
    a = aegis_table(iter_enriched("inventory"))
    a.write_parquet(TABLES_DIR / "aegis_minute.parquet")
    print(f"{'aegis_minute':14s} {a.height:>10,d} rows ({a['match_id'].n_unique():,} matches)")
