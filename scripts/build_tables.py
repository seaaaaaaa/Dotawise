"""Rebuild data/tables/*.parquet from raw JSON.  uv run python scripts/build_tables.py"""

from dotawise.tables import build_tables

if __name__ == "__main__":
    for name, n in build_tables().items():
        print(f"{name:14s} {n:>10,d} rows")
