"""Data-quality summary (checkpoint 1). Reads crawl state + Parquet tables; makes no API calls.

uv run python scripts/quality.py            # prints Markdown; also writes data/quality.md
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from dotawise.config import DATA_DIR, STATE_DB
from dotawise.tables import connect


def fmt_ts(ts: float | int | None) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d") if ts else "-"


def main() -> None:
    out: list[str] = ["# Data quality summary", ""]
    if STATE_DB.exists():
        s = sqlite3.connect(STATE_DB)
        out += ["## Crawl", ""]
        for status, n in s.execute(
            "SELECT status, COUNT(*) FROM matches GROUP BY 1 ORDER BY 2 DESC"
        ):
            out.append(f"- matches {status}: {n:,}")
        out.append("- reasons (skipped at listing / rejected after details):")
        for r, n in s.execute(
            "SELECT COALESCE(reason,'-'), COUNT(*) FROM matches WHERE status IN "
            "('skipped','rejected') GROUP BY 1 ORDER BY 2 DESC LIMIT 12"
        ):
            out.append(f"  - {r}: {n:,}")
        for status, n in s.execute("SELECT status, COUNT(*) FROM players GROUP BY 1"):
            out.append(f"- players {status}: {n:,}")
        calls = s.execute("SELECT COUNT(*), MIN(ts), MAX(ts) FROM calls").fetchone()
        out.append(
            f"- STRATZ calls logged: {calls[0]:,} ({fmt_ts(calls[1])} to {fmt_ts(calls[2])})"
        )
        ll = s.execute(
            "SELECT COUNT(*), AVG(n_new_kept), SUM(n_new_kept) FROM listing_log"
        ).fetchone()
        if ll[0]:
            out.append(f"- listing calls: {ll[0]:,}; mean new kept matches per call: {ll[1]:.1f}")
        out.append("- crawl depth of kept matches (0 = seen from my games' players):")
        for d, n in s.execute(
            "SELECT found_depth, COUNT(*) FROM matches WHERE status='kept' GROUP BY 1 ORDER BY 1"
        ):
            out.append(f"  - depth {d}: {n:,}")
        out.append("")

    con = connect()
    try:
        con.sql("SELECT 1 FROM matches LIMIT 1")
    except Exception:  # noqa: BLE001 - no tables yet
        print("\n".join(out + ["(no tables yet: run scripts/build_tables.py)"]))
        return
    q = con.sql

    def one(sql: str) -> tuple:
        return con.execute(sql).fetchall()[0]

    out += ["## Tables", ""]
    out.append(
        q("SELECT source, keep, is_mine, COUNT(*) n FROM matches GROUP BY ALL ORDER BY ALL")
        .pl()
        .to_pandas()
        .to_markdown(index=False)
    )
    tr = "keep AND NOT is_mine"
    out += ["", f"### Training-eligible matches ({tr})", ""]
    out.append(
        q(f"""SELECT medal, lobby_type, game_version_id, COUNT(*) n,
              ROUND(AVG(radiant_win::INT), 3) radiant_wr, ROUND(AVG(duration_s)/60, 1) avg_min
              FROM matches WHERE {tr} GROUP BY ALL ORDER BY ALL""")
        .pl()
        .to_pandas()
        .to_markdown(index=False)
    )
    r = one(f"SELECT MIN(start_time), MAX(start_time), COUNT(*) FROM matches WHERE {tr}")
    out.append(
        f"\nDate range: {fmt_ts(r[0])} to {fmt_ts(r[1])}; {r[2]:,} matches; "
        f"Crusader: {one(f'SELECT COUNT(*) FROM matches WHERE {tr} AND is_crusader')[0]:,}"
    )
    dup = one("SELECT COUNT(*) - COUNT(DISTINCT match_id) FROM matches")[0]
    out.append(f"Duplicate match ids: {dup}")
    nulls = one("""SELECT ROUND(AVG((nw_lead IS NULL)::INT), 4) nw_null,
                        ROUND(AVG((xp_lead IS NULL)::INT), 4) xp_null
                 FROM team_minute""")
    out.append(f"Null share in team_minute: nw_lead {nulls[0]}, xp_lead {nulls[1]}")
    pos = one("""SELECT ROUND(AVG((position IS NULL OR position IN ('UNKNOWN','FILTERED'))::INT), 3)
               FROM players p JOIN matches m USING (match_id)
               WHERE m.source = 'stratz'""")
    out.append(f"Players with unknown position (STRATZ): {pos[0]}")
    out += ["", "## My games", ""]
    out.append(
        q("""SELECT source, COUNT(*) n, MIN(to_timestamp(start_time))::DATE first,
                    MAX(to_timestamp(start_time))::DATE last
             FROM matches WHERE is_mine GROUP BY ALL""")
        .pl()
        .to_pandas()
        .to_markdown(index=False)
    )
    text = "\n".join(out)
    (DATA_DIR / "quality.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
