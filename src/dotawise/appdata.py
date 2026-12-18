"""Cached loaders shared by the app's pages (one cache for Coach, Habits and Analyse)."""

from __future__ import annotations

import json
from typing import Any

import polars as pl
import requests
import streamlit as st

from .benchmarks import Benchmarks, medal_counts, nearest_medal, rank_medals
from .config import DATA_DIR, HIGH_TABLES_DIR, MY_ACCOUNT_ID, PUBLIC, TABLES_DIR
from .opendota import is_parsed
from .pipeline import latest_model_dir, load_tables
from .public import (
    BENCH_DIR,
    RANK_BENCH_DIR,
    SharedOpenDota,
    habit_medal,
    habit_rows,
    load_schema,
)
from .winprob import load

HIGH_TABLES = HIGH_TABLES_DIR  # Legend+ collection (D41)


@st.cache_resource
def _model(name: str | None) -> tuple[Any, dict | None]:
    """Cached per model directory name, so a retrain (new LATEST) is picked up on refresh."""
    d = latest_model_dir()
    if d is None or name is None:
        return None, None
    return load(d), json.loads((d / "meta.json").read_text())


@st.cache_data
def _tables(stamp: float) -> dict[str, pl.DataFrame]:
    """Cached per tables modification time, so a rebuild is picked up on refresh."""
    return load_tables()


@st.cache_resource
def _bench(stamp: float) -> tuple[Benchmarks, pl.DataFrame]:
    t = _tables(stamp)
    b = Benchmarks().fit(t)
    return b, b.my_games(t, MY_ACCOUNT_ID)


def tables_stamp() -> float:
    f = TABLES_DIR / "matches.parquet"
    return f.stat().st_mtime if f.exists() else 0.0


def get_model() -> tuple[Any, dict | None]:
    d = latest_model_dir()
    return _model(d.name if d else None)


def get_tables() -> dict[str, pl.DataFrame]:
    return _tables(tables_stamp())


def get_bench() -> tuple[Benchmarks, pl.DataFrame]:
    return _bench(tables_stamp())


# ---------------------------------------------------------------- Analyse a match (D38)
# The public bundle has no tables: peer statistics and the tables' schema come from files that
# scripts/export_public.py writes. Running privately, they come from the live tables.


@st.cache_resource
def get_opendota() -> SharedOpenDota:
    """One OpenDota client for every visitor (shared throttle and parse budget)."""
    return SharedOpenDota()


@st.cache_resource
def _peer_bench(stamp: float) -> Benchmarks:
    return Benchmarks.load(BENCH_DIR) if PUBLIC else _bench(stamp)[0]


@st.cache_resource
def _schema(stamp: float) -> dict[str, pl.DataFrame]:
    return load_schema() if PUBLIC else {k: v.clear() for k, v in _tables(stamp).items()}


@st.cache_data
def _high_tables(stamp: float) -> dict[str, pl.DataFrame] | None:
    return load_tables(HIGH_TABLES) if (HIGH_TABLES / "matches.parquet").exists() else None


def _table_sets(stamp: float) -> list[dict[str, pl.DataFrame]]:
    high = _high_tables(stamp)
    return [_tables(stamp)] + ([high] if high is not None else [])


@st.cache_data
def _rank_medals(stamp: float) -> list[int]:
    if PUBLIC:
        return sorted(int(d.name) for d in RANK_BENCH_DIR.glob("*") if d.name.isdigit())
    return rank_medals(medal_counts(*_table_sets(stamp)))


@st.cache_resource(show_spinner="Preparing the comparison for this rank…")
def _rank_bench(medal: int, stamp: float) -> Benchmarks:
    if PUBLIC:
        return Benchmarks.load(RANK_BENCH_DIR / str(medal))
    sets = _table_sets(stamp)
    t = max(sets, key=lambda t: medal_counts(t).get(medal, 0))
    return Benchmarks().fit(t, medal=medal)


def get_rank_bench(medal: int | None) -> Benchmarks:
    """Winners at this match's average medal, or the nearest medal with enough games (D42).
    Falls back to the Crusader benchmark if no per-medal benchmarks exist."""
    stamp = 0.0 if PUBLIC else tables_stamp()
    avail = _rank_medals(stamp)
    if not avail:
        return get_peer_bench()
    return _rank_bench(nearest_medal(medal, avail), stamp)


def get_peer_bench() -> Benchmarks:
    return _peer_bench(0.0 if PUBLIC else tables_stamp())


def get_schema() -> dict[str, pl.DataFrame]:
    return _schema(0.0 if PUBLIC else tables_stamp())


# ---------------------------------------------------------------- habit effects (D47)
EFFECTS_FILE = DATA_DIR / "reports" / "habit_effects.parquet"


@st.cache_data
def _effects(stamp: float) -> pl.DataFrame | None:
    return pl.read_parquet(EFFECTS_FILE) if EFFECTS_FILE.exists() else None


def get_effects_table() -> pl.DataFrame | None:
    """scripts/habit_effects.py output (one row per role and measure), or None."""
    return _effects(EFFECTS_FILE.stat().st_mtime if EFFECTS_FILE.exists() else 0.0)


def get_effects() -> dict[tuple[str, str], dict[str, Any]]:
    """(role, metric) -> effect row, for coaching.suggestions(effects=...)."""
    t = get_effects_table()
    if t is None:
        return {}
    return {(r["role"], r["metric"]): r for r in t.iter_rows(named=True)}


# ---------------------------------------------------------------- habits across games (D48)
@st.cache_data(ttl=3600, max_entries=200, show_spinner=False)
def account_habits(picks: tuple[tuple[int, int], ...]) -> tuple[pl.DataFrame, int | None, int]:
    """The visitor's rows over their parsed games (public.habit_rows), the medal they are
    compared at, and how many games were read. One OpenDota call per game the client hasn't
    cached; cached per set of games, so a new parse gives a new entry."""
    od = get_opendota()
    raws: list[tuple[dict[str, Any], int]] = []
    for mid, slot in picks:
        try:
            raw = od.match(mid)
        except requests.RequestException:
            continue
        if raw and is_parsed(raw):
            raws.append((raw, slot))
    medal = habit_medal([r for r, _ in raws])
    bench = get_rank_bench(medal)
    return habit_rows(raws, get_schema(), bench), bench.medal, len(raws)
