"""Cached loaders shared by the app's pages (one cache for Coach and Habits)."""

from __future__ import annotations

import json
from typing import Any

import polars as pl
import streamlit as st

from .benchmarks import Benchmarks
from .config import MY_ACCOUNT_ID, TABLES_DIR
from .pipeline import latest_model_dir, load_tables
from .winprob import load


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
