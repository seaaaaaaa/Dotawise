"""Entry point for the hosted public demo on Streamlit Community Cloud (DECISIONS D39).

Community Cloud runs this file with deploy/requirements.txt (it wins over the repo's uv.lock
because it sits next to the entry point). It switches the app to public mode, downloads the
model bundle named in deploy/bundle.json from the GitHub release once per server, checks its
sha256, and then runs the normal app. Locally:

    uv run streamlit run deploy/streamlit_app.py
"""

import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))  # the host installs dependencies, not the package
os.environ.setdefault("DOTAWISE_PUBLIC", "1")
os.environ.setdefault("DOTAWISE_DATA_DIR", str(ROOT / "data" / "public_bundle"))

import streamlit as st  # noqa: E402

from dotawise.public import ensure_bundle  # noqa: E402


@st.cache_resource(show_spinner="Downloading the model (first visit after a restart only)...")
def _bundle() -> str:
    info = json.loads((HERE / "bundle.json").read_text())
    ensure_bundle(Path(os.environ["DOTAWISE_DATA_DIR"]), info["url"], info["sha256"])
    return info["sha256"]


_bundle()
runpy.run_path(str(ROOT / "src" / "dotawise" / "app.py"), run_name="__main__")
