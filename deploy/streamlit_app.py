"""Entry point for the hosted public demo on Streamlit Community Cloud (DECISIONS D39).

Community Cloud runs this file with deploy/requirements.txt (it wins over the repo's uv.lock
because it sits next to the entry point). It switches the app to public mode, downloads the
model bundle named in deploy/bundle.json from the GitHub release once per server, checks its
sha256, and then runs the normal app.

Community Cloud pulls a new commit into the running server without restarting Python, so modules
imported by the old code would stay loaded (an ImportError when a page needs something new) and
the bundle would not be fetched again. Each run therefore fingerprints the app code and
bundle.json; when that changes, the old dotawise modules and Streamlit caches are dropped first
(D44). Locally:

    uv run streamlit run deploy/streamlit_app.py
"""

import hashlib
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


def code_version() -> str:
    """Fingerprint of everything this server runs: the app's modules and the bundle it uses."""
    h = hashlib.sha256()
    for f in sorted([*(ROOT / "src" / "dotawise").rglob("*.py"), HERE / "bundle.json"]):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


@st.cache_resource
def _server_state() -> dict[str, str]:
    return {}


def drop_stale_code(version: str) -> bool:
    """After a pull into a running server: forget the old modules and everything cached by them.
    Also when the version is unknown but dotawise is already loaded (a server started before
    this check existed). Returns True if anything was dropped."""
    loaded = [m for m in sys.modules if m == "dotawise" or m.startswith("dotawise.")]
    if _server_state().get("code") == version or not loaded:
        _server_state()["code"] = version
        return False
    for m in loaded:
        del sys.modules[m]
    st.cache_data.clear()
    st.cache_resource.clear()
    _server_state()["code"] = version
    return True


drop_stale_code(code_version())

from dotawise.public import ensure_bundle  # noqa: E402


@st.cache_resource(show_spinner="Downloading the model (first visit after an update only)...")
def _bundle(sha256: str) -> str:
    info = json.loads((HERE / "bundle.json").read_text())
    ensure_bundle(Path(os.environ["DOTAWISE_DATA_DIR"]), info["url"], sha256)
    return sha256


_bundle(json.loads((HERE / "bundle.json").read_text())["sha256"])
runpy.run_path(str(ROOT / "src" / "dotawise" / "app.py"), run_name="__main__")
