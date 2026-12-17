"""Dotawise — post-match coach.   uv run streamlit run src/dotawise/app.py"""

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Dotawise", layout="wide")
VIEWS = Path(__file__).parent / "views"
st.navigation(
    [
        st.Page(VIEWS / "coach.py", title="Coach", icon=":material/sports_esports:", default=True),
        st.Page(VIEWS / "habits.py", title="Habits", icon=":material/checklist:"),
        st.Page(VIEWS / "model_report.py", title="Model report", icon=":material/insights:"),
    ]
).run()
