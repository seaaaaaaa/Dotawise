"""Dotawise — post-match coach.   uv run streamlit run src/dotawise/app.py"""

from pathlib import Path

import streamlit as st

from dotawise.config import PUBLIC

st.set_page_config(page_title="Dotawise", layout="wide")
VIEWS = Path(__file__).parent / "views"
analyse = st.Page(VIEWS / "analyse.py", title="Analyse a match", icon=":material/search:",
                  default=PUBLIC)  # fmt: skip
report = st.Page(VIEWS / "model_report.py", title="Model report", icon=":material/insights:")
if PUBLIC:  # D38: no personal pages, no review buttons
    pages = [analyse, report]
else:
    pages = [
        st.Page(VIEWS / "coach.py", title="Coach", icon=":material/sports_esports:", default=True),
        st.Page(VIEWS / "habits.py", title="Habits", icon=":material/checklist:"),
        analyse,
        report,
    ]
st.navigation(pages).run()
