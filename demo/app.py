"""MALAYSIA GE16 PREDICTOR - Streamlit entry point.

Launch from the ge16-predictor folder:
    streamlit run demo/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Malaysia GE16 Predictor", page_icon="🗳️", layout="wide")

PAGES = Path(__file__).parent / "views"  # not "pages": Streamlit would serve that folder itself and bypass this menu
nav = st.navigation({
    "Explore": [
        st.Page(PAGES / "1_national_overview.py", title="National Overview", icon="🇲🇾", default=True),
        st.Page(PAGES / "2_state_analysis.py", title="State Analysis", icon="🗺️"),
        st.Page(PAGES / "3_constituency_explorer.py", title="Parliamentary Constituency Explorer", icon="📍"),
        st.Page(PAGES / "9_dun_explorer.py", title="DUN Explorer", icon="🏛️"),
        st.Page(PAGES / "10_polling_districts.py", title="Polling Districts & Channels", icon="🏫"),
        st.Page(PAGES / "15_geographic.py", title="Geographic Intelligence", icon="🧭"),
    ],
    "Forecast": [
        st.Page(PAGES / "11_ge16_forecast.py", title="GE16 Forecast", icon="🔮"),
        st.Page(PAGES / "6_scenario.py", title="Scenario Simulator", icon="🎛️"),
    ],
    "Analysis": [
        st.Page(PAGES / "12_socioeconomic.py", title="Socioeconomic Analysis", icon="🏘️"),
        st.Page(PAGES / "4_turnout.py", title="Turnout Intelligence", icon="🗳️"),
        st.Page(PAGES / "5_swing.py", title="Political Swing Analysis", icon="↔️"),
    ],
    "Models": [
        st.Page(PAGES / "13_ml_centre.py", title="Machine Learning Centre", icon="🤖"),
        st.Page(PAGES / "7_model_performance.py", title="Model Performance", icon="📈"),
        st.Page(PAGES / "19_model_disagreement.py", title="Model Consensus & Disagreement", icon="⚖️"),
        st.Page(PAGES / "14_explainability.py", title="Model Explainability", icon="🔍"),
    ],
    "Data & research": [
        st.Page(PAGES / "16_data_explorer.py", title="Data Explorer", icon="🗃️"),
        st.Page(PAGES / "8_data_reliability.py", title="Data Reliability", icon="🧾"),
        st.Page(PAGES / "17_reports.py", title="Research Reports", icon="📄"),
        st.Page(PAGES / "18_methodology.py", title="Methodology", icon="📘"),
    ],
}, expanded=True)

with st.sidebar:
    st.markdown("### MALAYSIA GE16 PREDICTOR")
    st.caption("National Election Intelligence & Forecasting System")
    st.caption("v0.8 · historical GE12–GE15 parliamentary results · experimental forecast")

nav.run()

from demo.src import ui  # noqa: E402

ui.provenance_footer()
