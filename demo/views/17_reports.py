import streamlit as st
import streamlit.components.v1 as components

from demo.src import config as C, ui

ui.page_header("Research Reports", "Written summaries of each analysis. Every number is filled in from the latest research run.")
ui.research_notice()
files = sorted(C.REPORT_DIR.glob("*.html"))
if not files:
    st.warning("No reports yet. Run `python -m demo.src.research.run reports`.")
    st.stop()
pick = st.selectbox("Report", files, format_func=lambda f: f.stem[3:].replace("_", " ").replace("ge16", "GE16").capitalize())
st.download_button("Download this report (HTML, prints to PDF)", pick.read_bytes(), pick.name, "text/html")
components.html(pick.read_text(encoding="utf-8"), height=900, scrolling=True)
