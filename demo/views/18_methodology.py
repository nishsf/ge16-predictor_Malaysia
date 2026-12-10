import streamlit as st

from demo.src import config as C, ui

ui.page_header("Methodology & Documentation")
DOCS = C.PROJECT_DIR / "docs"
FILES = {"How it works": "methodology/METHODOLOGY.md", "Model cards": "model_cards/MODEL_CARDS.md",
         "Project audit": "PROJECT_AUDIT.md", "What is left to do": "BACKLOG.md"}
for tab, f in zip(st.tabs(list(FILES)), FILES.values()):
    p = DOCS / f
    tab.markdown(p.read_text(encoding="utf-8") if p.exists() else f"Not written yet: {f}")
