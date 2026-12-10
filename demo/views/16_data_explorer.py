import streamlit as st

from demo.src import features as F, loader, ui
from demo.src.research import catalogue, socio_data as D

ui.page_header("Data Explorer", "Look through and download the data behind every page.")
BY_ELECTION = {
    "Candidates by seat": loader.load_candidates, "Seat results": loader.load_seats, "Votes by bloc and seat": ui.seat_bloc,
    "Turnout (full roll)": lambda g: loader.seat_total_turnout().query("ge == @g"),
    "Turnout (in person)": lambda g: loader.seat_turnout().query("ge == @g"),
    "Model inputs (features)": F.transition}
OTHER = {"Living conditions by seat": D.long_table, "Source registry": catalogue.source_registry,
         "Feature dictionary": lambda: catalogue.FEATURE_DICTIONARY}
c1, c2, c3 = st.columns(3)
name = c1.selectbox("Dataset", [*BY_ELECTION, *OTHER])
if name in BY_ELECTION:
    d = BY_ELECTION[name](int(c2.selectbox("Election", ["GE15", "GE14", "GE13", "GE12"])[2:]))
else:
    d = OTHER[name]()
if "state" in d:
    s = c3.multiselect("State", sorted(d["state"].dropna().unique()))
    d = d[d["state"].isin(s)] if s else d
q = st.text_input("Search any text")
if q:
    text = d.select_dtypes(include=["object", "string"])
    d = d[text.apply(lambda col: col.astype(str).str.contains(q, case=False, regex=False)).any(axis=1)]
st.caption(f"{len(d):,} rows, {d.shape[1]} columns. These are the real column names, so they match the download. A zero and a blank are different: blank means not recorded or not applicable.")
st.dataframe(d, hide_index=True, width="stretch", height=520)
ui.download(d, name.lower().replace(" ", "_"))
st.caption("Each source keeps its own licence, listed in the source registry. Check it before republishing. Candidates' ethnicity, "
           "sex and age exist in the original files and are left out here on purpose.")
