import altair as alt
import pandas as pd
import streamlit as st

from demo.src import features as F, ui

ui.page_header("Political Swing Analysis",
               "Swing = a bloc's vote share at election T minus the share its member parties won at T−1 "
               "(party-composition lineage). Coalitions are not treated as continuous identities.")
sw = ui.swing_table()

c1, c2, c3 = st.columns(3)
trans = c1.selectbox("Transition", ["GE12→GE13", "GE13→GE14", "GE14→GE15"], index=2)
t = int(trans[-2:])
d = sw[sw["target_ge"] == t]
main = d.groupby("bloc")["actual_share"].count().sort_values(ascending=False)
bloc_opts = main[main >= 10].index.tolist()
bloc = c2.selectbox("Bloc (as at target election)", bloc_opts)
excl = c3.checkbox("Exclude seats with non-comparable boundaries", value=True,
                   help="Drops seats whose 2003→2018 same-code area overlap is below 75% (Peninsular audit). "
                        "Sabah/Sarawak changes are unaudited and are kept, but flagged.")
if excl:
    d = d[~d["comparability"].isin(F.NOT_COMPARABLE)]

if st.checkbox("Only seats the bloc's parties contested both times", value=True,
               help="Without this, a party standing in a seat for the first time shows its whole vote as 'swing'."):
    d = d[d["lin_contested"] == 1]

st.markdown("##### National swing by bloc (contested seats, mean of seat swings)")
nat = d.groupby("bloc").agg(seats=("swing_pp", "size"), mean_swing_pp=("swing_pp", "mean"),
                            median_swing_pp=("swing_pp", "median"), mean_share_t=("actual_share", "mean"),
                            mean_lineage_share_t_1=("lin_share", "mean")).reset_index()
nat = nat[nat["seats"] >= 10].sort_values("mean_swing_pp")
ui.chart(alt.Chart(nat).mark_bar(cornerRadiusEnd=4, height=16).encode(
    x=alt.X("mean_swing_pp:Q", title="Mean seat swing (pp)"), y=alt.Y("bloc:N", sort="x", title=None),
    color=alt.Color("bloc:N", scale=ui.colour_scale(nat["bloc"]), legend=None),
    tooltip=list(nat.columns)).properties(height=40 + 28 * len(nat)), width="stretch")
ui.table(nat, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in nat.columns if c not in ("bloc", "seats")})
if t == 14:
    st.caption("GE13→GE14 shows the structural break. PH at GE14 included BERSATU and AMANAH, which had no GE13 "
               "record, and PAS left the opposition coalition. Lineage swing captures this only partly.")

dd = d[d["bloc"] == bloc]
c1, c2 = st.columns(2)
with c1:
    st.markdown(f"##### {bloc}: distribution of seat swings")
    ui.chart(alt.Chart(dd).mark_bar(color=ui.C.bloc_colour(bloc), cornerRadiusEnd=2).encode(
        x=alt.X("swing_pp:Q", bin=alt.Bin(step=2.5), title="Seat swing (pp)"),
        y=alt.Y("count():Q", title="Seats"), tooltip=["count()"]).properties(height=260), width="stretch")
with c2:
    st.markdown(f"##### {bloc}: mean swing by state")
    st_ = dd.groupby("state").agg(seats=("swing_pp", "size"), mean_swing_pp=("swing_pp", "mean")).reset_index()
    ui.chart(alt.Chart(st_).mark_bar(cornerRadiusEnd=3, height=12, color=ui.C.bloc_colour(bloc)).encode(
        x=alt.X("mean_swing_pp:Q", title="Mean seat swing (pp)"), y=alt.Y("state:N", sort="x", title=None),
        tooltip=["state", "seats", alt.Tooltip("mean_swing_pp:Q", format=".2f")]).properties(height=300),
        width="stretch")

st.markdown(f"##### {bloc}: seat-level swing ({trans})")
show = dd.sort_values("swing_pp")[["code", "seat", "state", "parties", "lin_share", "actual_share", "swing_pp",
                                   "lin_contested", "comparability"]]
ui.table(show.rename(columns={"lin_share": "lineage_share_T-1", "actual_share": "share_T"}), hide_index=True,
             width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["lineage_share_T-1", "share_T", "swing_pp"]})
st.caption("Stood last time = 0 means none of the bloc's member parties stood in the seat at T−1: that swing is "
           "from zero and reflects a new entrant, not voters changing sides.")
