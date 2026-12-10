import altair as alt
import pandas as pd
import streamlit as st

from demo.src import config as C, local as X, state_elections as SE, ui

ui.page_header("DUN Explorer", "State Legislative Assembly seats: state election results since 2008, and how each area voted "
               "in parliamentary elections.")
areas = X.dun_areas()
cand = X.dun_candidates()
if cand.empty:
    st.warning("State election data has not been collected yet (collector source `meco_headline_ballots`).")
    st.stop()

asked = st.query_params.get("dun", "")  # e.g. Johor|N.01
names = cand.sort_values("date").groupby(["state", "dun_code"])["dun_name"].last()
states = sorted(s for s in areas["state"].unique() if s not in X.FEDERAL_TERRITORIES)
c1, c2 = st.columns([1, 2])
st0 = asked.split("|")[0]
state = c1.selectbox("State", states, index=states.index(st0) if st0 in states else states.index("Johor"))
a = areas[areas["state"] == state].copy()
a["label"] = a["dun_code"] + " " + [names.get((state, d), "") for d in a["dun_code"]]
opts = a["label"].tolist()
pre = [o for o in opts if asked == f"{state}|{o.split(' ')[0]}"]
label = c2.selectbox("DUN", opts, index=opts.index(pre[0]) if pre else 0)
dun = label.split(" ")[0]
st.query_params["dun"] = f"{state}|{dun}"
row = a[a["dun_code"] == dun].iloc[0]

res = X.dun_results()
res = res[(res["state"] == state) & (res["dun_code"] == dun)].sort_values("date")
last = res.iloc[-1]
unopposed = last["result"] == "won_uncontested"
k = st.columns(4)
k[0].metric("Held by", last["winner_bloc"], f"{last['winner_party']} · {last['label']}", delta_color="off", delta_arrow="off")
k[1].metric("Margin", "unopposed" if unopposed else f"{last['margin_pp']:.1f} pp",
            None if unopposed else f"over {last['runner_up']}", delta_color="off", delta_arrow="off")
k[2].metric("Turnout", "n/a" if unopposed else f"{last['turnout']:.1f}%",
            None if unopposed else f"{int(last['roll']):,} voters", delta_color="off", delta_arrow="off")
k[3].metric("Parliamentary seat", row["code"], row["seat"][6:], delta_color="off", delta_arrow="off")

e = SE.elections()
pend = e[(e["state"] == state) & (e["status"] == "pending")]
if len(pend):
    st.info(f"The data list a state election on {pend.iloc[-1]['date']:%d %B %Y}, with results not declared when the data were "
            "downloaded. Only seats won unopposed are shown as decided.")

t_hist, t_parl, t_map, t_all, t_note = st.tabs(
    ["State elections", "Parliamentary vote here", "Map", "All DUN seats", "Forecast and data notes"])

# =============================================================================== state elections
with t_hist:
    cc = cand[(cand["state"] == state) & (cand["dun_code"] == dun)]
    contested = cc[cc["votes"] > 0].sort_values("date")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("##### Vote share")
        d = contested.groupby(["date", "label", "bloc"], as_index=False)["share"].sum().sort_values("date")
        ui.chart(ui.stacked(d, "share", "Vote share (%)", y="label", height=60 + 34 * d["label"].nunique()), width="stretch")
    with c2:
        st.markdown("##### Margin and turnout")
        ui.table(res.iloc[::-1][["label", "winner_bloc", "margin_pp", "turnout", "vintage"]].rename(columns={
            "label": "Contest", "winner_bloc": "Winner", "margin_pp": "Margin (pp)", "turnout": "Turnout (%)", "vintage": "Boundaries"}),
            hide_index=True, width="stretch",
            column_config={x: st.column_config.NumberColumn(format="%.1f") for x in ["Margin (pp)", "Turnout (%)"]})
    if res["vintage"].nunique() > 1:
        old = res[res["vintage"] != res["vintage"].iloc[-1]]
        nm = [n for n in old["dun_name"].unique() if n.upper() != last["dun_name"].upper()]
        st.warning(f"Boundaries changed. Contests on the {old['vintage'].iloc[-1]} boundaries used the same number, {dun}, "
                   + (f"for a seat then called {nm[-1]}" if nm else "but may have covered a different area")
                   + ". They are not comparable with later ones.")
    sw = X.dun_swing(state, dun)
    st.markdown("##### Swing between state elections")
    if sw.empty:
        st.info("No two contested elections on the same boundaries.")
    else:
        ui.table(sw.iloc[::-1].rename(columns={"transition": "Between", "bloc": "Bloc", "before": "Before (%)", "after": "After (%)",
                                          "swing_pp": "Change (pp)"}), hide_index=True, width="stretch",
                     column_config={x: st.column_config.NumberColumn(format="%.1f") for x in ["Before (%)", "After (%)", "Change (pp)"]})
        st.caption("Only elections on the same boundaries. Each bloc is measured against the earlier vote of the parties that now "
                   "form it, even if they then stood for another coalition, so a change of ally shows up as swing.")
    st.markdown("##### Candidates")
    contests = cc.drop_duplicates("date").sort_values("date", ascending=False)["label"].tolist()
    for tab, lab in zip(st.tabs(contests), contests):
        with tab:
            ui.table(cc[cc["label"] == lab].sort_values("rank")[["name_on_ballot", "party", "bloc", "votes", "share"]].rename(columns={
                "name_on_ballot": "Candidate", "party": "Party", "bloc": "Bloc", "votes": "Votes", "share": "Share (%)"}),
                hide_index=True, width="stretch", column_config={"Share (%)": st.column_config.NumberColumn(format="%.1f")})

# =============================================================================== parliamentary vote
with t_parl:
    st.caption("Votes cast for **parliamentary** candidates at polling stations in this DUN area. This is not a state election "
               "result. Postal votes are not recorded by DUN, so they are missing here.")
    vint = {g: X.dun_vintage(state, C.ELECTION_DATES[g]) for g in C.ELECTIONS}
    same = [g for g in C.ELECTIONS if vint[g] == vint[15]]
    pv = pd.concat([X.parliament_vote_by_dun(g) for g in same])
    pv = pv[(pv["state"] == state) & (pv["dun_code"] == dun)].assign(election=lambda d: "GE" + d["ge"].astype(str))
    ui.chart(ui.stacked(pv.sort_values("ge"), "share", "Share of votes (%)", height=60 + 40 * pv["ge"].nunique()), width="stretch")
    st.caption(f"Elections shown: {', '.join(f'GE{g}' for g in same)}, which used the same DUN boundaries.")
    both = pv[pv["ge"] == 15][["bloc", "share"]].rename(columns={"share": "GE15 parliament (%)"})
    lastc = contested[contested["date"] == contested["date"].max()].groupby("bloc", as_index=False)["share"].sum()
    if len(lastc):
        lab = f"{contested['label'].iloc[-1]} state (%)"
        cm = both.merge(lastc.rename(columns={"share": lab}), on="bloc", how="outer").rename(columns={"bloc": "Bloc"})
        st.markdown("##### Parliamentary and state votes side by side")
        ui.table(cm.sort_values("GE15 parliament (%)", ascending=False), hide_index=True, width="stretch",
                     column_config={x: st.column_config.NumberColumn(format="%.1f") for x in ["GE15 parliament (%)", lab]})

# =============================================================================== map
lat = X.latest_dun_results(state)
with t_map:
    region = C.region_of(state)
    mode = st.radio("Colour by", ["Latest state election", "GE15 parliamentary vote"], horizontal=True)
    gj = ui.local_geojson("dun", region, C.DELIMITATION[region][15], state)
    if gj is None:
        st.warning("DUN boundaries for this state have not been collected.")
    else:
        if mode == "Latest state election":
            v = lat.set_index("dun_code").assign(colour=lambda d: d["winner_bloc"].map(C.bloc_colour))
            v["margin_pp"] = v["margin_pp"].map(lambda m: "unopposed" if pd.isna(m) else f"{m:.1f} pp")
            tips, key = {"winner_bloc": "Won by", "margin_pp": "Margin", "label": "Contest"}, "winner_bloc"
        else:
            v = X.parliament_vote_by_dun(15)
            v = v[v["state"] == state].sort_values("share", ascending=False).drop_duplicates("dun_code").set_index("dun_code")
            v["colour"] = v["bloc"].map(C.bloc_colour)
            tips, key = {"bloc": "Most votes", "share": "Share (%)"}, "bloc"
        ui.local_map(gj, v, tips)
        ui.legend(list(v[key].value_counts().index))
        st.caption("DUN boundaries as collected from ElectionData.MY. Not audited by this project.")

# =============================================================================== all seats
with t_all:
    st.markdown(f"##### All {len(lat)} DUN seats in {state}, closest first")
    tb = lat.sort_values("margin_pp")[["dun_code", "dun_name", "seat", "label", "winner_bloc", "runner_up", "share", "margin_pp", "turnout"]]
    tb = tb.rename(columns={"dun_code": "Code", "dun_name": "DUN", "seat": "Parliamentary seat", "label": "Last contest",
                            "winner_bloc": "Won by", "runner_up": "Second", "share": "Share (%)", "margin_pp": "Margin (pp)",
                            "turnout": "Turnout (%)"})
    ui.table(tb, hide_index=True, width="stretch", height=500,
                 column_config={x: st.column_config.NumberColumn(format="%.1f") for x in ["Share (%)", "Margin (pp)", "Turnout (%)"]})
    st.download_button("Download (CSV)", tb.to_csv(index=False).encode("utf-8-sig"), f"dun_{state}.csv", "text/csv")

# =============================================================================== notes
with t_note:
    st.markdown("""
**Why there is no DUN forecast.** GE16 elects Parliament, not state assemblies. State elections now fall on different dates in most
states, so a DUN forecast would need its own model and backtests. This page shows evidence instead.

**What is comparable.** A DUN's number can be reused for a different area after a redelineation. Elections are compared only on the
same boundaries: Peninsular 2008–2013 and 2018 onwards, Sabah 2008–2018 and 2020 onwards, Sarawak 2011 and 2016 onwards.

**Sources.** ElectionData.MY: state results since 2008, parliamentary channel results GE12–GE15, DUN boundaries. Boundary dates are
inferred from the data and have not been legally verified.
""")
