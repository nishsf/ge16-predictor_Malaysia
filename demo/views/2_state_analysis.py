import altair as alt
import pandas as pd
import streamlit as st

from demo.src import config as C, features as F, landscape as L, loader, state_elections as SE, ui

ui.page_header("State Analysis", "Results, trends and the GE16 experimental forecast for each state and Federal Territory.")
R = ui.results()
hist = ui.history_panel()
states = sorted(hist["state"].unique())
state = st.selectbox("State or Federal Territory", states, index=states.index("Selangor"))

h = hist[hist["state"] == state]
sf = R["forecast_seats"]
sf = sf[sf["state"] == state]
summ = R["state_summary"].set_index("state").loc[state]
out = L.state_outlook(R["state_draws"], state)
tt = L.turnout_trend()
is_ft = state.startswith("W.P.")
last_se = SE.latest()
last_se = last_se[last_se["state"] == state]

k = st.columns(4)
k[0].metric("Parliamentary seats", int(summ["seats"]), summ["ge15_seats_won"], delta_color="off", delta_arrow="off",
            help="Seats won at GE15")
lead = summ["forecast_leading_bloc"]
k[1].metric("Forecast leader", lead, "no bloc leads" if lead == "tie" else f"{summ['prob_most_seats']:.0%} chance of most seats",
            delta_color="off", delta_arrow="off")
k[2].metric("Toss-up seats", int(summ["toss_up_seats"]), f"{int(summ['close_seats_ge15'])} close at GE15",
            delta_color="off", delta_arrow="off", help="Toss-up: the forecast winner wins under 70% of simulations. Close: margin under 5 pp.")
k[3].metric("GE15 turnout", f"{summ['ge15_turnout_pct']:.1f}%",
            f"Malaysia {tt[(tt['state'] == 'Malaysia') & (tt['ge'] == 15)]['turnout'].iloc[0]:.1f}%", delta_color="off", delta_arrow="off")

t_fore, t_hist, t_swing, t_dun, t_seats, t_cov = st.tabs(
    ["Forecast & map", "History & turnout", "Swing", "State assembly", "Constituencies", "Data coverage"])

# =============================================================================== forecast
with t_fore:
    ui.unsettled_notice()
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("##### How many seats could each bloc win here?")
        o = out[out["p90"] > 0].copy()
        o["forecast"] = o["bloc"].map(sf["winner"].value_counts()).fillna(0).astype(int)
        o = o.sort_values(["forecast", "p90"], ascending=False)
        y = alt.Y("bloc:N", sort=o["bloc"].tolist(), title=None)
        colour = alt.Color("bloc:N", scale=ui.colour_scale(o["bloc"]), legend=None)
        b = alt.Chart(o)
        ui.chart(
            (b.mark_rule(strokeWidth=3).encode(x=alt.X("p10:Q", title="Seats", axis=alt.Axis(tickMinStep=1, format="d")),
                                              x2="p90:Q", y=y, color=colour)
            + b.mark_point(filled=True, size=90, opacity=1).encode(
                x="forecast:Q", y=y, color=colour,
                tooltip=["bloc", alt.Tooltip("forecast", title="Forecast"), alt.Tooltip("p10", title="Low (80%)"),
                         alt.Tooltip("p90", title="High (80%)"),
                         alt.Tooltip("prob_most_seats:Q", format=".0%", title="Chance of most seats")])).properties(height=80 + 30 * len(o)),
            width="stretch")
        st.caption("Dot: forecast. Line: 80% of simulated elections. Simulated swings are national, so movements "
                   "particular to this state are not captured.")
        fv = L.forecast_vote_share(R["forecast_rows"], state).head(6)
        st.markdown("**Forecast vote share:** " + " · ".join(f"{r.bloc} {r.share_pct:.1f}%" for r in fv.itertuples()))
    with c2:
        mc = st.radio("Map", ["GE16 forecast", "GE15", "GE14", "GE13", "GE12"], horizontal=True)
        if mc == "GE16 forecast":
            v = sf.set_index("code").assign(colour=lambda d: d["winner"].map(C.bloc_colour))
            ui.choropleth(16, v, tooltip_cols=("winner", "margin", "confidence"), state=state, height=420)
            ui.legend(list(v["winner"].value_counts().index))
        else:
            g = int(mc[2:])
            v = h[h["ge"] == g].set_index("code").assign(colour=lambda d: d["winner_bloc"].map(C.bloc_colour))
            ui.choropleth(g, v, tooltip_cols=("winner_bloc", "margin_pct"), state=state, height=420)
            ui.legend(list(v["winner_bloc"].value_counts().index))
        st.caption("Each election is drawn on the boundaries used at that election.")

# =============================================================================== history
with t_hist:
    bt = L.bloc_trend(state).assign(election=lambda d: "GE" + d["ge"].astype(str))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Seats won")
        ui.chart(ui.stacked(bt, "seats", "Seats"), width="stretch")
    with c2:
        st.markdown("##### Vote share")
        ui.chart(ui.stacked(bt, "share_pct", "Share of valid votes (%)"), width="stretch")
    st.caption("Blocs as they stood at each election: PR, PH, GS and PN are different coalitions."
               + (" GE12 excludes walkover seats, where no votes were counted." if (~h["has_vote_data"]).any() else ""))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Vote share by party")
        ui.chart(ui.party_lines(L.party_trend(state), "share_pct", "Share of valid votes (%)"), width="stretch")
    with c2:
        st.markdown("##### Turnout against Malaysia")
        d = tt[tt["state"].isin([state, "Malaysia"])].assign(election=lambda x: "GE" + x["ge"].astype(str))
        ui.chart(alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
            x=alt.X("election:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("turnout:Q", title="Turnout (%)", scale=alt.Scale(zero=False)),
            color=alt.Color("state:N", scale=alt.Scale(domain=[state, "Malaysia"], range=["#257de0", "#8c8c8c"]), title=None),
            tooltip=["state", "election", alt.Tooltip("turnout:Q", format=".1f")]).properties(height=300), width="stretch")
    cp = L.competitiveness()
    cp = cp[cp["state"] == state].assign(election=lambda x: "GE" + x["ge"].astype(str))
    st.markdown("##### How close were the contests?")
    ui.table(cp[["election", "seats", "median_margin_pp", "close_seats", "minority_winners"]].rename(columns={
        "election": "Election", "seats": "Contested seats", "median_margin_pp": "Median margin (pp)",
        "close_seats": "Margin under 5 pp", "minority_winners": "Won with under 50%"}), hide_index=True, width="stretch",
        column_config={"Median margin (pp)": st.column_config.NumberColumn(format="%.1f")})

# =============================================================================== swing
with t_swing:
    trans = st.segmented_control("Transition", ["GE12→GE13", "GE13→GE14", "GE14→GE15"], default="GE14→GE15") or "GE14→GE15"
    sw = ui.swing_table()
    d = sw[(sw["target_ge"] == int(trans[-2:])) & (sw["state"] == state) & (sw["lin_contested"] == 1)]
    d = d[~d["comparability"].isin(F.NOT_COMPARABLE)]
    if d.empty:
        st.info("No comparable seats for this transition.")
    else:
        a = d.groupby("bloc").agg(seats=("swing_pp", "size"), swing=("swing_pp", "mean")).reset_index()
        st.markdown("##### Average change in vote share per seat")
        ui.chart(alt.Chart(a).mark_bar(cornerRadiusEnd=4, height=16).encode(
            x=alt.X("swing:Q", title="Change (percentage points)"), y=alt.Y("bloc:N", sort="-x", title=None),
            color=alt.Color("bloc:N", scale=ui.colour_scale(a["bloc"]), legend=None),
            tooltip=["bloc", alt.Tooltip("swing:Q", format="+.1f"), alt.Tooltip("seats", title="Seats measured")])
            .properties(height=60 + 28 * len(a)), width="stretch")
        st.caption("Each bloc against the earlier vote of its own member parties, only in seats those parties contested both "
                   "times and whose boundaries are comparable. A bloc measured in one or two seats is not a state trend.")
        big = a[a["seats"] >= 2]["bloc"].tolist() or a["bloc"].tolist()
        m = d[d["bloc"].isin(big)][["seat", "bloc", "swing_pp"]]
        st.markdown("##### By constituency")
        lim = float(m["swing_pp"].abs().max())
        ui.chart(alt.Chart(m).mark_rect().encode(
            x=alt.X("bloc:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("seat:N", title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color("swing_pp:Q", title="Change (pp)",
                            scale=alt.Scale(range=["#c0504d", "#d9d9d9", "#257de0"], domain=[-lim, 0, lim])),
            tooltip=["seat", "bloc", alt.Tooltip("swing_pp:Q", format="+.1f")]).properties(height=60 + 20 * m["seat"].nunique()),
            width="stretch")

# =============================================================================== state assembly
with t_dun:
    if is_ft:
        st.info(f"{state} is a Federal Territory: it has no State Legislative Assembly, so there are no DUN seats.")
    elif last_se.empty:
        st.warning("State election data has not been collected yet (collector source `meco_headline_ballots`).")
    else:
        e = SE.elections()
        pend = e[(e["state"] == state) & (e["status"] == "pending")]
        st.caption("State elections are separate contests from parliamentary ones, on smaller seats and at different times. "
                   "They are shown as recent evidence and are not used by the GE16 forecast.")
        if len(pend):
            p = pend.iloc[-1]
            st.info(f"The data list a state election on {p['date']:%d %B %Y}. Its result was not available when the data "
                    "were downloaded.")
        r = SE.results()
        r = r[r["state"] == state].sort_values("year")
        r["election"] = r["year"].astype(str)
        lr = last_se.iloc[0]
        rl = r[r["election"] == str(lr["year"])].sort_values("seats", ascending=False)
        a, b, c = st.columns(3)
        a.metric(f"Latest: {lr['date']:%B %Y}", f"{int(lr['seats'])} DUN seats")
        b.metric("Largest bloc", f"{rl.iloc[0]['bloc']} {int(rl.iloc[0]['seats'])}",
                 "majority" if rl.iloc[0]["seats"] > lr["seats"] / 2 else "no majority alone", delta_color="off", delta_arrow="off")
        c.metric("Turnout", f"{lr['turnout_pct']:.1f}%")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Assembly seats")
            ui.chart(ui.stacked(r, "seats", "Seats", height=230), width="stretch")
        with c2:
            st.markdown("##### Vote share")
            ui.chart(ui.stacked(r, "share_pct", "Share of valid votes (%)", height=230), width="stretch")
        st.markdown("##### Latest state election beside GE15 in this state")
        g15 = L.bloc_trend(state).query("ge == 15")[["bloc", "share_pct"]].rename(columns={"share_pct": "GE15 vote (%)"})
        cm = rl[["bloc", "seats", "candidates", "share_pct"]].merge(g15, on="bloc", how="outer").rename(columns={
            "bloc": "Bloc", "seats": "Seats", "candidates": "Candidates", "share_pct": "State vote (%)"})
        ui.table(cm.sort_values("State vote (%)", ascending=False), hide_index=True, width="stretch",
                     column_config={x: st.column_config.NumberColumn(format="%.1f") for x in ["State vote (%)", "GE15 vote (%)"]})
        st.caption("Not a like-for-like swing: blocs contest different numbers of seats in each election.")
        with st.expander("Parties that have changed coalition since GE15 (all states)"):
            ui.table(SE.coalition_changes().rename(columns={
                "party": "Party", "ge15_bloc": "Stood for at GE15", "bloc_now": "Stood for since", "last_seen": "Latest election",
                "states": "States", "candidates": "Candidates", "won": "Seats won"}), hide_index=True, width="stretch")
            st.caption("Read from state and by-election nominations after 2022. Not applied to the forecast.")

# =============================================================================== constituencies
with t_seats:
    wide = h.pivot_table(index="code", columns="ge", values="winner_bloc", aggfunc="first")
    wide.columns = [f"GE{c}" for c in wide.columns]
    tbl = sf[["code", "seat", "ge15_margin", "winner", "prob_of_point_winner", "confidence", "runner_up", "flags"]].merge(
        wide.reset_index(), on="code").sort_values("prob_of_point_winner")
    tbl = tbl[["seat", "GE12", "GE13", "GE14", "GE15", "ge15_margin", "winner", "prob_of_point_winner", "confidence",
               "runner_up", "flags"]].rename(columns={
        "seat": "Constituency", "ge15_margin": "GE15 margin (pp)", "winner": "GE16 forecast", "prob_of_point_winner": "Chance",
        "confidence": "Status", "runner_up": "Second place", "flags": "Data notes"})
    ui.table(tbl, hide_index=True, width="stretch",
                 column_config={"Chance": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "GE15 margin (pp)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Least secure first. The same code at different elections does not guarantee the same area: see Data notes.")
    st.download_button("Download (CSV)", tbl.to_csv(index=False).encode("utf-8-sig"), f"ge16_{state}.csv", "text/csv")

# =============================================================================== coverage
with t_cov:
    walk = (~h["has_vote_data"]).any()
    cov = pd.DataFrame([
        ("Parliamentary results, GE12–GE15", "Available", f"{int(h['has_vote_data'].sum())} of {len(h)} seat results have votes"
         + ("; the rest were walkovers" if walk else "")),
        ("Parliamentary boundaries", "Audited" if summ["region"] == "Peninsular" else "Not audited",
         "2003 to 2018 change audited" if summ["region"] == "Peninsular" else
         f"The boundary change before {'GE15 (2019)' if state == 'Sabah' else 'GE14 (2015)'} has not been audited"),
        ("Seats with limited history", str(int(summ["limited_history_seats"])),
         "The GE15 winner has no GE14 record there, or the 2018 boundary change was large"),
        ("State assembly results", "Not applicable" if is_ft else ("Available" if len(last_se) else "Not collected"),
         "Federal Territory" if is_ft else (f"Latest {last_se['date'].iloc[0]:%B %Y}" if len(last_se) else "")),
        ("Votes by polling district and channel", "Available", "GE12–GE15. Not matched between elections"),
        ("Income, population and other indicators", "Not yet in the app", "Planned for Phase 4"),
    ], columns=["Data", "Status", "Detail"])
    ui.table(cov, hide_index=True, width="stretch")
    if state == "Sarawak":
        st.caption("An Election Commission redelineation review is under way in Sarawak and could change boundaries before GE16.")
