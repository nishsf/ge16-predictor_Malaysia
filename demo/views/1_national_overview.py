import altair as alt
import pandas as pd
import streamlit as st

from demo.src import config as C, landscape as L, ui

st.title("MALAYSIA GE16 PREDICTOR")
st.subheader("National Election Intelligence, Forecasting & Analytical Platform")

R = ui.results()
proj = R["forecast_projection"]
seats = R["forecast_seats"]
rows = R["forecast_rows"]
meta = R["forecast_meta"]
point = proj.set_index("bloc")["projected_seats"].to_dict()

if meta["model"] == "persistence":
    st.info("**Experimental forecast. The seat figures repeat the GE15 result.** In backtests, no model picked seat "
            "winners better than carrying the last result forward. The useful part is the **uncertainty**: how wide "
            "each range is, and which seats are close. No polls, by-elections or state elections are used.", icon="📌")
else:
    ui.experimental_notice()
ui.unsettled_notice()

# ---- headline tiles
top = proj[proj["bloc"] != "Unprojected"].head(6)
st.markdown(f"#### GE16 experimental seat forecast · {C.N_SEATS} seats, majority {C.MAJORITY}")
for col, r in zip(st.columns(len(top)), top.itertuples()):
    col.metric(r.bloc, f"{r.projected_seats}", f"80% range {r.sim_p10}–{r.sim_p90}", delta_color="off",
               delta_arrow="off", help=f"GE15 actual: {r.ge15_seats}.")

t_fore, t_gov, t_close, t_state, t_hist = st.tabs(
    ["Forecast & map", "Government formation", "Competitive seats", "State by state", "History & trends"])
bt = L.bloc_trend()

# =============================================================================== forecast & map
with t_fore:
    mode = st.radio("Map shows", ["GE16 forecast winner", "How secure the forecast is", "GE15 actual winner"],
                    horizontal=True)
    v = seats.set_index("code").copy()
    v["chance"] = v["prob_of_point_winner"].map("{:.0%}".format)
    if mode == "GE15 actual winner":
        v["colour"], tips = v["ge15_winner"].map(C.bloc_colour), ("ge15_winner", "ge15_margin")
    elif mode == "GE16 forecast winner":
        v["colour"], tips = v["winner"].map(C.bloc_colour), ("winner", "chance", "ge15_margin")
    else:
        v["colour"] = v["confidence"].map({"likely": "#1f4e79", "lean": "#6fa8dc", "toss-up": "#d9d9d9"})
        tips = ("winner", "confidence", "chance")
    ui.choropleth(15 if mode == "GE15 actual winner" else 16, v, tooltip_cols=tips)
    if mode == "How secure the forecast is":
        st.markdown("Dark blue: likely (wins at least 90% of simulations) · light blue: lean (70–90%) · grey: toss-up")
    else:
        ui.legend(list(v["ge15_winner" if mode.startswith("GE15") else "winner"].value_counts().index))
    st.caption("Boundaries: Peninsular 2018, Sabah 2019, Sarawak 2015. Legal effective dates are unverified.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### How many seats could each bloc win?")
        rng = proj[(proj["bloc"] != "Unprojected") & (proj["sim_p90"] > 0)].copy()
        y = alt.Y("bloc:N", sort=rng["bloc"].tolist(), title=None)  # layered charts need an explicit order
        colour = alt.Color("bloc:N", scale=ui.colour_scale(rng["bloc"]), legend=None)
        base = alt.Chart(rng)
        ui.chart(
            (base.mark_rule(strokeWidth=3).encode(x=alt.X("sim_p10:Q", title="Seats"), x2="sim_p90:Q", y=y, color=colour)
            + base.mark_point(filled=True, size=90, opacity=1).encode(
                x="projected_seats:Q", y=y, color=colour,
                tooltip=["bloc", alt.Tooltip("projected_seats", title="Forecast"), alt.Tooltip("sim_p10", title="Low (80%)"),
                         alt.Tooltip("sim_p90", title="High (80%)"),
                         alt.Tooltip("prob_majority_alone:Q", format=".0%", title="Chance of 112 alone")])
            + ui.rule_majority()).properties(height=80 + 26 * len(rng)), width="stretch")
        st.caption("Dot: forecast. Line: 80% of simulated elections. Dashed line: 112-seat majority.")
    with c2:
        st.markdown("##### Forecast vote share against GE15")
        fv = L.forecast_vote_share(rows).rename(columns={"share_pct": "GE16 forecast"})
        g15 = bt[bt["ge"] == 15][["bloc", "share_pct"]].rename(columns={"share_pct": "GE15 actual"})
        cmp = fv.merge(g15, on="bloc", how="outer").fillna(0.0).sort_values("GE15 actual", ascending=False).head(8)
        long = cmp.melt("bloc", var_name="series", value_name="share")
        ui.chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("share:Q", title="Share of valid votes (%)"), y=alt.Y("bloc:N", sort=cmp["bloc"].tolist(), title=None),
            yOffset=alt.YOffset("series:N", sort=["GE15 actual", "GE16 forecast"]),
            color=alt.Color("series:N", scale=alt.Scale(domain=["GE15 actual", "GE16 forecast"], range=["#8c8c8c", "#257de0"]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["bloc", "series", alt.Tooltip("share:Q", format=".1f")]), width="stretch")
        st.caption("Forecast vote share weights each seat by its GE15 valid votes.")

    st.markdown("##### How much does the forecast depend on the model?")
    pa = R["projections_all_models"].rename(columns={"projected_seats": "seats"})
    ui.chart(ui.stacked(pa, "seats", "Forecast seats", y="model_label", height=200), width="stretch")
    st.caption("The same data under each tested model. The spread is part of the uncertainty. See Model Performance.")
    with st.expander("Forecast table and how the ranges are calculated"):
        ui.table(proj.rename(columns={"projected_seats": "Forecast", "ge15_seats": "GE15", "change": "Change",
                                          "sim_p10": "Low (80%)", "sim_median": "Median", "sim_p90": "High (80%)",
                                          "prob_majority_alone": "Chance of majority alone", "bloc": "Bloc"}),
                     hide_index=True, width="stretch",
                     column_config={"Chance of majority alone": st.column_config.NumberColumn(format="percent")})
        sc = meta["scales"]
        st.caption(f"{meta['n_sims']:,} simulated elections, with errors taken from the backtests "
                   f"({meta['uncertainty_source']}): a heavy-tailed shift shared by all of a bloc's seats (scale {sc['sigma_bloc']:.1f} pp, "
                   f"from only {sc['n_bloc_shifts']} cases) plus seat-level noise.")

# =============================================================================== government formation
with t_gov:
    st.markdown("##### Could these blocs reach a majority together?")
    st.caption("Pick any combination. This is arithmetic on the simulated elections. It does not say whether the blocs "
               "would agree to govern together, and it is not a prediction of who will.")
    split = st.toggle("Count BERSATU's and PAS's seats in PN separately", value=True,
                      help="Seats are split by which PN party stood there at GE15.")
    if split:
        draws, pts = R["government_draws"], L.government_point(rows)
        pool = ["PH", "PN: PAS and others", "PN: BERSATU", "BN", "GPS", "GRS", "WARISAN", "KDM", "PBM"]
    else:
        draws, pts = R["seat_draws"], point
        pool = ["PH", "PN", "BN", "GPS", "GRS", "WARISAN", "KDM", "PBM"]
    members = st.multiselect("Blocs", pool, default=[b for b in C.GOVERNMENT_2022 if b in pool],
                             key=f"gov_{'split' if split else 'joint'}")
    st.caption("Starts with the blocs in the federal government formed in November 2022.")
    if members:
        cc = L.coalition_chance(draws, members, pts)
        a, b, c = st.columns(3)
        a.metric("Forecast seats", cc["point"], f"{cc['point'] - C.MAJORITY:+d} against {C.MAJORITY}", delta_color="off",
                 delta_arrow="off")
        b.metric("80% range", f"{cc['p10']}–{cc['p90']}")
        c.metric("Chance of a majority", f"{cc['prob_majority']:.0%}", help="Share of simulated elections with at least 112 seats.")
        hd = cc["total"].value_counts().rename_axis("seats").rename("n").reset_index()
        hd["share"] = hd["n"] / hd["n"].sum()
        hd["outcome"] = (hd["seats"] >= C.MAJORITY).map({True: "Majority", False: "No majority"})
        ui.chart(alt.Chart(hd).mark_bar().encode(
            x=alt.X("seats:Q", title="Seats won together", bin=alt.Bin(step=4)),
            y=alt.Y("sum(share):Q", title="Share of simulations", axis=alt.Axis(format="%")),
            color=alt.Color("outcome:N", scale=alt.Scale(domain=["Majority", "No majority"], range=["#257de0", "#8c8c8c"]),
                            title=None),
            tooltip=[alt.Tooltip("sum(share):Q", format=".1%", title="Share of simulations")]).properties(height=240)
            + ui.rule_majority(), width="stretch")
    else:
        st.info("Select at least one bloc.")
    st.markdown("##### Smallest combinations that reach 112 in the forecast")
    mm = L.minimal_majorities(draws, pool[:7] if split else pool[:6], pts)
    ui.table(mm.rename(columns={"combination": "Combination", "forecast_seats": "Forecast seats", "low_80": "Low (80%)",
                                    "high_80": "High (80%)", "prob_majority": "Chance of majority"}),
                 hide_index=True, width="stretch",
                 column_config={"Chance of majority": st.column_config.NumberColumn(format="percent")})
    st.caption("Up to four blocs, none of which can be dropped. Includes combinations that may be politically impossible. "
               "The chances are only as good as the simulations, which assume each bloc's error is independent.")

# =============================================================================== competitive seats
with t_close:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### How secure are each bloc's seats?")
        risk = L.seats_at_risk(seats)
        lr = risk.melt("bloc", ["likely", "lean", "toss_up"], var_name="status", value_name="seats")
        lr["status"] = lr["status"].str.replace("_", "-")
        lr["rank"] = lr["status"].map({"likely": 0, "lean": 1, "toss-up": 2})
        ui.chart(alt.Chart(lr[lr["seats"] > 0]).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("seats:Q", title="Seats held at GE15"), y=alt.Y("bloc:N", sort=risk["bloc"].tolist(), title=None),
            color=alt.Color("status:N", scale=alt.Scale(domain=["likely", "lean", "toss-up"],
                                                         range=["#257de0", "#6fa8dc", "#b5b5b5"]), title="Forecast"),
            order="rank:Q", tooltip=["bloc", "status", "seats"]).properties(height=300), width="stretch")
    with c2:
        st.markdown("##### Have seats become closer?")
        cp = L.competitiveness().query("state == 'Malaysia'").assign(election=lambda d: "GE" + d["ge"].astype(str))
        ui.chart(alt.Chart(cp).mark_bar(cornerRadiusEnd=4, size=44, color="#257de0").encode(
            x=alt.X("election:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("minority_winners:Q", title="Seats won with under 50% of votes"),
            tooltip=["election", "minority_winners", "close_seats", alt.Tooltip("median_margin_pp:Q", format=".1f")])
            .properties(height=300), width="stretch")
        st.caption("From GE14, far more seats were won without a majority of votes as contests became three-cornered. "
                   "GE12 excludes 8 walkovers.")
    st.markdown("##### The least secure seats")
    c1, c2 = st.columns(2)
    f_state = c1.multiselect("States", sorted(seats["state"].unique()), placeholder="All states")
    f_bloc = c2.multiselect("Held by", sorted(seats["ge15_winner"].unique()), placeholder="All blocs")
    d = seats.copy()
    if f_state:
        d = d[d["state"].isin(f_state)]
    if f_bloc:
        d = d[d["ge15_winner"].isin(f_bloc)]
    d = d.sort_values("prob_of_point_winner")[["seat", "state", "ge15_winner", "ge15_margin", "winner", "runner_up", "margin",
                                                "prob_of_point_winner", "confidence", "flags"]]
    d = d.rename(columns={"seat": "Constituency", "state": "State", "ge15_winner": "GE15 winner", "ge15_margin": "GE15 margin (pp)",
                          "winner": "GE16 forecast", "runner_up": "Second place", "margin": "Forecast margin (pp)",
                          "prob_of_point_winner": "Chance", "confidence": "Status", "flags": "Data notes"})
    ui.table(d, hide_index=True, width="stretch", height=420,
                 column_config={"Chance": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "GE15 margin (pp)": st.column_config.NumberColumn(format="%.1f"),
                                "Forecast margin (pp)": st.column_config.NumberColumn(format="%.1f")})
    st.download_button("Download (CSV)", d.to_csv(index=False).encode("utf-8-sig"), "ge16_seat_forecast.csv", "text/csv")

# =============================================================================== states
with t_state:
    st.markdown("##### Seats by state: GE15 result")
    s15 = ui.seat_bloc(15)
    s15 = s15[s15["won"]].groupby(["state", "bloc"]).size().rename("seats").reset_index()
    rank = {s: i for i, s in enumerate(R["state_summary"]["state"])}
    s15 = s15.sort_values("state", key=lambda s: s.map(rank))
    ui.chart(ui.stacked(s15, "seats", "Seats", y="state", height=430), width="stretch")
    st.markdown("##### All 13 states and 3 Federal Territories")
    ss = R["state_summary"].drop(columns=["ge15_leading_bloc", "region"]).rename(columns={
        "state": "State", "seats": "Seats", "ge15_seats_won": "GE15 result", "forecast_leading_bloc": "Forecast leader",
        "prob_most_seats": "Chance of most seats", "close_seats_ge15": "Close at GE15 (<5 pp)", "toss_up_seats": "Toss-ups",
        "ge15_turnout_pct": "GE15 turnout (%)", "boundary_status": "Boundary history",
        "limited_history_seats": "Seats with limited history"})
    ui.table(ss, hide_index=True, width="stretch", height=600,
                 column_config={"Chance of most seats": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "GE15 turnout (%)": st.column_config.NumberColumn(format="%.1f")})
    st.download_button("Download (CSV)", ss.to_csv(index=False).encode("utf-8-sig"), "ge16_states.csv", "text/csv")
    st.caption("Chance of most seats: share of simulated elections in which the forecast leader wins more seats in the state "
               "than any other bloc. Blank where the forecast is a tie. Open State Analysis for detail.")

# =============================================================================== history
with t_hist:
    pt = L.party_trend()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Vote share by party")
        ui.chart(ui.party_lines(pt, "share_pct", "Share of valid votes (%)"), width="stretch")
    with c2:
        st.markdown("##### Seats by party")
        ui.chart(ui.party_lines(pt, "seats", "Seats won"), width="stretch")
    st.caption("Parties, not coalitions: a party keeps its identity between elections while coalitions change. Eight major "
               "parties are drawn. Vote share also moves when a party contests more or fewer seats.")
    b2 = bt.assign(election="GE" + bt["ge"].astype(str))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Seats by bloc, as each stood at the time")
        ui.chart(ui.stacked(b2, "seats", "Seats", keep=9), width="stretch")
    with c2:
        st.markdown("##### Turnout")
        tt = L.turnout_trend().query("state == 'Malaysia'").assign(election=lambda d: "GE" + d["ge"].astype(str))
        ui.chart(alt.Chart(tt).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2, color="#257de0").encode(
            x=alt.X("election:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("turnout:Q", title="Turnout (%)", scale=alt.Scale(domain=[60, 90])),
            tooltip=["election", alt.Tooltip("turnout:Q", format=".1f"), alt.Tooltip("roll:Q", format=",", title="Registered voters")])
            .properties(height=190), width="stretch")
    st.caption("PR (GE12–13), PH (GE14–15), GS and PN are different coalitions with overlapping members, not one series. "
               "Turnout counts all ballots, postal included, over the full roll; GE12 excludes 8 walkovers.")
