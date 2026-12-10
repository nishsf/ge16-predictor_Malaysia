import altair as alt
import pandas as pd
import streamlit as st

from demo.src import blocs, config as C, loader, local as X, scenario as S, ui, uncertainty as U

ui.page_header("Parliamentary Constituency Explorer",
               "A full profile of one seat: history, GE16 experimental forecast, what would change it, and why.")
R = ui.results()
hist = ui.history_panel()

# ---------------------------------------------------------------- selection (shareable as ?seat=P.140)
g15 = hist[hist["ge"] == 15].sort_values("code")
asked = g15[g15["code"] == st.query_params.get("seat", "")]
c1, c2 = st.columns([1, 2])
states = sorted(g15["state"].unique())
state = c1.selectbox("State", states, index=states.index(asked["state"].iloc[0] if len(asked) else "Johor"))
opts = g15[g15["state"] == state]["seat"].tolist()
label = c2.selectbox("Constituency", opts, index=opts.index(asked["seat"].iloc[0]) if len(asked) and asked["seat"].iloc[0] in opts else 0)
code = label[:5]
st.query_params["seat"] = code

h = hist[hist["code"] == code].sort_values("ge")
h = h.assign(election="GE" + h["ge"].astype(str))
fs = R["forecast_seats"].set_index("code").loc[code]
fr = R["forecast_rows"]
fr = fr[fr["code"] == code].sort_values("pred_share", ascending=False)
sm = R["seat_models"]
sm = sm[sm["code"] == code]
tt = loader.seat_total_turnout()
tt = tt[tt["code"] == code].set_index("ge") if len(tt) else pd.DataFrame(columns=["turnout_total", "roll"])
agree = int((sm["winner"] == fs["winner"]).sum())
duns = X.dun_areas()
duns = duns[duns["code"] == code]

k = st.columns(5)
k[0].metric("GE15 winner", fs["ge15_winner"], f"by {fs['ge15_margin']:.1f} pp", delta_color="off", delta_arrow="off")
k[1].metric("GE16 forecast", fs["winner"], f"by {fs['margin']:.1f} pp", delta_color="off", delta_arrow="off")
k[2].metric("Chance", f"{fs['prob_of_point_winner']:.0%}", fs["confidence"], delta_color="off", delta_arrow="off",
            help="Share of simulated elections this bloc wins. Roughly calibrated only.")
k[3].metric("Models agreeing", f"{agree} of {len(sm)}", help="How many of the tested models forecast the same winner.")
if 15 in tt.index:
    k[4].metric("GE15 turnout", f"{tt.loc[15, 'turnout_total']:.1f}%", f"{int(tt.loc[15, 'roll']):,} voters", delta_color="off",
                delta_arrow="off")
if fs["flags"]:
    st.warning("**Data notes:** " + fs["flags"])

t_fore, t_why, t_what, t_hist, t_local, t_socio, t_data = st.tabs(
    ["Forecast", "Why this forecast", "What if", "Election history", "Inside the seat", "Socioeconomic", "Data quality"])

# =============================================================================== forecast
with t_fore:
    sc = R["forecast_meta"]["scales"]
    f = fr[["bloc", "parties", "lin_share", "pred_share", "win_prob"]].copy()
    half = U.half_width(f["pred_share"], sc)
    f["low"], f["high"] = (f["pred_share"] - half).clip(lower=0), (f["pred_share"] + half).clip(upper=100)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        y = alt.Y("bloc:N", sort=f["bloc"].tolist(), title=None)
        colour = alt.Color("bloc:N", scale=ui.colour_scale(f["bloc"]), legend=None)
        b = alt.Chart(f)
        ui.chart(
            (b.mark_rule(strokeWidth=3, opacity=0.6).encode(x=alt.X("low:Q", title="Vote share (%)"), x2="high:Q", y=y, color=colour)
             + b.mark_point(filled=True, size=110, opacity=1).encode(
                x="pred_share:Q", y=y, color=colour,
                tooltip=["bloc", "parties", alt.Tooltip("lin_share:Q", format=".1f", title="GE15 share"),
                         alt.Tooltip("pred_share:Q", format=".1f", title="GE16 forecast"),
                         alt.Tooltip("win_prob:Q", format=".0%", title="Chance")])).properties(height=80 + 34 * len(f)),
            width="stretch")
        st.caption(f"Dot: forecast. Line: 80% range (±{half.min():.0f}–{half.max():.0f} pp), wide because past elections saw "
                   "large realignments.")
    with c2:
        ui.table(f[["bloc", "parties", "lin_share", "pred_share", "win_prob"]].rename(columns={
            "bloc": "Bloc", "parties": "Party here", "lin_share": "GE15 (%)", "pred_share": "Forecast (%)", "win_prob": "Chance"}),
            hide_index=True, width="stretch",
            column_config={"Chance": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)}
            | {c: st.column_config.NumberColumn(format="%.1f") for c in ["GE15 (%)", "Forecast (%)"]})
        st.caption(f"Forecast turnout: {fs['pred_turnout']:.1f}% of in-person voters.")
    if "PN" in set(f["bloc"]):
        ui.unsettled_notice()

# =============================================================================== why
with t_why:
    ru = fs["runner_up"]
    st.markdown(f"**{fs['winner']} is forecast to win because it won the most votes here at GE15.** In backtests nothing beat "
                "carrying the last result forward, so that is what the forecast does. It does not explain *why* people voted "
                "as they did.")
    if pd.notna(ru):
        st.markdown(f"**What would overturn it:** {ru} needs a swing of **{fs['margin'] / 2:.1f} points** from {fs['winner']} "
                    f"(half the {fs['margin']:.1f}-point margin).")
    held = h[h["has_vote_data"]]
    ent = []
    ent.append(("Margin", f"{fs['margin']:.1f} pp", "Under 5 pp is close" if fs["margin"] < 5 else "Not close at GE15"))
    ent.append(("Typical error", f"±{float(U.seat_sigma([fs['winner_share']], sc)[0]):.0f} pp",
                "How far off seat forecasts were in backtests, for a share this size"))
    ent.append(("Contest", f"{len(fr)} blocs", "More blocs mean a seat can be won with a smaller share"))
    ent.append(("Past winners", " → ".join(f"{r.winner_bloc}" for r in held.itertuples()), "GE12 to GE15, where a vote was held"))
    ent.append(("Other models", f"{agree} of {len(sm)} agree", "Disagreement is a warning sign" if agree < len(sm) else "All agree"))
    ui.table(pd.DataFrame(ent, columns=["Factor", "Here", "How to read it"]), hide_index=True, width="stretch")
    st.markdown("##### What each model says")
    ui.table(sm[["model_label", "winner", "winner_share", "runner_up", "margin"]].rename(columns={
        "model_label": "Model", "winner": "Winner", "winner_share": "Share (%)", "runner_up": "Second", "margin": "Margin (pp)"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["Share (%)", "Margin (pp)"]})
    st.caption("The first model is the one used." if R["selected_model"] == "persistence" else
               "Model used: " + R["forecast_meta"]["model_label"])

# =============================================================================== what if
with t_what:
    st.caption("Your assumptions, for this seat only. The other blocs absorb each change. Not a forecast.")
    main = fr.head(4)["bloc"].tolist()
    cols = st.columns(len(main) + 1)
    swing = {}
    for col, b_ in zip(cols, main):
        x = col.slider(f"{b_} (pp)", -20.0, 20.0, 0.0, 0.5, key=f"wi_{code}_{b_}")
        if x:
            swing[b_] = x
    dt = cols[-1].slider("Turnout (pp)", -20.0, 20.0, 0.0, 0.5, key=f"wi_{code}_t",
                         help="Changes the number of votes. Extra voters split like existing ones.")
    t15 = loader.seat_turnout()
    t15 = t15[(t15["ge"] == 15) & (t15["code"] == code)].iloc[0]
    valid = float(loader.load_seats(15).set_index("code").loc[code, "total_valid_votes"])
    base = fr[["code", "seat", "state", "bloc", "pred_share"]].assign(
        base_turnout=t15["turnout_inperson"], base_valid_votes=valid, base_inperson_votes=float(t15["valid_inperson"]))
    d = S.apply_scenario(base, "pred_share", national_swing=swing, turnout_delta_pp=dt)
    seat, _ = S.scenario_seats(d, "pred_share")
    s0 = seat.iloc[0]
    a, b, c = st.columns(3)
    a.metric("Winner", s0["scn_winner"], "changes hands" if s0["flipped"] else "same as forecast", delta_color="off", delta_arrow="off")
    b.metric("Margin", f"{s0['scn_margin']:.1f} pp", f"about {s0['scn_margin'] / 100 * d['scn_votes'].sum():,.0f} votes",
             delta_color="off", delta_arrow="off")
    c.metric("Votes cast", f"{d['scn_votes'].sum():,.0f}", f"{d['scn_votes'].sum() - valid:+,.0f} against GE15", delta_color="off",
             delta_arrow="off")
    long = d.melt(id_vars="bloc", value_vars=["pred_share", "scn_share"], var_name="series", value_name="share")
    long["series"] = long["series"].map({"pred_share": "Forecast", "scn_share": "Scenario"})
    ui.chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("share:Q", title="Vote share (%)"), y=alt.Y("bloc:N", sort=fr["bloc"].tolist(), title=None),
        yOffset=alt.YOffset("series:N", sort=["Forecast", "Scenario"]),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Forecast", "Scenario"], range=["#8c8c8c", "#257de0"]), title=None),
        tooltip=["bloc", "series", alt.Tooltip("share:Q", format=".1f")]).properties(height=60 + 40 * len(fr)), width="stretch")

# =============================================================================== history
with t_hist:
    if h["seat"].nunique() > 1:
        st.info("This code was renamed: " + " → ".join(f"{r.seat[6:]} (GE{r.ge})" for r in h.drop_duplicates("seat").itertuples())
                + ". The same code does not by itself mean the same boundaries.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Vote share by bloc")
        rows = []
        for g in C.ELECTIONS:
            r = ui.seat_bloc(g)
            rows.append(r[(r["code"] == code) & r["has_vote_data"]][["bloc", "share", "votes"]].assign(election=f"GE{g}"))
        ui.chart(ui.stacked(pd.concat(rows), "share", "Vote share (%)"), width="stretch")
    with c2:
        st.markdown("##### Winning margin")
        m = h[h["has_vote_data"]]
        ui.chart(alt.Chart(m).mark_bar(cornerRadiusEnd=3, size=30).encode(
            x=alt.X("election:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("margin_pct:Q", title="Percentage points"),
            color=alt.Color("winner_bloc:N", scale=ui.colour_scale(m["winner_bloc"]), title="Winner"),
            tooltip=["election", "winner_bloc", "majority", alt.Tooltip("margin_pct:Q", format=".1f")]).properties(height=190),
            width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Earlier vote of today's blocs")
        lin = pd.concat([ui.lineage(15, g).assign(election=f"GE{g}") for g in C.ELECTIONS])
        lin = lin[(lin["code"] == code) & lin["bloc"].isin(fr["bloc"]) & lin["lin_share"].notna() & lin["lin_contested"]]
        ui.chart(alt.Chart(lin).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
            x=alt.X("election:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("lin_share:Q", title="Vote share (%)"),
            color=alt.Color("bloc:N", scale=ui.colour_scale(lin["bloc"]), title="GE15 bloc"),
            tooltip=["election", "bloc", alt.Tooltip("lin_share:Q", format=".1f")]).properties(height=200), width="stretch")
        st.caption("Votes won by the parties that made up each GE15 bloc, where they stood. Not adjusted for boundary changes.")
    with c2:
        st.markdown("##### Turnout")
        if len(tt):
            t2 = tt[tt["turnout_total"].notna()].reset_index().assign(election=lambda d: "GE" + d["ge"].astype(str))
            ui.chart(alt.Chart(t2).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2, color="#257de0").encode(
                x=alt.X("election:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("turnout_total:Q", title="Turnout (%)", scale=alt.Scale(zero=False)),
                tooltip=["election", alt.Tooltip("turnout_total:Q", format=".1f"), alt.Tooltip("roll:Q", format=",", title="Voters")])
                .properties(height=200), width="stretch")
    st.markdown("##### Candidates")
    for tab, g in zip(st.tabs([f"GE{g}" for g in reversed(C.ELECTIONS)]), reversed(C.ELECTIONS)):
        with tab:
            c = blocs.candidates_with_bloc(g)
            c = c[c["code"] == code].sort_values("candidate_rank")
            if not h[h["ge"] == g]["has_vote_data"].iloc[0]:
                st.info("Walkover: one candidate, no vote held.")
            ui.table(c[["candidate_name", "party", "bloc", "total_votes", "seat_vote_share_pct"]].rename(columns={
                "candidate_name": "Candidate", "party": "Party", "bloc": "Bloc", "total_votes": "Votes", "seat_vote_share_pct": "Share (%)"}),
                hide_index=True, width="stretch", column_config={"Share (%)": st.column_config.NumberColumn(format="%.1f")})
    by = loader.load_headline_ballots()
    if len(by):
        by = by[(by["election"] == "BY-ELECTION") & (by["seat"].str.slice(0, 5) == code) & (by["date"] > "2022-12-31")]
        if len(by):
            st.markdown(f"##### By-election, {by['date'].max():%B %Y} (not used by the forecast)")
            ui.table(by.sort_values("rank")[["name_on_ballot", "party", "coalition", "votes"]].rename(columns={
                "name_on_ballot": "Candidate", "party": "Party", "coalition": "Coalition", "votes": "Votes"}), hide_index=True, width="stretch")

# =============================================================================== inside
with t_local:
    if state in X.FEDERAL_TERRITORIES:
        st.info("Federal Territories have no DUN seats.")
    else:
        st.markdown("##### State seats (DUN) inside this constituency")
        r = X.latest_dun_results(state)
        r = r[r["code"] == code] if len(r) else r
        pv = X.parliament_vote_by_dun(15)
        pv = pv[pv["code"] == code].sort_values("share", ascending=False).drop_duplicates("dun_code").set_index("dun_code")
        if len(r):
            tb = r.assign(p=r["dun_code"].map(pv["bloc"]), ps=r["dun_code"].map(pv["share"]))
            ui.table(tb[["dun_code", "dun_name", "label", "winner_bloc", "margin_pp", "p", "ps"]].rename(columns={
                "dun_code": "Code", "dun_name": "DUN", "label": "Last contest", "winner_bloc": "Won by", "margin_pp": "Margin (pp)",
                "p": "GE15 leader here", "ps": "GE15 share (%)"}), hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["Margin (pp)", "GE15 share (%)"]})
            st.caption("Won by: state election result. GE15 leader here: the bloc with most parliamentary votes cast in that "
                       "area. They are different contests. Margin is blank where a seat was won unopposed.")
            sv = X.state_vote_in_parliament(code)
            if len(sv):
                st.markdown(f"**State election votes across these seats, {sv['label'].iloc[0]}:** "
                            + " · ".join(f"{q.bloc} {q.share:.1f}%" for q in sv.head(5).itertuples()))
    dm = X.dm_results(15, code)
    st.markdown("##### Polling districts at GE15")
    led = dm["leader"].value_counts()
    st.markdown(f"{len(dm)} districts. Led by: " + " · ".join(f"{b_} {n}" for b_, n in led.items())
                + ". See **Polling Districts & Channels** for maps and detail.")

# =============================================================================== socioeconomic
with t_socio:
    from demo.src.research import socio_data as SD

    lt = SD.long_table()
    cur = lt[lt["year"] == lt.groupby("variable")["year"].transform("max")].copy()
    cur["rank"] = cur.groupby("variable")["value"].rank(ascending=False, method="min")
    cur["state_median"] = cur.groupby(["variable", "state"])["value"].transform("median")
    cur["national_median"] = cur.groupby("variable")["value"].transform("median")
    mine = cur[cur["code"] == code].set_index("variable").reindex(SD.SEAT_VARS).reset_index()
    mine["Condition"] = mine["variable"].map(SD.LABEL) + " (" + mine["variable"].map(SD.UNIT) + ")"
    nm = {"year": "Year", "value": "This seat", "state_median": "Typical seat in the state",
          "national_median": "Typical seat nationally", "rank": "Rank of 222 (1 = highest)"}
    ui.table(mine[["Condition", *nm]].rename(columns=nm).round(2), hide_index=True, width="stretch")
    st.caption("Source: Department of Statistics Malaysia, published for parliamentary seats. Survey estimates with no published "
               "margin of error. They describe the place, not how any group votes, and are not used in the forecast.")

# =============================================================================== data
with t_data:
    comp = R["comparability"]
    cc = comp[comp["code"] == code][["transition", "comparability", "min_same_code_area_overlap_pct"]]
    st.markdown("##### Can elections be compared here?")
    ui.table(cc.assign(comparability=cc["comparability"].str.replace("_", " ")).rename(columns={
        "transition": "Between", "comparability": "Boundaries", "min_same_code_area_overlap_pct": "Area in common (%)"}),
        hide_index=True, width="stretch", column_config={"Area in common (%)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Area in common is a screening measure. Votes are never moved by area. "
               "Where the boundary files came from has not been verified. GE16 boundaries are assumed unchanged.")
    st.markdown("##### Coverage")
    ui.table(h[["election", "seat", "candidate_count", "has_vote_data"]].rename(columns={
        "election": "Election", "seat": "Name", "candidate_count": "Candidates", "has_vote_data": "Votes counted"}),
        hide_index=True, width="stretch")
    prof = h[["election", "seat", "winner_bloc", "top_share", "margin_pct", "total_valid_votes"]]
    st.download_button("Download seat history (CSV)", prof.to_csv(index=False).encode("utf-8-sig"), f"{code}_history.csv", "text/csv")
