import altair as alt
import streamlit as st

from demo.src import config as C, ui

ui.page_header("GE16 Forecast: Vote Share & Turnout", "Every forecast with its range and how it was made. Parliamentary seats.")
ui.experimental_notice()
ui.unsettled_notice()
run = ui.research_notice()
blocs, seats, nat, st_tab = (ui.research(n) for n in ("ge16_predictions_blocs", "ge16_predictions_seats", "ge16_national", "ge16_state"))
cov = ui.research("interval_coverage")

t1, t2, t3, t4 = st.tabs(["Vote share", "Turnout", "Every seat", "How each number was made"])
with t1:
    n = nat[nat["vote_share_pct"] >= 0.5]
    ui.chart(alt.Chart(n).mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("vote_share_pct:Q", title="Forecast share of the national vote (%)"), y=alt.Y("bloc:N", sort="-x", title=None),
        color=alt.Color("bloc:N", scale=ui.colour_scale(n["bloc"]), legend=None),
        tooltip=["bloc", alt.Tooltip("vote_share_pct:Q", format=".1f"), "seats"]).properties(height=30 * len(n)), width="stretch")
    st.caption("Seats and votes differ because each seat goes to whoever comes first. Blocs under 0.5% are in the download.")
    ui.download(nat, "ge16_national")
    st.markdown("##### One seat, with ranges")
    names = ui.labels_for(seats["code"])
    code = st.selectbox("Constituency", seats["code"], format_func=names.get)
    d = blocs[blocs["code"] == code].sort_values("pred_share", ascending=False)
    y = alt.Y("bloc:N", sort=d["bloc"].tolist(), title=None)
    colour = alt.Color("bloc:N", scale=ui.colour_scale(d["bloc"]), legend=None)
    ui.chart((alt.Chart(d).mark_rule(strokeWidth=3, opacity=.45).encode(x=alt.X("share_lo80:Q", title="Vote share (%)"), x2="share_hi80", y=y, color=colour)
                     + alt.Chart(d).mark_point(filled=True, size=110, opacity=1).encode(
                         x="pred_share:Q", y=y, color=colour, tooltip=["bloc", "parties", *[alt.Tooltip(f"{c}:Q", format=".1f") for c in ("pred_share", "share_lo80", "share_hi80")]])
                     ).properties(height=45 * len(d) + 40), width="stretch")
    c = cov[(cov["task"] == "vote share") & (cov["stated_level"] == .8)]
    st.markdown("**Dot** = forecast. **Line** = 80% range, from the size of past forecasting errors. How often such ranges were right when "
                "tested: " + ", ".join(f"{r.achieved:.0%} at {r.target}" for r in c.itertuples()) +
                ". **A shock like GE14's would break them.** These are prediction ranges, not a polling margin of error.")
with t2:
    s = seats.copy()
    a, b = st.columns([1.4, 1])
    with a:
        v = s.set_index("code").assign(colour=lambda x: ui.shade(x["pred_turnout"]))
        ui.choropleth(16, v, tooltip_cols=("pred_turnout", "turnout_lo80", "turnout_hi80"))
        st.caption("Darker = higher forecast turnout. All ballots, including postal, as a share of registered voters.")
    with b:
        sx = st_tab.drop_duplicates("state").sort_values("state_turnout_pct", ascending=False)
        ui.table(sx[["state", "state_turnout_pct"]].rename(columns={"state": "State", "state_turnout_pct": "Forecast turnout (%)"}),
                     hide_index=True, width="stretch", column_config={"Forecast turnout (%)": st.column_config.NumberColumn(format="%.1f")})
    c = cov[(cov["task"] == "turnout") & (cov["stated_level"] == .8)]
    st.markdown("80% turnout ranges were right " + ", ".join(f"{r.achieved:.0%} of the time at {r.target}" for r in c.itertuples()) +
                ". A nationwide rise or fall moves every seat together, which past seat errors cannot reveal in advance.")
    tm = ui.research("turnout_metrics_full_roll")
    st.markdown("##### How each turnout model did (average error, pp)")
    ui.table(tm.pivot(index="model_label", columns="target", values="mae_pp").assign(Mean=lambda x: x.mean(axis=1)).sort_values("Mean").round(2),
                 width="stretch")
with t3:
    q = st.multiselect("State", sorted(seats["state"].unique()))
    s = seats[seats["state"].isin(q)] if q else seats
    cols = {"seat": "Seat", "state": "State", "winner": "Forecast winner", "winner_share": "Share %", "runner_up": "Runner-up", "margin": "Margin (pp)",
            "margin_votes_approx": "Margin (votes, rough)", "win_prob": "Chance (simulated)", "classifier_winner": "Classifier's pick",
            "classifier_prob": "Classifier's chance", "pred_turnout": "Turnout %"}
    ui.table(s[list(cols)].rename(columns=cols), hide_index=True, width="stretch", height=480, column_config={
        **{k: st.column_config.NumberColumn(format="%.1f") for k in ("Share %", "Margin (pp)", "Turnout %")},
        **{k: st.column_config.NumberColumn(format="percent") for k in ("Chance (simulated)", "Classifier's chance")}})
    diff = int((seats["winner"] != seats["classifier_winner"]).sum())
    st.caption(f"The main forecast and the winner classifier disagree in {diff} of 222 seats. "
               "The classifier's chances did better in past tests than the simulated ones, but its forecast shifts a lot when its inputs change "
               "(see Model Explainability), so use it as a second opinion.")
    ui.download(seats, "ge16_predictions_seats", "Download all seats (CSV)")
    ui.download(blocs, "ge16_predictions_blocs", "Download every bloc in every seat (CSV)")
with t4:
    r = seats.iloc[0]
    keys = ["share_model_id", "winner_model_id", "turnout_model_id", "engine_version", "code_version", "feature_version", "data_version",
            "boundary_version", "training_period", "predicted_at"]
    ui.table([{"Record": k.replace("_", " "), "Value": str(r[k])} for k in keys], hide_index=True, width="stretch")
    st.caption("These are attached to every row of the downloads. `python -m demo.src.research.run verify` reloads the saved models and checks "
               "that they give the same forecast.")
