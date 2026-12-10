import json

import altair as alt
import pandas as pd
import streamlit as st

from demo.src import backtest as B, config as C, features as F, forecast as FC, loader, models as M, scenario as S, ui

ui.page_header("Scenario Simulator",
               "Hypothetical swings and turnout changes applied on top of a baseline. Scenario results are YOUR "
               "assumptions, not model forecasts.")
R = ui.results()

base_choice = st.radio("Baseline", ["GE16 model forecast", "GE15 actual result", "Another model"], horizontal=True)
if R["selected_model"] == "persistence":
    st.caption("The GE16 forecast currently carries GE15 forward, so the two baselines are nearly identical. They differ "
               "only where a party has since dissolved.")
t = loader.seat_turnout()
t15 = t[t["ge"] == 15].set_index("code")
valid15 = loader.load_seats(15).set_index("code")["total_valid_votes"]
if base_choice != "GE15 actual result":
    b = R["forecast_rows"][["code", "seat", "state", "bloc", "pred_share"]].rename(columns={"pred_share": "base_share"})
    if base_choice == "Another model":
        alt_key = st.selectbox("Model", [m for m in B.MODEL_ORDER if m != R["selected_model"]], format_func=lambda m: M.make(m).label)
        f16 = F.transition(F.FUTURE_GE)
        f16["base_share"] = FC.train_final(alt_key).predict(f16).to_numpy()
        b = f16[["code", "seat", "state", "bloc", "base_share"]]
        base_choice = f"GE16, {M.make(alt_key).label}"
    turn = R["forecast_seats"].set_index("code")["pred_turnout"]
    b["base_turnout"] = b["code"].map(turn)
    ratio = b["base_turnout"] / b["code"].map(t15["turnout_inperson"])
    b["base_inperson_votes"] = b["code"].map(t15["valid_inperson"]) * ratio
    b["base_valid_votes"] = b["code"].map(valid15 - t15["valid_inperson"]) + b["base_inperson_votes"]
else:
    b = ui.seat_bloc(15)[["code", "seat", "state", "bloc", "share"]].rename(columns={"share": "base_share"})
    b["base_turnout"] = b["code"].map(t15["turnout_inperson"])
    b["base_inperson_votes"] = b["code"].map(t15["valid_inperson"])
    b["base_valid_votes"] = b["code"].map(valid15)

with st.sidebar:
    st.markdown("#### Scenario assumptions")
    present = [x for x in ui.MAIN_BLOCS if x in set(b["bloc"])]
    nat_swing = {}
    st.caption("National swing (pp): added to the bloc's share in every seat where it stands; the other blocs absorb it")
    for bl in present:
        v = st.slider(bl, -15.0, 15.0, 0.0, 0.5, key=f"sw_{bl}")
        if v:
            nat_swing[bl] = v
    st.markdown("---")
    st.caption("Additional state-specific swing")
    s_state = st.selectbox("State", ["(none)"] + sorted(b["state"].unique()))
    state_swing = {}
    if s_state != "(none)":
        s_bloc = st.selectbox("Bloc", [x for x in present if x in set(b[b["state"] == s_state]["bloc"])])
        s_pp = st.slider("State swing (pp)", -15.0, 15.0, 0.0, 0.5)
        if s_pp:
            state_swing[(s_state, s_bloc)] = s_pp
    st.markdown("---")
    st.caption("Swing in a single seat")
    names = ui.labels_for(sorted(b["code"].unique()))
    s_code = st.selectbox("Constituency", ["(none)", *names], format_func=lambda c: names.get(c, c))
    seat_swing = {}
    if s_code != "(none)":
        sb = st.selectbox("Bloc in that seat", b[b["code"] == s_code]["bloc"])
        sv = st.slider("Seat swing (pp)", -30.0, 30.0, 0.0, 0.5)
        if sv:
            seat_swing[(s_code, sb)] = sv
    st.markdown("---")
    t_delta = st.slider("Turnout change (pp, all seats)", -15.0, 15.0, 0.0, 0.5)
    mix = None
    if t_delta:
        mode = st.radio("Who are the extra / lost voters?", ["Same mix as existing voters", "Custom mix"])
        if mode == "Custom mix":
            st.caption("Relative weights of the marginal voters (re-scaled among blocs standing in each seat)")
            mix = {bl: st.slider(f"{bl} weight", 0, 100, 20, 5, key=f"mix_{bl}") for bl in present}

d = S.apply_scenario(b, "base_share", national_swing=nat_swing, state_swing=state_swing, seat_swing=seat_swing,
                     turnout_delta_pp=t_delta, turnout_mix=mix)
seats, totals = S.scenario_seats(d, "base_share")

assume = []
assume += [f"{k} {v:+.1f} pp nationally" for k, v in nat_swing.items()]
assume += [f"{bl} {v:+.1f} pp in {s}" for (s, bl), v in state_swing.items()]
assume += [f"{bl} {v:+.1f} pp in {names[c]}" for (c, bl), v in seat_swing.items()]
if t_delta:
    assume.append(f"turnout {t_delta:+.1f} pp ({'custom voter mix' if mix else 'same mix'})")
st.markdown("**Scenario assumptions:** " + ("; ".join(assume) if assume else "none (scenario = baseline)") +
            f" · **Baseline:** {base_choice}")

c1, c2 = st.columns([1.2, 1])
with c1:
    long = totals.melt(id_vars="bloc", value_vars=["baseline_seats", "scenario_seats"], var_name="series", value_name="seats")
    long["series"] = long["series"].map({"baseline_seats": "Baseline", "scenario_seats": "Scenario"})
    long = long[long["seats"] > 0]
    ch = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("seats:Q", title="Seats"), y=alt.Y("bloc:N", sort="-x", title=None), yOffset="series:N",
        color=alt.Color("bloc:N", scale=ui.colour_scale(long["bloc"]), legend=None),
        opacity=alt.Opacity("series:N", scale=alt.Scale(domain=["Baseline", "Scenario"], range=[0.45, 1]),
                            legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["bloc", "series", "seats"])
    ui.chart(ch + ui.rule_majority(), width="stretch")
with c2:
    ui.table(totals.rename(columns={"bloc": "Bloc", "baseline_seats": "Baseline", "scenario_seats": "Scenario",
                                        "change": "Change"}), hide_index=True, width="stretch")
    st.metric("Seats changing hands vs baseline", int(seats["flipped"].sum()))
    lead = totals.iloc[0]
    gap = C.MAJORITY - int(lead["scenario_seats"])
    st.metric(f"Largest bloc: {lead['bloc']}", f"{int(lead['scenario_seats'])} seats",
              f"{gap} short of {C.MAJORITY}" if gap > 0 else f"majority of {C.MAJORITY} reached", delta_color="off",
              delta_arrow="off")
    st.caption(f"Total seats {int(totals['scenario_seats'].sum())} of 222. Majority: {C.MAJORITY}.")

st.markdown("##### Scenario map")
v = seats.set_index("code").assign(colour=lambda x: x["scn_winner"].map(C.bloc_colour),
                                   flipped_from=lambda x: x["base_winner"].where(x["flipped"], "—"))
ui.choropleth(16, v, tooltip_cols=("scn_winner", "scn_margin", "flipped_from"))
ui.legend(list(v["scn_winner"].value_counts().index))

st.markdown("##### Seats that change hands")
fl = seats[seats["flipped"]][["code", "seat", "state", "base_winner", "base_margin", "scn_winner", "scn_margin"]]
ui.table(fl, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["base_margin", "scn_margin"]})
st.markdown("##### How sensitive is each bloc?")
sens = S.sensitivity(b, "base_share", present)
ui.chart(alt.Chart(sens).mark_line(strokeWidth=2).encode(
    x=alt.X("swing_pp:Q", title="Change in that bloc's support everywhere (pp)"), y=alt.Y("seats:Q", title="Seats won"),
    color=alt.Color("bloc:N", scale=ui.colour_scale(sens["bloc"]), title="Bloc"), tooltip=["bloc", "swing_pp", "seats"]).properties(height=320),
    width="stretch")
st.caption("One bloc moves at a time; its rivals in each seat absorb the change. A steep line means many of its seats are close.")

record = {"baseline": base_choice, "assumptions": assume or ["none"], "national_swing_pp": nat_swing,
          "state_swing_pp": {f"{s}|{x}": v for (s, x), v in state_swing.items()},
          "seat_swing_pp": {f"{c}|{x}": v for (c, x), v in seat_swing.items()}, "turnout_change_pp": t_delta, "voter_mix": mix,
          "run": R["run_meta"], "seats": dict(zip(totals["bloc"], totals["scenario_seats"].astype(int)))}
c1, c2 = st.columns(2)
c1.download_button("Save this scenario (JSON)", json.dumps(record, indent=2, default=str), "scenario.json", "application/json")
with c2:
    ui.download(d, "scenario_all_seats", "Download scenario shares (CSV)")
st.caption("Income, poverty and similar conditions are not offered as sliders: no tested model shows that changing them would change votes.")
with st.expander("How the scenario is calculated"):
    st.markdown(S.__doc__)
