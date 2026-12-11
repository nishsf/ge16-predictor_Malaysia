import altair as alt
import pandas as pd
import streamlit as st

from demo.src import config as C, ui
from demo.src.research import disagreement as D

ui.page_header("Model Consensus & Disagreement", "Machine-learning (ML) models lean to PH and swing models lean to PN. This page asks why, and whether either has the evidence.")
ui.research("disagreement/models")  # stops here, with instructions, if the study has not been run
R = {n: ui.research(f"disagreement/{n}") for n in (
    "models", "classifiers", "blocs", "parties", "seats", "states", "flips", "turnout", "ml_drivers", "state_share_test", "state_pull", "swing_makeup", "momentum", "mapping_checks",
    "mapping_continuity", "backtests", "reliability", "family_gap", "bias", "past_conflicts", "independence", "swing_dial", "break_even", "swing_variants", "ml_stability",
    "combinations", "combinations_ge16", "evidence")}
T = D.findings(R)
FAMILY = {"ml": "Machine learning", "reference": "Repeat last result", "swing": "Swing"}
FAM_SCALE = alt.Scale(domain=list(FAMILY.values()), range=[ui.BLUE, ui.GREY, "#f47230"])
RIVALS = alt.Scale(domain=["PH", "PN"], range=[C.bloc_colour("PH"), C.bloc_colour("PN")])
wide = alt.Axis(labelLimit=300)


def show(d, **kw):
    ui.table(d, hide_index=True, width="stretch", **kw)


def read(d):
    """A table of sentences: wraps, where the usual one would cut them off."""
    st.table(d.rename(columns=ui.L.label).set_index(ui.L.label(d.columns[0])))


def yes(d, *cols):
    return d.assign(**{c: d[c].map({True: "Yes", False: "No"}) for c in cols})


m = R["models"].assign(name=lambda d: d["model_label"].str.replace(r" \(.*\)$", "", regex=True), kind=lambda d: d["family"].map(FAMILY))
st.info(T["headline"] + " " + T["shared"], icon="⚖️")
for col, fam in zip(st.columns(3), ("reference", "ml", "swing")):
    x = m[m["family"] == fam]
    span = [f"{x[c].min()}" if x[c].nunique() == 1 else f"{x[c].min()} to {x[c].max()}" for c in ("seats_PH", "seats_PN")]
    n = f"{len(x)} models" if len(x) > 1 else "the published forecast"
    col.metric(f"{FAMILY[fam]} ({n})", f"PH {span[0]}")
    col.markdown(f"**PN {span[1]}** seats")
st.caption("The published forecast is unchanged. This page compares models and does not say which bloc will win.")

tabs = st.tabs(["GE16 compared", "Seats in conflict", "Why they differ", "Past tests", "What if", "Enough evidence?"])

with tabs[0]:
    st.markdown("##### PH and PN seats under each model")
    order = m.sort_values(["family", "lead"], ascending=[True, False])["name"].tolist()
    long = m.melt(["name", "kind", "lead"], ["seats_PH", "seats_PN"], "bloc", "seats").assign(bloc=lambda d: d["bloc"].str[-2:])
    y = alt.Y("name:N", sort=order, title=None, axis=wide)
    ui.chart((alt.Chart(m).mark_rule(strokeWidth=2, color="#bbb").encode(x=alt.X("seats_PH:Q", scale=alt.Scale(zero=False)), x2="seats_PN", y=y)
              + alt.Chart(long).mark_point(filled=True, size=120, opacity=1).encode(
                  x=alt.X("seats:Q", title=f"Seats ({C.MAJORITY} needed for a majority)", scale=alt.Scale(zero=False)), y=y,
                  color=alt.Color("bloc:N", scale=RIVALS, title="Bloc"), shape=alt.Shape("bloc:N", title="Bloc"),
                  tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("kind:N", title="Kind of model"), "bloc", "seats"])
              + ui.rule_majority()).resolve_scale(x="shared").properties(height=390), width="stretch")
    st.markdown("##### Every bloc")
    show(R["blocs"])
    st.caption('"Middle" is the median of that kind of model. It describes the group and is not a forecast.')
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### National vote share (%)")
        show(m[["name", "vote_PH", "vote_PN", "vote_BN"]].rename(columns={"name": "Model"}).round(1))
    with c2:
        st.markdown("##### How sure is each model?")
        sure = pd.DataFrame({"Model": m["name"], **{f"{b} seats, 80% range": m[f"{b}_lo80"].astype(str) + " to " + m[f"{b}_hi80"].astype(str) for b in ("PH", "PN")}})
        for label, c in (("PH ahead of PN", "prob_PH_ahead_of_PN"), ("PN ahead of PH", "prob_PN_ahead_of_PH"), ("No majority", "prob_no_majority")):
            sure[label] = (m[c] * 100).round().astype(int).astype(str) + "%"
        show(sure)
    st.caption("Chances come from each model's own past errors. " + T["calibration"].replace("**", ""))
    with st.expander("Seats by party"):
        show(R["parties"])
        st.caption("Assumes each bloc fields the same party in each seat as at GE15.")
    with st.expander("The separate winner models"):
        show(R["classifiers"][["model_label", "seats_PH", "seats_PN", "seats_BN", "seats_GPS", "seats_other", "lead"]])
        st.caption("These estimate chances of winning directly, and also range widely. The published chance of winning does not set the seat forecast.")
    with st.expander("Turnout"):
        show(R["turnout"][["model_label", "turnout_pct", "error_GE13", "error_GE14", "error_GE15", "ml_vote_lead_pp", "swing_vote_lead_pp"]].rename(columns={
            "turnout_pct": "GE16 turnout (%)", **{f"error_GE{g}": f"GE{g} error (pp)" for g in (13, 14, 15)}, "ml_vote_lead_pp": "PH vote lead, XGBoost (pp)",
            "swing_vote_lead_pp": "PH vote lead, national swing (pp)"}).round(1))
        st.caption("Turnout does not explain the disagreement. No vote model uses forecast turnout, so changing it moves no seats and barely moves the national vote.")

with tabs[1]:
    s = R["seats"]
    k = st.columns(3)
    k[0].metric("Seats in conflict", f"{int(s['conflict'].sum())} of {len(s)}")
    k[1].metric("Strong conflicts", int(s["strong_conflict"].sum()), help="At least 7 of 9 ML models name one bloc, and all 3 swing models name another.")
    k[2].metric("Typical GE15 margin in them", f"{s[s['conflict']]['ge15_margin'].median():.1f} pp", help=f"In the other seats: {s[~s['conflict']]['ge15_margin'].median():.1f} pp")
    st.caption("A conflict is a seat where most ML models and most swing models name different winners, or one kind is split.")
    v = s.set_index("code").assign(colour=lambda d: ui.shade(d["disagreement"]))
    ui.choropleth(15, v, tooltip_cols=("ml_winner", "swing_winner", "ge15_winner", "disagreement"), height=430)
    st.caption("Darker = the two kinds of model give more different chances.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Who wins instead")
        show(R["flips"][["ml_winner", "swing_winner", "seats", "held_by"]])
    with c2:
        st.markdown("##### By state (average seats)")
        show(R["states"][["state", "seats", "conflicts", "ml_PH", "swing_PH", "ml_PN", "swing_PN"]].round(1))
    st.markdown("##### Seat by seat")
    a, b = st.columns(2)
    state = a.selectbox("State", ["All states"] + sorted(s["state"].unique()))
    which = b.radio("Show", ["In conflict", "Strong conflicts", "All seats"], horizontal=True)
    x = s[(s["state"] == state) | (state == "All states")]
    x = x[x["strong_conflict"]] if which == "Strong conflicts" else x[x["conflict"]] if which == "In conflict" else x
    cols = ["seat", "state", "ge15_winner", "ge15_margin", "ml_winner", "swing_winner", "disagreement", "ml_agreeing", "swing_agreeing", "ml_share_PH", "swing_share_PH", "gap_share_PH",
            "ml_share_PN", "swing_share_PN", "gap_share_PN", "ml_prob_PH", "swing_prob_PH", "ml_prob_PN", "swing_prob_PN"]
    show(x[cols].round(2), column_config={c: st.column_config.NumberColumn(format="%.1f") for c in cols if "share" in c or c in ("disagreement", "ge15_margin")}
         | {c: st.column_config.NumberColumn(format="percent") for c in cols if "prob" in c})
    ui.download(s, "model_disagreement_by_seat", "Download all 222 seats (CSV)")
    st.markdown("##### One seat, every model")
    names = s.set_index("code")["seat"].to_dict()
    code = st.selectbox("Constituency", list(names), format_func=names.get)
    rows = ui.research("disagreement/model_seat_blocs")
    one = rows[rows["code"] == code].assign(name=lambda d: d["model"].map(m.set_index("model")["name"]))
    big = one.groupby("bloc")["pred_share"].max().nlargest(4).index
    one = one[one["bloc"].isin(big)]
    ui.chart(alt.Chart(one).mark_point(filled=True, size=90, opacity=1).encode(
        x=alt.X("pred_share:Q", title="Forecast share (%)"), y=alt.Y("name:N", sort=order, title=None, axis=wide), color=alt.Color("bloc:N", scale=ui.colour_scale(one["bloc"]), title="Bloc"),
        tooltip=[alt.Tooltip("name:N", title="Model"), "bloc", alt.Tooltip("pred_share:Q", format=".1f"), alt.Tooltip("win_prob:Q", format=".0%")]).properties(height=350), width="stretch")

with tabs[2]:
    st.markdown("#### Why ML leans to PH")
    st.markdown(T["ml"])
    q = R["ml_drivers"].query("feature == 'lin_state_share'")
    d = pd.concat([q.assign(how="As used", seats=q["lead_as_used"]), q.assign(how="Without statewide share", seats=q["lead"])])
    d["name"] = d["model_label"].str.replace(r" \(ML\)$|, seats within states \(ML\)$", "", regex=True)
    y = alt.Y("name:N", sort=alt.EncodingSortField("lead_as_used", order="descending"), title=None, axis=wide)
    base = int(m.set_index("model").loc["persistence", "lead"])
    ui.chart((alt.Chart(q.assign(name=d["name"].iloc[:len(q)].to_numpy())).mark_rule(strokeWidth=2, color="#bbb").encode(x="lead_as_used:Q", x2="lead", y=y)
              + alt.Chart(d).mark_point(filled=True, size=110, opacity=1).encode(
                  x=alt.X("seats:Q", title="PH lead over PN (seats). Dashed line: GE15"), y=y, color=alt.Color("how:N", title=None, scale=alt.Scale(domain=["As used", "Without statewide share"], range=[ui.BLUE, ui.GREY])),
                  tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("how:N", title="Version"), alt.Tooltip("seats:Q", title="PH lead")])
              + alt.Chart(pd.DataFrame({"x": [base]})).mark_rule(strokeDash=[4, 3], color="#666").encode(x="x:Q")).properties(height=280), width="stretch")
    st.markdown(T["ml_test"])
    dr = R["ml_drivers"]
    with st.expander("Taking out every other input"):
        show(dr.groupby("feature").agg(models=("model", "size"), least=("lead_change", "min"), most=("lead_change", "max"), middle=("lead_change", "median")).reset_index().sort_values("middle")
             .rename(columns={"least": "Biggest fall in PH lead", "most": "Biggest rise", "middle": "Middle"}))
    st.divider()
    st.markdown("#### Why swing leans to PN")
    st.markdown(T["swing"])
    st.markdown(T["swing_makeup"])
    show(R["swing_makeup"].rename(columns={"parties_ge14": "Its parties standing at GE14", "share_ge14": "GE14 (%)", "share_ge15": "GE15 (%)"}).round(1))
    st.markdown(T["swing_test"])
    show(yes(R["momentum"], "same_direction").round(2))
    st.caption("Main blocs only, average over the seats where a fair comparison is possible.")
    st.divider()
    st.markdown("#### Is it a mapping error?")
    st.markdown("**No error was found that explains the disagreement.** Every model uses the same rules for following parties between coalitions. But coalitions changed before every election, "
                "and the swing models depend most on that history.")
    read(R["mapping_checks"])
    show(R["mapping_continuity"].rename(columns={"votes_same_party_same_seat_pct": "Votes for a party that stood there before (%)", "parties_renamed_or_moved": "Parties in a new bloc",
                                                  "votes_of_those_parties_pct": "Their votes (%)", "seats_where_old_rivals_are_added": "Seats adding up old rivals"}).round(1))

with tabs[3]:
    for k in ("past", "past_conflicts", "bias"):
        st.markdown(T[k])
    bt = R["backtests"].assign(kind=lambda d: d["family"].map(FAMILY), name=lambda d: d["model_label"].str.replace(r" \(.*\)$", "", regex=True))
    measure = st.radio("Measure", ["Seats called correctly", "Average share error (pp)", "Log loss of the chances"], horizontal=True)
    col, fmt = {"Seats called correctly": ("winner_accuracy", "%"), "Average share error (pp)": ("share_mae_pp", ".1f"), "Log loss of the chances": ("log_loss", ".2f")}[measure]
    ui.chart(alt.Chart(bt.dropna(subset=[col])).mark_point(filled=True, size=100, opacity=1).encode(
        x=alt.X(f"{col}:Q", title=measure + ("" if col == "winner_accuracy" else " (lower is better)"), scale=alt.Scale(zero=False), axis=alt.Axis(format=fmt)), y=alt.Y("name:N", sort=order, title=None, axis=wide),
        color=alt.Color("kind:N", scale=FAM_SCALE, title=None, legend=alt.Legend(orient="bottom")), tooltip=["target", alt.Tooltip("name:N", title="Model"), alt.Tooltip(f"{col}:Q", format=".3f")]).properties(width=230, height=300)
        .facet(alt.Facet("target:N", title=None), columns=3))
    st.caption("Each model learned only from elections before the one tested. Log loss starts at GE14, because chances need one earlier test.")
    st.markdown("##### The gap between the main blocs: forecast against real")
    lead = bt.groupby(["target", "rivals", "kind"], sort=False).agg(lo=("predicted_lead", "min"), hi=("predicted_lead", "max"), actual_lead=("actual_lead", "first")).reset_index()
    show(lead.assign(f=[f"{a}" if a == b else f"{a} to {b}" for a, b in zip(lead["lo"], lead["hi"])])[["target", "rivals", "kind", "f", "actual_lead"]].rename(columns={"rivals": "Lead (seats)", "kind": "Kind of model", "f": "Forecast"}))
    st.markdown("##### When they disagreed before, who was right?")
    show(R["past_conflicts"])
    st.markdown("##### Is either kind clearly better?")
    g = R["family_gap"].query("target == 'All three'")
    show(yes(g, "clearly_different")[["measure", "comparison", "gap", "lo95", "hi95", "clearly_different"]].rename(columns={"measure": "Measure", "comparison": "Comparison", "gap": "Difference", "clearly_different": "Clear difference"}).round(1))
    st.caption("95% ranges from resampling states. With three elections, they understate the real uncertainty. For share error, below 0 means the first one is better.")
    st.markdown("##### Were the chances honest?")
    rel = R["reliability"].assign(kind=lambda d: d["family"].map(FAMILY))
    ui.chart((alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 3], color="#888").encode(x="x:Q", y="y:Q")
              + alt.Chart(rel).mark_line(point=alt.OverlayMarkDef(size=70, filled=True)).encode(
                  x=alt.X("mean_prob:Q", title="Forecast chance", axis=alt.Axis(format="%")), y=alt.Y("observed_rate:Q", title="Won in fact", axis=alt.Axis(format="%")), color=alt.Color("kind:N", scale=FAM_SCALE, title=None),
                  tooltip=[alt.Tooltip("kind:N", title="Kind of model"), alt.Tooltip("mean_prob:Q", format=".0%"), alt.Tooltip("observed_rate:Q", format=".0%"), "n"])).properties(height=300), width="stretch")
    st.caption("On the dashed line = honest. GE14 and GE15 together.")

with tabs[4]:
    st.markdown("##### How much of the last swing would have to repeat?")
    level = st.radio("Swing measured by", D.SWING, format_func={"national_swing": "Country", "state_swing": "State", "seat_swing": "Seat"}.get, horizontal=True)
    dial = R["swing_dial"].query("level == @level and target == 'GE16'").melt("repeated", ["seats_PH", "seats_PN", "seats_BN"], "bloc", "seats").assign(bloc=lambda d: d["bloc"].str[-2:])
    mark = pd.DataFrame({"x": [0, 1], "t": ["Nothing repeats", "All of it (the models)"]})
    ui.chart((alt.Chart(dial).mark_line(strokeWidth=2.5).encode(
        x=alt.X("repeated:Q", title="Part of the GE14 to GE15 swing that repeats", axis=alt.Axis(format="%")), y=alt.Y("seats:Q", title="Seats"), color=alt.Color("bloc:N", scale=ui.colour_scale(dial["bloc"]), title="Bloc"),
        tooltip=["bloc", alt.Tooltip("repeated:Q", title="Part repeated", format=".0%"), "seats"])
        + alt.Chart(mark).mark_rule(strokeDash=[4, 3], color="#888").encode(x="x:Q")
        + alt.Chart(mark).mark_text(align="left", dx=4, color="#888").encode(x="x:Q", y=alt.value(8), text="t:N")).properties(height=340), width="stretch")
    be = R["break_even"].set_index("level").loc[level]
    st.markdown(f"PN overtakes PH once **{be['break_even']:.0%}** of the swing repeats. In past tests, the part that gave the smallest share error was {be['best_GE13']:.0%} at GE13, "
                f"{be['best_GE14']:.0%} at GE14 and {be['best_GE15']:.0%} at GE15 (of −50% to 150% tried; below 0 means it reversed). **History does not show which to expect.**")
    st.markdown("##### Other ways to measure the swing")
    show(R["swing_variants"])
    st.markdown("##### Refitting the ML models")
    sv = R["ml_stability"].groupby("variant", sort=False)["lead"].agg(["min", "median", "max"]).reset_index()
    show(sv.rename(columns={"variant": "Change", "min": "PH lead, lowest", "median": "Middle", "max": "Highest"}))
    st.caption("PH's lead survives other training data and random seeds, but changes size. Every version here still uses the statewide-share input, so this does not show the lead is right.")
    st.markdown("##### Combining the models")
    st.markdown(T["combine"])
    cb = R["combinations_ge16"]
    cb = cb.assign(gain=[f"{g:+.1f} ({a:+.1f} to {b:+.1f})" for g, a, b in zip(cb["gain_pp"], cb["gain_lo95"], cb["gain_hi95"])])
    show(yes(cb, "passes_rule")[["method", "passes_rule", "gain", "seats_PH", "seats_PN", "seats_BN"]].rename(columns={
        "passes_rule": "Passes the rule", "gain": "Extra seats right (pp, 95% range)", "seats_PH": "GE16: PH", "seats_PN": "GE16: PN", "seats_BN": "GE16: BN"}))
    st.caption("Rule: at both GE14 and GE15, at least 5% less share error than repeating the last result, and no fewer seats called right. Two tests are too few to rely on, so no average is used.")

with tabs[5]:
    st.markdown(T["headline"])
    st.markdown("A lean counts as supported only if it passes all four tests.")
    read(yes(R["evidence"], "passed"))
    st.markdown("##### What this does and does not show")
    st.markdown("\n".join(f"- {x}" for x in (
        "Passing the last test does not add evidence that ML is right. It means that without the statewide input, the models fall back to about the GE15 result, where PH was already ahead.",
        "It does not show that PH or PN will win. It shows that these models cannot tell.", *D.LIMITS)))
    st.caption("Reproduce with `python -m demo.src.research.run disagreement`, then `reports`.")
