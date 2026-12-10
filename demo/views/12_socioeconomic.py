import altair as alt
import streamlit as st

from demo.src import ui
from demo.src.research import socio_data as D, socio_stats as S

ui.page_header("Socioeconomic Analysis", "How local conditions and election results vary together, across 222 parliamentary seats.")
st.warning("**These figures compare places, not people.** If richer seats gave a party more votes, that does not mean richer people "
           "did. Nothing here shows cause: ethnicity, age and education are not published for seats and are missing from every model.", icon="⚠️")
t_prof, t_rel, t_reg, t_val, t_data = st.tabs(["Seat profile", "Links with GE15", "Regression", "Does it help predict?", "Data & gaps"])
DIV = alt.Scale(domain=[-1, 0, 1], range=["#c23b3b", "#f2f2f2", "#1f6fd1"])

with t_prof:
    c1, c2, c3 = st.columns(3)
    v = c1.selectbox("Condition", D.SEAT_VARS, format_func=D.LABEL.get)
    yr = c2.selectbox("Reference year", sorted(D.years(v), reverse=True))
    state = c3.selectbox("State", ["Malaysia"] + sorted(D.long_table()["state"].unique()))
    d = D.long_table().query("variable == @v and year == @yr").copy()
    a, b = st.columns([1.5, 1])
    with a:
        m = d.set_index("code").assign(colour=lambda x: ui.shade(x["value"]))
        ui.choropleth(15, m, tooltip_cols=("value",), state=None if state == "Malaysia" else state)
        st.caption(f"{D.LABEL[v]} ({D.UNIT[v]}), {yr}. Darker = higher (by rank). Source: Department of Statistics Malaysia, via OpenDOSM.")
    with b:
        sel = d if state == "Malaysia" else d[d["state"] == state]
        ui.chart(alt.Chart(sel).mark_bar(color=ui.BLUE).encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=24), title=f"{D.LABEL[v]} ({D.UNIT[v]})"), y=alt.Y("count()", title="Seats"), tooltip=["count()"]),
            width="stretch")
        ui.table(sel[["seat", "state", "value"]].sort_values("value", ascending=False), hide_index=True, width="stretch", height=230)
    ui.download(d, f"{v}_{yr}")
    st.caption(D.CATALOGUE.set_index("variable").loc[v, "limitations"])
    q = S.regional_inequality()
    st.markdown("##### Regional inequality in seat median income")
    ui.table(q.rename(columns={"year": "Year", "poorest_seat_rm": "Poorest seat (RM)", "richest_seat_rm": "Richest seat (RM)",
                                   "ratio_p90_p10": "90th ÷ 10th percentile", "between_states_pct": "Gap that is between states (%)"}).round(2),
                 hide_index=True, width="stretch")

with t_rel:
    cor = ui.research("socio_correlations")
    base = alt.Chart(cor).encode(x=alt.X("outcome_label:N", title=None, sort=list(S.OUTCOMES.values()), axis=alt.Axis(labelAngle=0, orient="top", labelLimit=200)), y=alt.Y("label:N", title=None, sort=list(D.LABEL.values()), axis=alt.Axis(labelLimit=220)))
    ui.chart((base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("spearman:Q", scale=DIV, title="Rank correlation"),
        tooltip=["outcome_label", "label", "seats", alt.Tooltip("spearman:Q", format=".2f"), alt.Tooltip("spearman_lo95:Q", format=".2f"),
                 alt.Tooltip("spearman_hi95:Q", format=".2f"), alt.Tooltip("pearson:Q", format=".2f"), alt.Tooltip("p_adjusted:Q", format=".3g")])
        + base.mark_text(fontSize=11, color="#222").encode(text=alt.Text("spearman:Q", format=".2f"),
                                                          opacity=alt.condition("datum.interval_excludes_zero", alt.value(1), alt.value(.35)))
    ).properties(height=380), width="stretch")
    st.caption("Rank correlation between a seat's condition before GE15 (2019 to 2021) and its GE15 result. Faint numbers are not clearly different "
               "from zero: their 95% interval, from resampling whole states, includes it. PN and BN columns use only seats where they stood.")
    t = S.analysis_table()
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("Condition", D.SEAT_VARS, format_func=D.LABEL.get, key="sx")
    o = c2.selectbox("Result", list(S.OUTCOMES), format_func=S.OUTCOMES.get)
    sc = c3.radio("Scale", ["Linear", "Log"], horizontal=True)
    p = t.dropna(subset=[x, o])
    p = p[p[x] > 0] if sc == "Log" else p
    ui.chart(alt.Chart(p).mark_circle(size=70, opacity=.65, color=ui.BLUE).encode(
        x=alt.X(f"{x}:Q", title=f"{D.LABEL[x]} ({D.UNIT[x]})", scale=alt.Scale(type=sc.lower(), zero=False)), y=alt.Y(f"{o}:Q", title=S.OUTCOMES[o] + " (%)", scale=alt.Scale(zero=False)),
        shape=alt.Shape("region:N", title="Region"), tooltip=["seat", "state", alt.Tooltip(f"{x}:Q", format=",.1f"), alt.Tooltip(f"{o}:Q", format=".1f")]).properties(height=380).interactive(), width="stretch")
    st.markdown("##### By population density (a stand-in for urban and rural, not an official class)")
    ui.table(t.groupby("density_band")[["share_PH", "share_PN", "share_BN", "turnout", "margin", "income_median", "poverty"]].mean().rename(
        columns={**S.OUTCOMES, "income_median": "Median income (RM)", "poverty": "Poverty (%)"}).reindex(
        ["Low density", "Medium density", "High density"]).rename_axis("Seats").round(1), width="stretch")
    mo = ui.research("socio_moran")
    st.markdown("##### Do neighbouring seats look alike? (Moran's I)")
    ui.table(mo[["label", "moran_i", "p_value", "seats"]].set_axis(["Measure", "Moran's I", "p-value", "Seats"], axis=1).round(3), hide_index=True, width="stretch")
    st.caption("0 = no pattern, 1 = neighbours almost identical. High values mean 222 seats hold much less than 222 independent pieces of evidence.")

with t_reg:
    co, di, ro = (ui.research(f"socio_{n}") for n in ("regression_coefficients", "regression_diagnostics", "robustness"))
    c1, c2 = st.columns(2)
    o = c1.selectbox("Explain", S.MODELLED, format_func=S.OUTCOMES.get, key="ro")
    sp = c2.radio("Controlling for", list(S.SPECS), format_func=lambda k: S.SPECS[k][0].replace("Conditions + ", ""), index=1, horizontal=True)
    d = co[(co["outcome"] == o) & (co["spec"] == sp) & co["variable"].isin(S.REGRESSORS)].copy()
    d["clear"] = ((d["lo95"] > 0) | (d["hi95"] < 0)).map({True: "Clearly different from zero", False: "Could be zero"})
    y = alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=220))
    col = alt.Color("clear:N", title=None, scale=alt.Scale(domain=["Clearly different from zero", "Could be zero"], range=[ui.BLUE, "#b5b5b5"]))
    ui.chart((alt.Chart(d).mark_rule(strokeWidth=3).encode(x=alt.X("lo95:Q", title="Difference in pp for a typical (1 SD) difference in the condition"), x2="hi95", y=y, color=col)
                     + alt.Chart(d).mark_point(filled=True, size=110, opacity=1).encode(x="coef_pp_per_sd:Q", y=y, color=col, tooltip=["label", alt.Tooltip("coef_pp_per_sd:Q", format=".2f"), alt.Tooltip("lo95:Q", format=".2f"), alt.Tooltip("hi95:Q", format=".2f"), alt.Tooltip("vif:Q", format=".1f")])
                     + alt.Chart(d.head(1)).mark_rule(strokeDash=[4, 3], color="#666").encode(x=alt.datum(0))).properties(height=300), width="stretch")
    g = di[(di["outcome"] == o) & (di["spec"] == sp)].iloc[0]
    k = st.columns(4)
    k[0].metric("Variation explained (R²)", f"{g['r2']:.0%}")
    k[1].metric("Worst overlap (VIF)", f"{g['max_vif']:.1f}", help="Above about 5, conditions overlap so much that their separate effects are unreliable.")
    k[2].metric("Leftover spatial pattern", f"{g['residual_moran_i']:.2f}", help="Moran's I of what the model cannot explain. Significant if p < 0.05.")
    k[3].metric("...p-value", f"{g['residual_moran_p']:.3f}")
    notes = []
    if g["max_vif"] > 5:
        notes.append("Several conditions overlap heavily (VIF above 5): do not read their effects separately.")
    if g["residual_moran_p"] < .05:
        notes.append("Neighbouring seats still share unexplained patterns, so the ranges above are probably too narrow.")
    if g["breusch_pagan_p"] < .05:
        notes.append("Errors are uneven across seats; the clustered errors used here allow for that.")
    notes.append(f"Errors are clustered by state, with only {int(g['state_clusters'])} clusters, so treat borderline results as unsettled.")
    st.markdown("\n".join(f"- {x}" for x in notes))
    st.markdown("##### Does the finding survive other reasonable choices?")
    r = ro[ro["outcome"] == o]
    ui.table(r.pivot(index="label", columns="variant", values="coef_pp_per_sd").join(
        r.drop_duplicates("label").set_index("label")[["same_sign_everywhere", "variants_p_below_05"]]).round(2).rename(
        columns={"same_sign_everywhere": "Same direction in all", "variants_p_below_05": "Clear in (of 5)"}), width="stretch")
    st.markdown("##### Allowing for neighbouring seats being alike")
    sc, sd = ui.research("spatial_coefficients"), ui.research("spatial_diagnostics")
    x = sc[sc["outcome"] == o].pivot(index="label", columns="model", values="coef_pp_per_sd")[["Ordinary", "Spatial error", "Spatial lag"]]
    ui.table(x.round(2).rename_axis("Condition"), width="stretch")
    e = sd[(sd["outcome"] == o) & (sd["model"] == "Spatial error")].iloc[0]
    st.markdown(("Neighbouring seats do share patterns here, and allowing for that fits better" if e["improves_on_ordinary_p"] < .05 else
                 "Neighbouring seats add nothing once the state is known") + f" (p = {e['improves_on_ordinary_p']:.3f}). Similar numbers across the row mean "
                "the finding does not depend on it. All three control for state.")
    with st.expander("All coefficients, logistic models and diagnostics"):
        ui.table(co.drop(columns=["outcome", "variable", "spec"]), hide_index=True, width="stretch")
        st.markdown("Odds of winning a Peninsular seat (odds ratio per 1 SD)")
        ui.table(ui.research("socio_logistic").drop(columns="variable"), hide_index=True, width="stretch")
        ui.table(di.drop(columns=["outcome", "spec"]), hide_index=True, width="stretch")
    ui.download(co, "regression_coefficients")

with t_val:
    a = ui.research("socio_added_value")
    st.markdown("##### Average error when predicting GE15 in a state the model has not seen (pp)")
    w = a.pivot(index="outcome_label", columns="inputs", values="mae_pp")[["GE14 result only", "Conditions only", "GE14 result + conditions"]]
    ui.table(w.round(2), width="stretch")
    gain = (w["GE14 result only"] - w["GE14 result + conditions"])
    st.markdown(f"**Knowing local conditions changes the error by {-gain.max():+.1f} to {-gain.min():+.1f} pp** once the previous result is known. "
                "The last result already reflects most of what income or poverty could say. **So the GE16 forecast does not use them.**")
    st.caption("This is not a test on a later election. Seat-level conditions start in 2019, so no earlier election can be used to train one.")

with t_data:
    st.markdown("##### What each figure is")
    ui.table(ui.research("socio_dictionary"), hide_index=True, width="stretch")
    st.markdown("##### Which year each election could use")
    tt = ui.research("socio_temporal")
    ui.table(tt.pivot(index="label", columns="election", values="reference_year"), width="stretch")
    st.caption("Reference year, not publication year. Only years before the election count. Blank = none exists.")
    st.markdown("##### What is missing, and why it matters")
    ui.table(D.GAPS, hide_index=True, width="stretch")
    st.markdown("##### Turnout and age, by state")
    ta = ui.research("socio_turnout_age")
    ui.chart(alt.Chart(ta.assign(election="GE" + ta["ge"].astype(str))).mark_circle(size=70, color=ui.BLUE, opacity=.7).encode(
        x=alt.X("young_adults:Q", title="Aged 20 to 29, % of adults", scale=alt.Scale(zero=False)), y=alt.Y("turnout:Q", title="Turnout %", scale=alt.Scale(zero=False)),
        tooltip=["state", "election", alt.Tooltip("turnout:Q", format=".1f"), alt.Tooltip("young_adults:Q", format=".1f")]).properties(width=200, height=200).facet("election:N", columns=4))
    st.caption("States only. Age includes non-citizens, so states with many migrant workers look younger than their electorate.")
