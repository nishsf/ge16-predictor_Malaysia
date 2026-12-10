import altair as alt
import streamlit as st

from demo.src import models as M, ui
from demo.src.research import explain as X

ui.page_header("Model Explainability", "What the machine-learning models learned, and why they differ from the published forecast.")
run = ui.research_notice()
if run["selected"]["share"] == "persistence":
    st.info("**The published forecast needs no explaining: it carries the GE15 result forward.** This page opens up the "
            "machine-learning alternatives. They estimate vote shares better, but do not pick winners better.", icon="📌")
st.caption("Explanations show how a model uses its inputs. They are not reasons why people vote as they do.")
NAMES = {k: M.make(k).label for k in X.EXPLAINED}
key = st.selectbox("Model", X.EXPLAINED, format_func=NAMES.get)
t1, t2, t3, t4 = st.tabs(["What matters overall", "One seat", "How inputs shape the forecast", "Errors & disagreement"])
con = ui.research("contributions_ge16")
con = con[con["model"] == key]
wide = alt.Axis(labelLimit=260)

with t1:
    p = ui.research("permutation_importance")
    p = p[p["model"] == key]
    c1, c2 = st.columns(2)
    c1.markdown("##### If one input is scrambled")
    ui.chart_on(c1, alt.Chart(p.head(10)).mark_bar(cornerRadiusEnd=4, color=ui.BLUE, height=14).encode(
        x=alt.X("mae_increase_pp:Q", title="Rise in error on GE15 (pp)"), y=alt.Y("label:N", sort="-x", title=None, axis=wide),
        tooltip=["label", alt.Tooltip("mae_increase_pp:Q", format=".2f"), alt.Tooltip("sd:Q", format=".2f")]).properties(height=320),
        width="stretch")
    c1.caption("Permutation importance. The model was trained before GE15, then tested on it.")
    imp = con[list(X.PLAIN)].abs().mean().rename_axis("f").reset_index(name="v")
    imp["label"] = imp["f"].map(X.PLAIN)
    c2.markdown("##### Average push on the GE16 forecast")
    ui.chart_on(c2, alt.Chart(imp.nlargest(10, "v")).mark_bar(cornerRadiusEnd=4, color=ui.BLUE, height=14).encode(
        x=alt.X("v:Q", title="Average size of effect (pp)"), y=alt.Y("label:N", sort="-x", title=None, axis=wide),
        tooltip=["label", alt.Tooltip("v:Q", format=".2f")]).properties(height=320), width="stretch")
    c2.caption("SHAP values (exact contributions for ridge). Several inputs measure past support, so they share the credit.")

with t2:
    names = ui.labels_for(sorted(con["code"].unique()))
    a, b = st.columns(2)
    code = a.selectbox("Constituency", list(names), format_func=names.get)
    sub = con[con["code"] == code].sort_values("raw_prediction", ascending=False)
    bl = b.selectbox("Bloc", sub["bloc"])
    r = sub[sub["bloc"] == bl].iloc[0]
    d = r[list(X.PLAIN)].astype(float).rename_axis("f").reset_index(name="pp")
    d["label"] = d["f"].map(X.PLAIN)
    d["way"] = (d["pp"] > 0).map({True: "Raises", False: "Lowers"})
    d = d[d["pp"].abs() > .05].sort_values("pp", key=abs, ascending=False).head(10)
    ui.chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("pp:Q", title="Effect on the forecast share (pp)"), y=alt.Y("label:N", sort=d["label"].tolist(), title=None, axis=wide),
        color=alt.Color("way:N", title=None, scale=alt.Scale(domain=["Raises", "Lowers"], range=["#1f6fd1", "#c23b3b"])),
        tooltip=["label", alt.Tooltip("pp:Q", format="+.2f")]).properties(height=320), width="stretch")
    st.markdown(f"Starts at the average bloc, **{r['base']:.1f}%**, and ends at **{r['raw_prediction']:.1f}%** for {bl}, before "
                "the seat's shares are rescaled to 100%.")

with t3:
    p = ui.research("partial_dependence")
    p = p[p["model"] == key]
    ui.chart(alt.Chart(p).mark_line(strokeWidth=2, color=ui.BLUE).encode(
        x=alt.X("value:Q", title=None), y=alt.Y("mean_prediction:Q", title="Average share (%)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("value:Q", format=".1f"), alt.Tooltip("mean_prediction:Q", format=".1f")]).properties(
        width=230, height=180).facet(alt.Facet("label:N", title=None), columns=3).resolve_scale(x="independent"))
    st.caption("Partial dependence: one input moves, the rest stay put. Related inputs normally move together, so treat the "
               "extremes with care.")

with t4:
    st.markdown("##### How fragile is each model?")
    fr = ui.research("feature_fragility")
    ui.table(fr.drop(columns="kind").replace({"score": {"accuracy": "Seats called correctly", "log loss": "Log loss (lower is better)"}}).rename(columns={"inputs": "Inputs", "model": "Model", "score": "Test", "value": "Test result",
                 **{c: c.replace("seats_", "GE16 seats: ") for c in fr if c.startswith("seats_")}}).round(3), hide_index=True, width="stretch")
    st.caption("If changing the inputs barely changes the test result but moves many GE16 seats, the model's GE16 forecast cannot be "
               "trusted. Adding the national vote share does exactly that, so it is not used.")
    d = ui.research("model_disagreement")
    st.markdown("##### Seats where the models disagree most")
    ui.table(d[["code", "seat", "state", "most_common_winner", "models_agreeing", "models", "winners_named", "share_low",
                    "share_high"]].round(1), hide_index=True, width="stretch")
    res = ui.research("residuals")
    r = res[(res["model"] == key) & (res["target_ge"] == 15)]
    st.markdown("##### Where this model went wrong at GE15")
    r = r.assign(group=ui.fold_minor(r["bloc"], r["actual_share"], keep=6))
    ui.chart(alt.Chart(r).mark_circle(size=45, opacity=.55).encode(
        x=alt.X("pred_share:Q", title="Forecast share (%)"), y=alt.Y("residual:Q", title="Actual minus forecast (pp)"),
        color=alt.Color("group:N", scale=ui.colour_scale(r["group"]), title="Bloc"),
        tooltip=["seat", "bloc", alt.Tooltip("pred_share:Q", format=".1f"), alt.Tooltip("actual_share:Q", format=".1f")]).properties(
        height=360).interactive(), width="stretch")
    st.caption("Above 0 = the bloc did better than forecast.")
    worst = r.reindex(r["residual"].abs().sort_values(ascending=False).index).head(15)
    ui.table(worst[["seat", "state", "bloc", "pred_share", "actual_share", "residual"]].round(1), hide_index=True, width="stretch")
