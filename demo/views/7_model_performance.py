import altair as alt
import pandas as pd
import streamlit as st

from demo.src import backtest as B, models as M, ui

ui.page_header("Model Performance",
               "Temporal backtests: every model is trained only on elections before the one it is scored on. "
               "All figures are computed from actual held-out results.")
R = ui.results()
m = R["metrics"]
sel = R["selected_model"]

st.markdown(f"**Model used for the GE16 forecast:** {M.make(sel).label}. It has the best mean winner accuracy "
            "over the GE13, GE14 and GE15 backtests, with vote-share MAE breaking ties. Because that choice was made on "
            "the same held-out elections, its backtest scores are slightly optimistic.")

if sel == "persistence":
    st.warning("**No model has shown that it can beat the simplest baseline.** Carrying the last result forward picked at "
               "least as many winners, on average, as every swing or machine-learning model. The machine-learning models "
               "do estimate vote shares more accurately, but not who wins. The gap to the next model is only a "
               "seat or two per election, so the ranking itself is uncertain.", icon="📌")
st.markdown("##### Backtest design")
ui.table(pd.DataFrame([
    {"held_out": "GE13", "features_from": "GE12 (+GE11 for swing)", "ML training data": "GE11→GE12 (no Sarawak)",
     "evaluable": "all models"},
    {"held_out": "GE14", "features_from": "GE13 (+GE12 for swing)", "ML training data": "GE11→GE12, GE12→GE13",
     "evaluable": "all models"},
    {"held_out": "GE15", "features_from": "GE14 (+GE13 for swing)", "ML training data": "GE11→GE12 to GE13→GE14",
     "evaluable": "all models"},
]), hide_index=True, width="stretch")

ev = m[m["status"] == "evaluated"].copy()
c1, c2 = st.columns(2)
with c1:
    st.markdown("##### Seat-winner accuracy")
    ui.chart(alt.Chart(ev).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("winner_accuracy:Q", title="Share of seats with correct winning bloc", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("model_label:N", title=None, sort=B.MODEL_ORDER), yOffset=alt.YOffset("target:N"),
        color=alt.Color("target:N", scale=alt.Scale(domain=["GE13", "GE14", "GE15"], range=["#b5b5b5", "#6fa8dc", "#257de0"]),
                        title="Held out"),
        tooltip=["target", "model_label", alt.Tooltip("winner_accuracy:Q", format=".1%"), "seats"]).properties(height=620),
        width="stretch")
with c2:
    st.markdown("##### Vote-share error (MAE, pp)")
    ui.chart(alt.Chart(ev).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("share_mae_pp:Q", title="Mean absolute error per bloc-seat (pp)"),
        y=alt.Y("model_label:N", title=None, sort=B.MODEL_ORDER), yOffset=alt.YOffset("target:N"),
        color=alt.Color("target:N", scale=alt.Scale(domain=["GE13", "GE14", "GE15"], range=["#b5b5b5", "#6fa8dc", "#257de0"]),
                        title="Held out"),
        tooltip=["target", "model_label", alt.Tooltip("share_mae_pp:Q", format=".2f"),
                 alt.Tooltip("share_rmse_pp:Q", format=".2f")]).properties(height=620),
        width="stretch")

st.markdown("##### All metrics")
show = m[["target", "model_label", "status", "trained_on", "n_train_rows", "seats", "winner_accuracy",
          "seats_misallocated", "share_mae_pp", "share_rmse_pp", "share_mae_major_pp", "margin_mae_pp"]]
ui.table(show, hide_index=True, width="stretch",
             column_config={"winner_accuracy": st.column_config.NumberColumn(format="%.3f"),
                            **{c: st.column_config.NumberColumn(format="%.2f") for c in
                               ["share_mae_pp", "share_rmse_pp", "share_mae_major_pp", "margin_mae_pp"]}})
st.caption("Seats given to wrong bloc = half the total seat-count error across blocs. Main blocs = those "
           "whose member parties had ≥5% of the national vote at T−1.")

st.markdown("##### Predicted vs actual seats by bloc")
stt = R["backtest_seat_totals"]
c1, c2 = st.columns(2)
tg = c1.selectbox("Held-out election", [15, 14, 13], format_func=lambda x: f"GE{x}")
mods = sorted(stt[stt["target_ge"] == tg]["model"].unique(), key=B.MODEL_ORDER.index)
md = c2.selectbox("Model", mods, index=mods.index(sel) if sel in mods else 0, format_func=lambda x: M.make(x).label)
s = stt[(stt["target_ge"] == tg) & (stt["model"] == md)].sort_values("actual_seats", ascending=False)
s = s[(s["actual_seats"] > 0) | (s["predicted_seats"] > 0)]
long = s.melt(id_vars="bloc", value_vars=["actual_seats", "predicted_seats"], var_name="series", value_name="seats")
ui.chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
    x=alt.X("seats:Q"), y=alt.Y("bloc:N", sort="-x", title=None), yOffset="series:N",
    color=alt.Color("bloc:N", scale=ui.colour_scale(long["bloc"]), legend=None),
    opacity=alt.Opacity("series:N", scale=alt.Scale(domain=["actual_seats", "predicted_seats"], range=[1, 0.45]),
                        legend=alt.Legend(orient="bottom", title="Solid = actual, faded = predicted")),
    tooltip=["bloc", "series", "seats"]), width="stretch")

st.markdown("##### Performance by boundary comparability")
bc = R["metrics_by_comparability"]
ui.table(bc[bc["model"] == md][["target", "comparability", "seats", "winner_accuracy", "share_mae_pp"]],
             hide_index=True, width="stretch")

st.markdown("##### Probability calibration (GE15 held out)")
cal = R["calibration"]
if cal.get("supported"):
    a, b, c, d = st.columns(4)
    a.metric("Brier score", f"{cal['brier']:.4f}")
    b.metric("Brier, all-or-nothing", f"{cal['brier_deterministic']:.4f}",
             help="Same point forecast, but probability 1 for the predicted winner and 0 otherwise.")
    c.metric("Expected calibration error", f"{cal['ece']:.3f}")
    d.metric("Log loss", f"{cal['log_loss']:.3f}")
    rel = cal["reliability"]
    gaps = (rel["mean_prob"] - rel["observed_rate"])
    worst = rel.loc[gaps.abs().idxmax()]
    verdict = ("roughly calibrated" if cal["ece"] <= 0.03 else
               "only partly calibrated" if cal["ece"] <= 0.08 else "poorly calibrated")
    better = cal["brier"] < cal["brier_deterministic"]
    st.markdown(
        f"**Verdict: {verdict}.** The probabilistic forecast {'beats' if better else 'does not beat'} an "
        f"all-or-nothing forecast on Brier score. The largest gap is in the {worst['win_prob_bin']} bin: "
        f"mean forecast {worst['mean_prob']:.2f} vs observed {worst['observed_rate']:.2f}"
        + (" (overconfident)." if worst["mean_prob"] > worst["observed_rate"] else " (underconfident).")
        + " Treat win probabilities in this app as rough indications.")
    base = alt.Chart(rel)
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 3], color="#999").encode(x="x:Q", y="y:Q")
    pts = base.mark_point(filled=True, color="#257de0").encode(
        x=alt.X("mean_prob:Q", title="Forecast win probability", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed_rate:Q", title="Observed win rate", scale=alt.Scale(domain=[0, 1])),
        size=alt.Size("n:Q", title="Bloc-seats"), tooltip=["win_prob_bin", "n", alt.Tooltip("mean_prob:Q", format=".2f"),
                                                          alt.Tooltip("observed_rate:Q", format=".2f")])
    c1, c2 = st.columns([1, 1])
    ui.chart_on(c1, (diag + pts).properties(height=300), width="stretch")
    ui.table_on(c2, rel[["win_prob_bin", "n", "mean_prob", "observed_rate"]], hide_index=True, width="stretch")
    c2.caption(f"Error scales were learned only from the GE{cal['scales']['source_targets']} backtest, then applied to "
               f"GE15: bloc-wide σ {cal['scales']['sigma_bloc']:.1f} pp, seat σ {cal['scales']['sigma_seat']:.1f} pp. "
               "This is one held-out election, so the probabilities should be read as experimental.")
else:
    st.info("Calibration not supported: " + cal.get("reason", ""))

st.markdown("##### Ridge model coefficients (trained on all four transitions, used for interpretation)")
ui.table(R["ridge_coefficients"], hide_index=True, width="stretch")
st.caption("Coefficient per standard deviation of the feature, on the bloc's vote share in pp. Past and last refer "
           "to the election before; standing now is known on nomination day.")

with st.expander("Model descriptions"):
    for k in B.MODEL_ORDER:
        mm = M.make(k)
        st.markdown(f"**{mm.label}**: {mm.description}")
