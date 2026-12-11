import subprocess
import sys

import altair as alt
import pandas as pd
import streamlit as st

from demo.src import config as C, ui
from demo.src.research import experiments as E

ui.page_header("Machine Learning Centre", "Every model tried, how it did on elections it had not seen, and the saved models behind the forecast.")
run = ui.research_notice()
sel = run["selected"]
sm, wm, tm = ui.research("share_metrics"), ui.research("winner_metrics"), ui.research("turnout_metrics_full_roll")
gap = ui.research("accuracy_gap_to_persistence")

labels = sm.drop_duplicates("model").set_index("model")["model_label"].to_dict()
k = st.columns(3)
k[0].metric("Vote share and seats", labels[sel["share"]].split(" (")[0])
k[1].metric("Chance of winning", wm.set_index("model")["model_label"].to_dict()[sel["winner"]])
k[2].metric("Turnout", tm.set_index("model")["model_label"].to_dict()[sel["turnout"]].split(" (")[0])
a = gap[gap["target"] == "All three"]
if a["gap_pp"].max() <= 0:
    st.info("**No model picks winners better than repeating the last result.** Tested on GE13, GE14 and GE15. "
            + ("Some models are clearly worse." if (a["hi95"] < 0).any() else ""), icon="📌")

st.caption("A complex winner or turnout model is used only if it cuts the average error by at least 5% against the best simple rule, "
           "and beats it in at least two of the three tests.")
t1, t2, t3, t6, t7, t4, t5 = st.tabs(["Vote share & seats", "Chance of winning", "Turnout", "State & by-elections", "Sitting MPs", "Saved models & history", "Run experiments"])
ELEC = alt.Scale(domain=["GE13", "GE14", "GE15"], range=["#b5b5b5", "#6fa8dc", "#257de0"])


def table(m, cols):
    ui.table(m[["target", "model_label", *cols]].round(3), hide_index=True, width="stretch")


with t1:
    c1, c2 = st.columns(2)
    for c, col, title, fmt in ((c1, "winner_accuracy", "Seats called correctly", "%"), (c2, "share_mae_pp", "Average vote-share error (pp)", ".1f")):
        ui.chart_on(c, alt.Chart(sm).mark_point(filled=True, size=110, opacity=1).encode(
            x=alt.X(f"{col}:Q", title=title, scale=alt.Scale(zero=False), axis=alt.Axis(format=fmt)), y=alt.Y("model_label:N", title=None, sort=list(labels.values()), axis=alt.Axis(labelLimit=230)),
            color=alt.Color("target:N", scale=ELEC, title="Tested on"), tooltip=["target", "model_label", alt.Tooltip(f"{col}:Q", format=".3f")]).properties(height=420), width="stretch")
    st.markdown("##### Against repeating the last result: seats called correctly")
    a = a.assign(label=a["model"].map(labels), kind=a["clearly_different"].map({True: "Clear difference", False: "Could be chance"}))
    y = alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=230))
    col = alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Clear difference", "Could be chance"], range=[ui.BLUE, "#b5b5b5"]))
    ui.chart((alt.Chart(a).mark_rule(strokeWidth=3).encode(x=alt.X("lo95:Q", title="Difference (pp), GE13 to GE15 together"), x2="hi95", y=y, color=col)
                     + alt.Chart(a).mark_point(filled=True, size=90, opacity=1).encode(x="gap_pp:Q", y=y, color=col, tooltip=["label", alt.Tooltip("gap_pp:Q", format=".1f"), alt.Tooltip("lo95:Q", format=".1f"), alt.Tooltip("hi95:Q", format=".1f")])
                     + alt.Chart(a.head(1)).mark_rule(strokeDash=[4, 3], color="#666").encode(x=alt.datum(0))).properties(height=360), width="stretch")
    st.caption("Lines are 95% bootstrap intervals from resampling states. With three elections, they understate the real uncertainty.")
    table(sm, ["winner_accuracy", "seats_misallocated", "share_mae_pp", "share_rmse_pp", "margin_mae_pp", "n_train_rows"])
    b = ui.research("share_error_by_bloc")
    by = st.radio("Error by", ["bloc", "state"], horizontal=True)
    b = ui.research(f"share_error_by_{by}")
    b = b[b["model"] == st.selectbox("Model", list(labels), format_func=labels.get)]
    ui.table(b[b["rows"] >= (20 if by == "bloc" else 1)].pivot(index=by, columns="target_ge", values="mae_pp").add_prefix("GE").round(1), width="stretch")
with t2:
    st.markdown("Each model gives every bloc in a seat a chance of winning, adding to 100%. **Lower log loss = better chances.** "
                "It rewards being sure when right and punishes being sure when wrong.")
    ui.chart(alt.Chart(wm).mark_point(filled=True, size=110, opacity=1).encode(
        x=alt.X("log_loss:Q", title="Log loss (lower is better)", scale=alt.Scale(zero=False)), y=alt.Y("model_label:N", title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("target:N", scale=ELEC, title="Tested on"), tooltip=["target", "model_label", alt.Tooltip("log_loss:Q", format=".3f"), alt.Tooltip("accuracy:Q", format=".1%")]).properties(height=280), width="stretch")
    table(wm, ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "brier", "log_loss", "ece"])
    st.caption("Balanced accuracy, precision, recall and F1 average over blocs, so winning one seat counts as much as winning eighty. Brier: 0 best, 2 worst. "
               "Persistence + simulated error starts at GE14, because it needs an earlier test to learn its error size.")
with t3:
    ui.chart(alt.Chart(tm).mark_point(filled=True, size=110, opacity=1).encode(
        x=alt.X("mae_pp:Q", title="Average turnout error (pp)"), y=alt.Y("model_label:N", title=None, axis=alt.Axis(labelLimit=260)), color=alt.Color("target:N", scale=ELEC, title="Tested on"),
        tooltip=["target", "model_label", alt.Tooltip("mae_pp:Q", format=".2f"), alt.Tooltip("bias_pp:Q", format=".2f")]).properties(height=320), width="stretch")
    table(tm, ["mae_pp", "rmse_pp", "bias_pp", "seats", "n_train_rows"])
    st.caption("Bias above 0 = forecast too high. Turnout is all ballots over the registered roll. Automatic registration and voting at 18 began before "
               "GE15, which no model trained on earlier elections could know.")
    td = ui.research("turnout_decomposition")
    st.markdown("##### Why every turnout model goes wrong: the whole country moves together")
    ui.table(td[["target", "national_shift_pp", "average_error_pp", "error_if_national_shift_known_pp", "pct_national", "moved_same_way_pct"]].rename(columns={
        "target": "Tested on", "national_shift_pp": "National change (pp)", "average_error_pp": "Error, repeating last turnout (pp)",
        "error_if_national_shift_known_pp": "Error if the national change were known (pp)", "pct_national": "Error due to it (%)",
        "moved_same_way_pct": "Seats moving the same way (%)"}).round(1), hide_index=True, width="stretch")
    rg = ui.research("turnout_roll_growth").set_index("target")
    st.markdown(f"Seat patterns are stable; the national level is what nobody can see coming. Growth in the voter roll does not explain it: the roll grew "
                f"{rg.loc['GE13', 'national_roll_growth_pct']:.0f}% before GE13, when turnout rose, and {rg.loc['GE15', 'national_roll_growth_pct']:.0f}% before "
                "GE15, when it fell. For GE16, use the turnout slider in the Scenario Simulator.")
with t6:
    v = ui.research("signals_verdict")
    st.markdown("**Would state elections and by-elections held since the last general election have improved past forecasts? Yes, where the same blocs stood.**")
    ui.table(v[["signal", "weight", "seats", "error_without_pp", "error_with_pp", "elections_improved", "seats_correct_without", "seats_correct_with", "passes_rule"]].rename(columns={
        "signal": "Signal", "weight": "Weight given", "seats": "Seats tested", "error_without_pp": "Error without (pp)", "error_with_pp": "Error with (pp)",
        "elections_improved": "Elections improved (of 3)", "seats_correct_without": "Seats right without", "seats_correct_with": "Seats right with", "passes_rule": "Passes the rule"}).round(2),
        hide_index=True, width="stretch")
    st.caption("Rule, set beforehand: at least 5% less error, in at least two of three elections, without calling fewer seats correctly. The evidence is six state "
               "elections and a handful of by-elections. Trying four weights flatters the best one.")
    st.markdown("##### Can it be used for GE16?")
    cx = ui.research("signals_ge16_context")
    us = ui.research("signals_ge16_usable")
    st.markdown(f"**Barely.** In {int((cx['ph_and_bn_both_stood'] == 0).sum())} of {len(cx)} states that have voted since GE15, PH and BN had a pact and never faced each other. "
                f"Counting that would look like one of them collapsed. Only {int(us['seats_comparable'].sum())} seats had a comparable contest, so the forecast is left as it is.")
    ui.table(cx.rename(columns={"state": "State", "date": "Date", "dun_seats": "DUN seats", "ph_and_bn_both_stood": "PH and BN both stood"}), hide_index=True, width="stretch")
    al = ui.research("signals_ge16_alternative")
    st.markdown("##### What those seats suggest (a quarter weight on the newer result)")
    ui.table(al[["seat", "source", "winner", "margin", "winner_with_signal", "margin_with_signal"]].rename(columns={"seat": "Seat", "source": "Newer contest", "winner": "Forecast", "margin": "Margin (pp)",
                 "winner_with_signal": "With newer contest", "margin_with_signal": "Margin with it (pp)"}).round(1), hide_index=True, width="stretch")
    st.caption("PN counts PAS and Bersatu together, even where they stood separately.")
    st.markdown("##### Why not use them anyway? They can lean one way")
    ln = ui.research("state_election_lean")
    st.markdown("Before GE15, the Johor and Melaka state elections overstated BN **in every seat**. Taken alone they pointed to 23 BN seats there. BN won 9. "
                "BN did well in both states again in 2026, so leaning on those results could repeat the mistake.")
    ui.table(ln[["source", "bloc", "seats", "state_election_pct", "general_election_pct", "overstated_pp", "seats_overstated"]].rename(columns={
        "source": "State election", "bloc": "Bloc", "seats": "Seats", "state_election_pct": "State election (%)", "general_election_pct": "Next general election (%)",
        "overstated_pp": "Overstated by (pp)", "seats_overstated": "Seats overstated"}).round(1), hide_index=True, width="stretch")
    st.markdown("##### Can pact elections be corrected?")
    pv = ui.research("pacts_verdict")
    pv = pv[(pv["signal"] == "Left out before | Pact-adjusted") & (pv["weight"] == .25)].iloc[0]
    st.markdown(f"**Not reliably.** Giving an absent partner its share of the pact's vote cut the error slightly on {pv['seats']} past seats ({pv['error_without_pp']:.1f} to "
                f"{pv['error_with_pp']:.1f} pp) but called fewer right ({pv['seats_correct_with']} against {pv['seats_correct_without']}), so it fails the rule.")
    tr = ui.research("pacts_transfer")
    ui.table(tr[["pact_stood_as", "ge15_support", "to_pact_pct", "lo95", "hi95", "polling_districts"]].rename(columns={"pact_stood_as": "Pact stood as", "ge15_support": "Support at GE15",
                 "to_pact_pct": "Went to the pact (%)", "lo95": "Low", "hi95": "High", "polling_districts": "Polling districts"}).round(0), hide_index=True, width="stretch")
    st.caption("Estimated from six states in 2023. Areas, not people: it assumes a bloc's supporters behaved alike everywhere and turned out alike, so treat it as a rough guide. "
               "It suggests the pact was one-sided: PH areas backed a BN candidate far more than BN areas backed a PH one.")
    ns = ui.research("pacts_ns_test")
    st.markdown("**A real test:** Negeri Sembilan voted under a pact in 2023, and in 2026 with PH and BN both standing in 25 seats. Using 2023 made the 2026 forecast worse.")
    ui.table(ns[["method", "average_error_pp", "winners_right", "duns"]].rename(columns={"method": "Forecast 2026 from", "average_error_pp": "Error (pp)", "winners_right": "Winners right",
                 "duns": "DUN seats"}).round(1), hide_index=True, width="stretch")
    with st.expander("What every newer state election would change, if used anyway"):
        pg = ui.research("pacts_ge16")
        ui.table(pg[pg["winner"] != pg["winner_with_state_election"]][["seat", "source", "winner", "margin", "winner_with_state_election", "margin_with_state_election"]].round(1), hide_index=True, width="stretch")
with t7:
    e, v = ui.research("incumbency_effects"), ui.research("incumbency_verdict")
    a = e.set_index("target").loc["All four"]
    st.markdown("**Does it help to know whether the sitting MP is standing again? " + ("Yes, for some models.**" if v["passes_rule"].any() else "Not enough to use.**"))
    st.markdown(f"Parties did better where their MP stood again, by **{a['effect_pp']:.1f} points** ({a['lo95']:.1f} to {a['hi95']:.1f}). They kept {a['held_with_mp_pct']:.0f}% of those seats, "
                f"against {a['held_without_mp_pct']:.0f}% where the MP did not stand.")
    ui.table(e.rename(columns={"target": "Election", "mp_stood": "MP stood", "mp_did_not": "MP did not", "held_with_mp_pct": "Kept with MP (%)", "held_without_mp_pct": "Kept without (%)",
                               "effect_pp": "Difference (pp)"}).round(1), hide_index=True, width="stretch")
    st.caption("The difference compares seats of the same bloc at the same election. It may not be the MP's doing: parties choose whom to drop.")
    st.markdown("##### Would it have improved past forecasts?")
    ui.table(v.drop(columns=["passes_rule"]).assign(kind=v["kind"].map({"share": "Vote share", "chance": "Chance of winning"})).rename(columns={
        "kind": "Forecast of", "error_without": "Error without", "error_with": "Error with", "error_cut_pct": "Error cut (%)", "elections_improved": "Elections improved (of 3)",
        "seats_right_without": "Seats right without", "seats_right_with": "Seats right with"}).round(2), hide_index=True, width="stretch")
    st.caption("Rule, set before forecasts were tested: at least 5% less error, in at least two of three elections, without calling fewer seats right. Error is in points of vote share, or log loss for "
               "chances. Seats are out of 666. GE16's candidates are unknown until nomination day.")
with t4:
    d = E.saved_models()
    ui.table(d[["model_id", "task", "model_label", "trained_on", "n_train_rows", "data_version", "sha256"]], hide_index=True, width="stretch")
    mid = st.selectbox("Inspect a saved model", d["model_id"])
    st.json(d.set_index("model_id").loc[mid].to_dict(), expanded=False)
    reg = E.registry()
    st.markdown(f"##### Experiment history: {len(reg):,} records from {reg['run_id'].nunique()} runs")
    ui.table(reg[["timestamp", "run_id", "task", "experiment", "model_label", "held_out", "training_elections", "n_train_rows", "metrics", "data_version", "code_version"]].iloc[::-1],
                 hide_index=True, width="stretch")
    ui.download(pd.json_normalize(reg.to_dict("records")), "experiment_registry")
with t5:
    st.markdown("Retrains every model, repeats the three historical tests, saves the models and, if anything changed, adds the results to the history. It runs the same "
                "pipeline as the command line and takes a few minutes.")
    st.code("python -m demo.src.research.run experiments", language="powershell")
    if st.button("Run experiments now", type="primary"):
        with st.status("Running experiments…", expanded=True) as box:
            p = subprocess.Popen([sys.executable, "-m", "demo.src.research.run", "experiments"], cwd=C.PROJECT_DIR, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                box.write(line.rstrip()[:300])
            ok = p.wait() == 0
            box.update(label="Finished" if ok else "Failed. See the messages above and demo/logs/research.log", state="complete" if ok else "error")
        if ok:
            st.rerun()
