"""HTML research reports, filled in from the research outputs. Self-contained; print to PDF from any browser."""
from __future__ import annotations

import html
import json

import pandas as pd

from .. import config as C
from . import catalogue, socio_data as D
from .experiments import OUT

CSS = """body{font:16px/1.55 system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 20px;color:#1c1c1c;background:#fff}
h1{font-size:28px;margin-bottom:4px}h2{font-size:20px;margin-top:32px}table{border-collapse:collapse;font-size:14px;margin:12px 0}
td,th{border-bottom:1px solid #ddd;padding:5px 10px;text-align:right}td:first-child,th:first-child,.t td,.t th{text-align:left}
.n{color:#555;font-size:14px}.k{border-left:3px solid #257de0;padding:4px 14px;background:#f5f8fc}.w{overflow-x:auto}
@media print{body{margin:0}}"""


def _csv(n):
    return pd.read_csv(OUT / f"{n}.csv")


def _table(d: pd.DataFrame, digits=2, text=False) -> str:
    f = d.copy()
    for c in f.columns:
        if pd.api.types.is_float_dtype(f[c]):
            f[c] = f[c].map(lambda x: "" if pd.isna(x) else f"{x:,.{digits}f}")
    return f"<div class='w{' t' if text else ''}'>{f.to_html(index=False, border=0, na_rep='')}</div>"


def _by_model(m: pd.DataFrame, col: str, digits=2, scale=1, best="low") -> str:
    p = m.pivot(index="model_label", columns="target", values=col) * scale
    p["Mean"] = p.mean(axis=1)
    p.columns.name = None
    p = p.sort_values("Mean", ascending=best == "low").reset_index().rename(columns={"model_label": "Model"})
    return _table(p, digits)


def _page(name: str, title: str, body: str, run: dict):
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    f = C.REPORT_DIR / f"{name}.html"
    foot = (f"<p class='n'>Malaysia GE16 Predictor, engine {run['engine_version']}. Run {run['run_id']}, data {run['data_version']}, "
            f"code {run['code_version']}. To reproduce: <code>python -m demo.src.research.run</code></p>")
    f.write_text("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
                 f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><h1>{html.escape(title)}</h1>{body}{foot}"
                 "</body></html>", encoding="utf-8")
    return f


def backtest_report(run):
    m, g, w, t, c = (_csv(n) for n in ("share_metrics", "accuracy_gap_to_persistence", "winner_metrics",
                                       "turnout_metrics_full_roll", "interval_coverage"))
    acc, mae = (m.groupby("model")[k].mean() for k in ("winner_accuracy", "share_mae_pp"))
    names = m.drop_duplicates("model").set_index("model")["model_label"].map(html.escape)
    a = g[g["target"] == "All three"]
    worse, better = a[a["hi95"] < 0], a[a["lo95"] > 0]
    alt = acc.drop("persistence").idxmax()
    verdict = ("No model picks winners clearly better than repeating the last result." if better.empty else
               f"Clearly better than repeating the last result: {', '.join(names[x] for x in better['model'])}.")
    design = pd.DataFrame([["A", "GE11 and GE12", "GE13 (2013)"], ["B", "GE11 to GE13", "GE14 (2018)"],
                           ["C", "GE11 to GE14", "GE15 (2022)"]], columns=["Test", "Learns from", "Predicts"])
    iv = c[["task", "target", "stated_level", "achieved", "mean_width_pp"]].copy()
    iv.columns = ["Forecast", "Tested on", "Stated", "Achieved", "Average width (pp)"]
    body = f"""<p class='k'><b>{verdict}</b> Repeating the last result called {acc['persistence']:.1%} of seats correctly on average
over three elections. The best alternative, {names[alt]}, called {acc[alt]:.1%}. {len(worse)} of {len(a)} alternatives are clearly worse.</p>
<p>Vote shares are a different story. {names[mae.idxmin()]} has the smallest average error, {mae.min():.1f} pp, against
{mae['persistence']:.1f} pp for repeating the last result.</p>
<h2>How the tests work</h2><p>Each model learns only from elections before the one it is tested on.</p>{_table(design, text=True)}
<p class='n'>GE11 (2004) covers Peninsular Malaysia and Sabah only: Sarawak was redrawn and renumbered in 2005.</p>
<h2>Seats called correctly (%)</h2>{_by_model(m, "winner_accuracy", 1, 100, "high")}
<h2>Average vote-share error (pp)</h2>{_by_model(m, "share_mae_pp")}
<h2>Seats given to the wrong bloc</h2><p class='n'>Net error in the seat totals. It can be small even when many single seats are wrong,
because mistakes cancel out.</p>{_by_model(m, "seats_misallocated", 0)}
<h2>Chances of winning (log loss, lower is better)</h2>{_by_model(w, "log_loss")}
<h2>Turnout: average error (pp)</h2>{_by_model(t, "mae_pp")}
<h2>Were the ranges honest?</h2><p>A stated 80% range should contain the result 80% of the time.</p>{_table(iv)}
<h2>Limits</h2><ul><li>Three elections is very few. Rankings between close models could easily change.</li>
<li>The model is chosen on the same three elections it is scored on, so its score is slightly flattering.</li>
<li>New coalitions break any model that learns from the past. GE14 and GE15 both had one.</li></ul>"""
    return _page("01_historical_backtests", "How well would these models have predicted past elections?", body, run)


def socio_report(run):
    cor, av, di, ro, q = (_csv(f"socio_{n}") for n in ("correlations", "added_value", "regression_diagnostics", "robustness",
                                                       "regional_inequality"))
    w = av.pivot(index="outcome_label", columns="inputs", values="mae_pp")[
        ["GE14 result only", "Conditions only", "GE14 result + conditions"]]
    best = (w["GE14 result only"] - w["GE14 result + conditions"]).max()
    top = cor[cor["interval_excludes_zero"] & cor["outcome"].str.startswith("share")]
    top = top.reindex(top["spearman"].abs().sort_values(ascending=False).index).head(12)
    top = top[["outcome_label", "label", "seats", "spearman", "spearman_lo95", "spearman_hi95"]]
    top.columns = ["Result", "Condition", "Seats", "Correlation", "Low", "High"]
    solid = ro[ro["variant"].str.startswith("Main") & ro["same_sign_everywhere"] & (ro["variants_p_below_05"] >= 4)]
    items = "".join(f"<li>{html.escape(r.label)} and {html.escape(r.outcome_label)}: {r.coef_pp_per_sd:+.1f} pp for a typical "
                    "(one standard deviation) difference</li>" for r in solid.itertuples()) or "<li>None.</li>"
    checks = di[di["spec"] == "B"][["outcome_label", "seats", "r2", "max_vif", "breusch_pagan_p", "residual_moran_i", "residual_moran_p"]]
    checks.columns = ["Result", "Seats", "R²", "Worst VIF", "Uneven errors (p)", "Leftover Moran's I", "Moran (p)"]
    q.columns = ["Year", "Poorest seat (RM)", "Richest seat (RM)", "90th ÷ 10th percentile", "Gap between states (%)"]
    gaps = D.GAPS.drop(columns="level").set_axis(["Wanted", "Why missing", "Consequence"], axis=1)
    body = f"""<p class='k'><b>Local conditions go along with GE15 results, but add almost nothing to a forecast.</b> Once the GE14 result
is known, adding income, poverty, inequality, jobs and density cuts the error by at most {best:.1f} pp, and for some results makes it
worse. The GE16 forecast therefore does not use them.</p>
<p><b>Read this first.</b> These figures compare places, not people. Richer seats voting one way does not mean richer people did. Nothing
here shows cause: ethnicity, age and education are not published for seats, and all three are likely to matter.</p>
<h2>Strongest links with vote share</h2><p class='n'>Rank correlation, −1 to 1. The interval comes from resampling whole states. Links
whose interval includes zero are left out.</p>{_table(top)}
<h2>Links that survive every check</h2><p>Comparing seats within the same state, with the other conditions held equal, these point the same
way in all five versions of the analysis and are clear in at least four:</p><ul>{items}</ul>
<h2>Does it help predict?</h2><p>Average error (pp) when predicting GE15 in a state the model has not seen.</p>
{_table(w.reset_index().rename(columns={"outcome_label": "Result"}))}
<h2>Model checks</h2><p class='n'>A worst VIF above about 5 means conditions overlap too much to separate. A Moran p below 0.05 means
neighbouring seats share patterns the model misses, so its ranges are probably too narrow.</p>{_table(checks, 3)}
<h2>Income gap between seats</h2>{_table(q, 1)}<h2>What is missing</h2>{_table(gaps, text=True)}
<p class='n'>Source: Department of Statistics Malaysia via OpenDOSM. Conditions are for 2019 (household survey) and 2021 (labour force,
population), before GE15.</p>"""
    return _page("02_socioeconomic_analysis", "Living conditions and the vote at GE15", body, run)


def studies_report(run):
    v, ctx, use, alt_, tails, td, rg, sp = (_csv(n) for n in ("signals_verdict", "signals_ge16_context", "signals_ge16_usable", "signals_ge16_alternative",
                                                        "shock_vote_tails", "turnout_decomposition", "turnout_roll_growth", "spatial_diagnostics"))
    flips = alt_[alt_["winner"] != alt_["winner_with_signal"]]
    q = v[v["weight"] == .25].set_index("signal")
    s = q.loc["State elections"]
    x = tails[tails["learned_from"] == "Earlier elections only"].pivot(index="target", columns="tails", values="log_loss").reset_index()
    x.columns.name = None
    vt = v[["signal", "weight", "seats", "error_without_pp", "error_with_pp", "elections_improved", "seats_correct_without", "seats_correct_with"]].set_axis(
        ["Signal", "Weight", "Seats", "Error without (pp)", "Error with (pp)", "Elections improved", "Right without", "Right with"], axis=1)
    tt = td[["target", "national_shift_pp", "average_error_pp", "error_if_national_shift_known_pp", "pct_national"]].set_axis(
        ["Tested on", "National change (pp)", "Error (pp)", "Error if national change known (pp)", "Error due to it (%)"], axis=1)
    sx = sp[sp["model"] != "Ordinary"][["outcome_label", "model", "spatial_parameter", "improves_on_ordinary_p", "leftover_moran_p"]].set_axis(
        ["Result", "Model", "Strength", "Better than ordinary (p)", "Pattern left over (p)"], axis=1)
    g = rg.set_index("target")["national_roll_growth_pct"]
    lean, pv, tr, ns = (_csv(n) for n in ("state_election_lean", "pacts_verdict", "pacts_transfer", "pacts_ns_test"))
    bn = lean[(lean["bloc"] == "BN") & lean["source"].str.contains("Johor|Melaka")][["source", "seats", "state_election_pct", "general_election_pct", "overstated_pp"]].set_axis(
        ["State election", "Seats", "BN then (%)", "BN at GE15 (%)", "Overstated (pp)"], axis=1)
    pq = pv[(pv["signal"] == "Left out before | Pact-adjusted") & (pv["weight"] == .25)].iloc[0]
    tq = tr.set_index(["pact_stood_as", "ge15_support"])["to_pact_pct"]
    trt = tr[["pact_stood_as", "ge15_support", "to_pact_pct", "lo95", "hi95"]].set_axis(["Pact stood as", "Support at GE15", "Went to the pact (%)", "Low", "High"], axis=1)
    nst = ns[["method", "average_error_pp", "winners_right", "duns"]].set_axis(["Forecast 2026 from", "Error (pp)", "Winners right", "DUN seats"], axis=1)
    names = ", ".join(html.escape(n[6:]) for n in flips["seat"])
    body = f"""<p class='k'><b>State elections cut past errors on average, but leaned badly towards BN before GE15, so the forecast does not use them. Wider, heavier-tailed ranges are more honest, and
are now in use.</b></p>
<h2>1. State elections and by-elections</h2><p>Where the same blocs stood, giving a state election a quarter of the weight cut the vote-share error from
{s.error_without_pp:.1f} to {s.error_with_pp:.1f} pp across {int(s.seats)} seats, and {int(s.seats_correct_with)} seats were called correctly instead of
{int(s.seats_correct_without)}.</p>{_table(vt)}
<p><b>For GE16 the contests mostly do not match.</b> In {int((ctx["ph_and_bn_both_stood"] == 0).sum())} of {len(ctx)} states that have voted since GE15, PH and BN had a
pact and never faced each other. Only {int(use["seats_comparable"].sum())} seats are comparable. They would change {len(flips)} forecast winner{"" if len(flips) == 1 else "s"}
({names or "none"}). The published forecast is unchanged.</p><p class='n'>The evidence is six state elections. Trying four weights flatters the best one.</p>
<h3>They can lean one way</h3><p>Before GE15, Johor and Melaka overstated BN in every seat. Taken alone they pointed to 23 BN seats there; BN won 9. BN did well in both
again in 2026.</p>{_table(bn, 1)}
<h3>Can pact elections be corrected?</h3><p><b>Not reliably.</b> Splitting the pact's vote by the last general election cut the error from {pq.error_without_pp:.1f} to
{pq.error_with_pp:.1f} pp on {int(pq.seats)} past seats, but called {int(pq.seats_correct_with)} right instead of {int(pq.seats_correct_without)}. The split itself looks wrong: where
PH stood for the pact, about {tq["PH candidate", "BN"]:.0f}% of BN's GE15 support appears to have followed, against {tq["BN candidate", "PH"]:.0f}% of PH's where BN stood.</p>{_table(trt, 0, True)}
<p class='n'>Estimated across polling districts in six states. It describes areas, not people, and assumes supporters behaved and turned out alike everywhere.</p>
<p>Negeri Sembilan is a real test: a pact in 2023, then PH and BN both standing in 2026. Using 2023 made the forecast of 2026 worse.</p>{_table(nst, 1)}
<h2>2. Election shocks</h2><p>The old error model learned its scale from at most three elections, then treated that scale as certain. Allowing for the doubt gives better
chances of winning at both elections that can test it (log loss, lower is better):</p>{_table(x.rename(columns={"target": "Tested on"}), 3)}
<h2>3. Turnout</h2><p>Nearly all of the error is the whole country moving together. If that movement were known, seats could be forecast to within about 3 pp.</p>{_table(tt, 1)}
<p>Growth in the voter roll does not explain it: the roll grew {g["GE13"]:.0f}% before GE13, when turnout rose, and {g["GE15"]:.0f}% before GE15, when it fell.</p>
<h2>4. Neighbouring seats</h2><p>For PH support and turnout, neighbours share patterns the main models miss. The links with poverty and density hold up after allowing
for it. Population density remains the steadiest link with PH and BN support.</p>{_table(sx, 3)}"""
    return _page("06_further_studies", "Can the forecast be improved? Four tests", body, run)


def forecast_report(run):
    nat, seats = _csv("ge16_national"), _csv("ge16_predictions_seats")
    diff = int((seats["winner"] != seats["classifier_winner"]).sum())
    n = nat[nat["vote_share_pct"] >= .5][["bloc", "seats", "vote_share_pct"]].set_axis(["Bloc", "Seats", "Vote share (%)"], axis=1)
    close = seats.sort_values("win_prob").head(20).assign(p=lambda x: x["win_prob"] * 100)[
        ["seat", "state", "winner", "runner_up", "margin", "p"]]
    close.columns = ["Seat", "State", "Forecast", "Runner-up", "Margin (pp)", "Chance (%)"]
    keys = ("share_model_id", "winner_model_id", "turnout_model_id", "boundary_version", "training_period", "predicted_at")
    made = pd.DataFrame([(k.replace("_", " "), str(seats.iloc[0][k])) for k in keys], columns=["Record", "Value"])
    head = ("The seat forecast repeats the GE15 result, because no tested model picks winners better."
            if run["selected"]["share"] == "persistence" else "Experimental forecast.")
    body = f"""<p class='k'><b>{head}</b> {int((seats["win_prob"] < .7).sum())} of 222 seats are toss-ups (under a 70% chance).</p>
<p><b>Before using these numbers:</b> the forecast assumes the same blocs stand in the same seats as at GE15. PAS and Bersatu are kept
together as PN although their split is in dispute. No polls, by-elections or state elections are used. Boundaries are assumed unchanged.</p>
<h2>National forecast</h2>{_table(n, 1)}<h2>The 20 least certain seats</h2>{_table(close, 1)}
<p>A separate classifier names a different winner in {diff} seats.</p><h2>How it was made</h2>{_table(made, text=True)}"""
    return _page("03_ge16_forecast", "GE16 forecast: what past results imply", body, run)


def data_report(run):
    v, reg = _csv("validation_report"), catalogue.source_registry()
    cnt, got = v["result"].value_counts(), reg[reg["status"] == "collected"]
    known = v[v["result"] != "OK"].drop(columns="result").fillna("").rename(columns=str.capitalize)
    src = got.groupby(["category", "source_organisation"]).size().rename("Files").reset_index()
    src.columns = ["Topic", "Organisation", "Files"]
    body = f"""<p class='k'><b>{cnt.get("ERROR", 0)} errors and {cnt.get("REVIEW", 0)} items for review in {len(v)} checks</b> across GE12
to GE15. {cnt.get("INFO", 0)} known conditions are listed below.</p><h2>Known conditions</h2>{_table(known, text=True)}
<h2>All checks</h2>{_table(v.pivot(index="check", columns="election", values="result").reset_index().rename(columns={"check": "Check"}), text=True)}
<h2>Sources</h2><p>{len(got)} of {len(reg)} listed sources have been collected. Full registry: docs/data_dictionary/source_registry.csv.</p>
{_table(src, text=True)}<p class='n'>Election results come mainly from ElectionData.MY, an independent research project. They were checked
against the Election Commission's open list of winners; the Data Reliability page lists the differences.</p>"""
    return _page("04_data_quality", "How reliable is the data?", body, run)


def geography_report(run):
    from .. import features as F
    d = F.comparability_table()
    d = d[d["target_ge"] != 16].assign(boundaries=lambda x: x["comparability"].str.replace("_", " "))
    p = d.pivot_table(index="boundaries", columns="transition", values="code", aggfunc="count", fill_value=0).reset_index()
    low = d[d["comparability"].isin(F.NOT_COMPARABLE)][["transition", "seat", "state", "min_same_code_area_overlap_pct"]]
    low.columns = ["Between", "Seat", "State", "Land in common (%)"]
    body = f"""<p class='k'><b>{len(low)} seats changed too much to compare with the election before.</b> They are left out when models are
trained, and flagged everywhere else.</p><p>Seats are matched by code, then checked by how much land the old and new seats share. Land is a
warning sign only. Votes are never moved between seats by area.</p>
<h2>Seats by how comparable they are</h2>{_table(p.rename(columns={"boundaries": "Boundaries"}), 0)}
<h2>Seats left out of training</h2>{_table(low, 1, True)}
<p class='n'>Where the boundary files came from, and the legal dates they took effect, have not been verified. Low overlap in a coastal
seat can reflect how the sea was drawn.</p>"""
    return _page("05_geography", "Can seats be compared across elections?", body, run)


def run() -> list:
    r = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    return [f(r) for f in (backtest_report, socio_report, forecast_report, data_report, geography_report, studies_report)]
