"""Socioeconomic statistics: aggregate associations between seat conditions and election results.

Everything here is ECOLOGICAL: it compares places, not people. A positive association between income and a
bloc's vote share says richer SEATS gave that bloc more votes; it does not say richer PEOPLE did (the
ecological fallacy). Nothing is causal: ethnicity, age and education are not measured at seat level, so they
are omitted confounders in every model below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import blocs, config as C, features as F, loader
from . import socio_data as D

REG_LABEL = {"log_income": "Median income (log)", "poverty_log": "Poverty (log)", "gini": "Inequality (Gini)",
             "unemployment": "Unemployment", "participation": "Labour participation",
             "log_density": "Population density (log)", "noncitizen": "Non-citizen share"}
REGRESSORS = list(REG_LABEL)
BLOCS = ["PH", "PN", "BN"]
OUTCOMES = {"share_PH": "PH vote share", "share_PN": "PN vote share", "share_BN": "BN vote share",
            "turnout": "Turnout (full roll)", "turnout_change": "Change in turnout from GE14",
            "margin": "Winning margin"}
MODELLED = ["share_PH", "share_PN", "share_BN", "turnout"]


@loader.cached_frame
def analysis_table(strict: bool = True) -> pd.DataFrame:
    """GE15 outcomes beside pre-election (strict) or same-year conditions. One row per seat."""
    p, _ = D.panel(2022, strict=strict)
    d = p.set_index("code")
    r, tr = blocs.seat_bloc_results(15), F.transition(15)
    winner = r.drop_duplicates("code").set_index("code")["winner_bloc"]
    for b in BLOCS:
        d[f"share_{b}"] = r[r["bloc"] == b].set_index("code")["share"]
        d[f"lag_{b}"] = tr[tr["bloc"] == b].set_index("code")["lin_share"]
        d[f"won_{b}"] = (winner.reindex(d.index) == b).astype(float)
    t = loader.seat_total_turnout()
    d["turnout"] = t[t["ge"] == 15].set_index("code")["turnout_total"]
    d["lag_turnout"] = t[t["ge"] == 14].set_index("code")["turnout_total"]
    d["turnout_change"] = d["turnout"] - d["lag_turnout"]
    d["margin"] = F.seat_context(15)["margin_pct"]
    d["valid_votes"] = loader.load_seats(15).set_index("code")["total_valid_votes"]
    d["log_income"], d["log_density"] = np.log(d["income_median"]), np.log(d["density"])
    d["poverty_log"] = np.log1p(d["poverty"])
    d["density_band"] = pd.qcut(d["density"], 3, labels=["Low density", "Medium density", "High density"]).astype(str)
    return d.reset_index()


# ------------------------------------------------------------------ description
def descriptives() -> pd.DataFrame:
    d = D.long_table()
    rows = []
    for (v, y), g in d.groupby(["variable", "year"]):
        x = g["value"]
        q1, q3 = x.quantile(.25), x.quantile(.75)
        rows.append({"variable": v, "label": D.LABEL[v], "unit": D.UNIT[v], "year": y, "seats": int(x.notna().sum()),
                     "missing": int(x.isna().sum()), "mean": x.mean(), "sd": x.std(), "min": x.min(),
                     "median": x.median(), "max": x.max(),
                     "extreme_seats": int(((x < q1 - 3 * (q3 - q1)) | (x > q3 + 3 * (q3 - q1))).sum())})
    return pd.DataFrame(rows)


def state_profile() -> pd.DataFrame:
    g = D.long_table().groupby(["state", "variable", "year"]).agg(
        seats=("value", "size"), median_seat=("value", "median"), low=("value", "min"), high=("value", "max")).reset_index()
    g["label"], g["unit"] = g["variable"].map(D.LABEL), g["variable"].map(D.UNIT)
    return g


def regional_inequality() -> pd.DataFrame:
    """How much of the spread in seat median income lies between states rather than within them
    (population-weighted variance of log income)."""
    d = D.long_table()
    pop = d[d["variable"] == "population"].sort_values("year").groupby("code")["value"].last()
    rows = []
    for y, g in d[d["variable"] == "income_median"].groupby("year"):
        g = g.assign(w=g["code"].map(pop), x=np.log(g["value"]))
        mu = np.average(g["x"], weights=g["w"])
        between = sum(s["w"].sum() * (np.average(s["x"], weights=s["w"]) - mu) ** 2 for _, s in g.groupby("state"))
        total = (g["w"] * (g["x"] - mu) ** 2).sum()
        rows.append({"year": y, "poorest_seat_rm": g["value"].min(), "richest_seat_rm": g["value"].max(),
                     "ratio_p90_p10": g["value"].quantile(.9) / g["value"].quantile(.1),
                     "between_states_pct": between / total * 100})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ correlation
def correlations(n_boot: int = 1000) -> pd.DataFrame:
    """Pearson and Spearman, with a 95% interval from resampling whole STATES, and p-values adjusted for the
    number of tests (Benjamini-Hochberg). The p-values treat seats as independent, so the interval is the
    safer guide."""
    d = analysis_table()
    rng = np.random.default_rng(C.RANDOM_SEED)
    states = d["state"].unique()
    idx = {s: np.flatnonzero(d["state"] == s) for s in states}
    draws = [np.concatenate([idx[s] for s in rng.choice(states, len(states))]) for _ in range(n_boot)]
    rows = []
    for o in OUTCOMES:
        for v in D.SEAT_VARS:
            x, y = d[v].to_numpy(float), d[o].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            rx, ry = stats.rankdata(np.where(ok, x, 0)), stats.rankdata(np.where(ok, y, 0))
            rx[ok], ry[ok] = stats.rankdata(x[ok]), stats.rankdata(y[ok])
            boot = [np.corrcoef(rx[k], ry[k])[0, 1] for k in (ix[ok[ix]] for ix in draws) if len(k) > 20]
            lo, hi = np.nanquantile(boot, [.025, .975])
            sp = stats.spearmanr(x[ok], y[ok])
            rows.append({"outcome": o, "outcome_label": OUTCOMES[o], "variable": v, "label": D.LABEL[v],
                         "seats": int(ok.sum()), "pearson": stats.pearsonr(x[ok], y[ok]).statistic,
                         "spearman": sp.statistic, "spearman_lo95": lo, "spearman_hi95": hi, "p_raw": sp.pvalue})
    out = pd.DataFrame(rows)
    out["p_adjusted"] = stats.false_discovery_control(out["p_raw"].to_numpy(float))
    out["interval_excludes_zero"] = (out["spearman_lo95"] > 0) | (out["spearman_hi95"] < 0)
    return out


# ------------------------------------------------------------------ spatial
@loader.cached_frame
def neighbours() -> pd.DataFrame:
    """Pairs of seats whose GE15 boundaries touch."""
    import geopandas as gpd

    parts = [loader.load_boundaries(r, C.DELIMITATION[r][15])[["code", "geometry"]].to_crs(D.EQUAL_AREA)
             for r in ["Peninsular", "Sabah", "Sarawak"]]
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=D.EQUAL_AREA)
    g["geometry"] = g.geometry.simplify(20).buffer(50)  # closes sliver gaps between adjacent polygons
    j = gpd.sjoin(g, g, predicate="intersects")
    j = j[j["code_left"] != j["code_right"]][["code_left", "code_right"]].drop_duplicates()
    return j.rename(columns={"code_left": "a", "code_right": "b"}).reset_index(drop=True)


def moran(values: pd.Series, n_perm: int = 999) -> dict:
    """Moran's I of a seat-indexed series: touching seats, row-standardised, permutation p-value."""
    v = values.dropna()
    nb = neighbours()
    nb = nb[nb["a"].isin(v.index) & nb["b"].isin(v.index)]
    v = v[v.index.isin(nb["a"])]  # seats with no neighbour (islands) carry no spatial information
    pos = {c: i for i, c in enumerate(v.index)}
    a, b = nb["a"].map(pos).to_numpy(), nb["b"].map(pos).to_numpy()
    w = 1 / np.bincount(a, minlength=len(v))[a]
    z = (v - v.mean()).to_numpy(float)

    def stat(x):
        return float((w * x[a] * x[b]).sum() / (x ** 2).sum())  # row-standardised, so n/S0 = 1

    obs, rng = stat(z), np.random.default_rng(C.RANDOM_SEED)
    sim = np.array([stat(rng.permutation(z)) for _ in range(n_perm)])
    p = (1 + (np.abs(sim - sim.mean()) >= abs(obs - sim.mean())).sum()) / (n_perm + 1)
    return {"moran_i": obs, "expected": -1 / (len(v) - 1), "p_value": float(p), "seats": len(v)}


# ------------------------------------------------------------------ regression
SPECS = {"A": ("Conditions + region", "region", False), "B": ("Conditions + state", "state", False),
         "C": ("Conditions + state + result at GE14", "state", True)}


def _z(x: pd.DataFrame) -> pd.DataFrame:
    return (x - x.mean()) / x.std()


def _lag(outcome: str) -> str:
    return "lag_turnout" if outcome == "turnout" else outcome.replace("share_", "lag_")


def _design(d: pd.DataFrame, controls: str, lag: str | None) -> pd.DataFrame:
    x = _z(d[REGRESSORS + ([lag] if lag else [])].astype(float))
    x = x.join(pd.get_dummies(d[controls], prefix="fe", drop_first=True).astype(float))
    x.insert(0, "const", 1.0)
    return x


def _fit(d, outcome, controls, lag, weights=None):
    import statsmodels.api as sm

    x = _design(d, controls, lag)
    m = sm.OLS(d[outcome], x) if weights is None else sm.WLS(d[outcome], x, weights=weights)
    return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["state"])[0]}, use_t=True), x


def regressions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """OLS with errors clustered by state. Coefficient = pp of outcome per 1 SD of the condition."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    coefs, diags = [], []
    for o in MODELLED:
        for key, (label, controls, use_lag) in SPECS.items():
            lag = _lag(o) if use_lag else None
            d = analysis_table().dropna(subset=REGRESSORS + [o] + ([lag] if lag else [])).reset_index(drop=True)
            r, x = _fit(d, o, controls, lag)
            hc1, ci = sm.OLS(d[o], x).fit(cov_type="HC1"), r.conf_int()
            vif = {v: variance_inflation_factor(x.to_numpy(), x.columns.get_loc(v)) for v in REGRESSORS + ([lag] if lag else [])}
            for v in vif:
                coefs.append({"outcome": o, "outcome_label": OUTCOMES[o], "spec": key, "spec_label": label,
                              "variable": v, "label": REG_LABEL.get(v, "Result at GE14"),
                              "coef_pp_per_sd": r.params[v], "lo95": ci.loc[v, 0], "hi95": ci.loc[v, 1],
                              "p_cluster": r.pvalues[v], "p_robust": hc1.pvalues[v], "vif": vif[v]})
            mi = moran(pd.Series(r.resid.to_numpy(), index=d["code"]))
            diags.append({"outcome": o, "outcome_label": OUTCOMES[o], "spec": key, "spec_label": label,
                          "seats": len(d), "state_clusters": d["state"].nunique(), "r2": r.rsquared,
                          "r2_adj": r.rsquared_adj, "max_vif": max(vif[v] for v in REGRESSORS),
                          "breusch_pagan_p": het_breuschpagan(r.resid, x.to_numpy())[1],
                          "jarque_bera_p": float(stats.jarque_bera(r.resid).pvalue),
                          "residual_moran_i": mi["moran_i"], "residual_moran_p": mi["p_value"]})
    return pd.DataFrame(coefs), pd.DataFrame(diags)


def robustness() -> pd.DataFrame:
    """Does each association survive reasonable changes to the analysis? (Specification B.)"""
    rows = []
    base, late = analysis_table(True), analysis_table(False)
    variants = {"Main (pre-election data)": (base, None), "2022 conditions instead": (late, None),
                "Weighted by votes": (base, "valid_votes"),
                "Peninsular only": (base[base["region"] == "Peninsular"], None),
                "Without densest 10%": (base[base["density"] < base["density"].quantile(.9)], None)}
    for o in MODELLED:
        for name, (d, w) in variants.items():
            d = d.dropna(subset=REGRESSORS + [o]).reset_index(drop=True)
            r, _ = _fit(d, o, "state", None, None if w is None else d[w])
            for v in REGRESSORS:
                rows.append({"outcome": o, "outcome_label": OUTCOMES[o], "variant": name, "variable": v,
                             "label": REG_LABEL[v], "coef_pp_per_sd": r.params[v], "p_cluster": r.pvalues[v],
                             "seats": len(d)})
    t, k = pd.DataFrame(rows), ["outcome", "variable"]
    g = t.groupby(k)
    sign = g["coef_pp_per_sd"].agg(lambda s: bool((s > 0).all() or (s < 0).all())).rename("same_sign_everywhere")
    sig = g["p_cluster"].agg(lambda s: int((s < .05).sum())).rename("variants_p_below_05")
    return t.join(sign, on=k).join(sig, on=k)


def logistic() -> pd.DataFrame:
    """Odds of each bloc winning a Peninsular seat, by conditions (clustered errors). Sabah and Sarawak are left
    out: these blocs win too few seats there to estimate anything."""
    import statsmodels.api as sm

    rows = []
    for b in BLOCS:
        d = analysis_table().dropna(subset=REGRESSORS + [f"share_{b}"])
        d = d[d["region"] == "Peninsular"].reset_index(drop=True)
        x = sm.add_constant(_z(d[REGRESSORS].astype(float)))
        r = sm.Logit(d[f"won_{b}"], x).fit(disp=0, maxiter=200, cov_type="cluster",
                                           cov_kwds={"groups": pd.factorize(d["state"])[0]})
        ci = r.conf_int()
        for v in REGRESSORS:
            rows.append({"outcome": f"{b} wins", "variable": v, "label": REG_LABEL[v], "seats": len(d),
                         "wins": int(d[f"won_{b}"].sum()), "odds_ratio_per_sd": np.exp(r.params[v]),
                         "lo95": np.exp(ci.loc[v, 0]), "hi95": np.exp(ci.loc[v, 1]), "p": r.pvalues[v],
                         "pseudo_r2": r.prsquared, "converged": bool(r.mle_retvals["converged"])})
    return pd.DataFrame(rows)


def added_value() -> pd.DataFrame:
    """Do conditions improve a prediction of GE15 that already knows the GE14 result?

    Leave-one-state-out: each state is predicted from the others. This is NOT an out-of-time test; no earlier
    election has seat-level conditions, so one is impossible."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = []
    for o in MODELLED:
        lag = _lag(o)
        d = analysis_table().dropna(subset=REGRESSORS + [o, lag]).reset_index(drop=True)
        sets = {"GE14 result only": [lag], "Conditions only": REGRESSORS, "GE14 result + conditions": [lag] + REGRESSORS}
        for name, cols in sets.items():
            X = np.column_stack([d[cols].to_numpy(float), d["region"] == "Sabah", d["region"] == "Sarawak"])
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
            p = cross_val_predict(m, X, d[o], groups=d["state"], cv=LeaveOneGroupOut())
            sse = ((p - d[o]) ** 2).sum()
            rows.append({"outcome": o, "outcome_label": OUTCOMES[o], "inputs": name, "seats": len(d),
                         "mae_pp": float(np.abs(p - d[o]).mean()),
                         "r2": float(1 - sse / ((d[o] - d[o].mean()) ** 2).sum())})
    return pd.DataFrame(rows)


def turnout_age() -> pd.DataFrame:
    """State turnout beside state age structure, GE12-GE15. Descriptive only."""
    t = loader.seat_total_turnout().dropna(subset=["turnout_total"])
    t = t[t["ge"].isin(C.ELECTIONS)].groupby(["ge", "state"])[["ballots", "roll"]].sum().reset_index()
    t["turnout"] = t["ballots"] / t["roll"] * 100
    t["year"] = t["ge"].map(lambda g: int(C.ELECTION_DATES[g][:4]))
    return t.merge(D.state_age(), on=["state", "year"])


def run() -> dict:
    coefs, diags = regressions()
    table = analysis_table()
    keyed = table.set_index("code")
    mor = pd.DataFrame([{"variable": v, "label": D.LABEL.get(v, OUTCOMES.get(v, REG_LABEL.get(v))), **moran(keyed[v])}
                        for v in ["income_median", "poverty", "gini", "unemployment", "log_density", *OUTCOMES]])
    return {"descriptives": descriptives(), "state_profile": state_profile(),
            "regional_inequality": regional_inequality(), "correlations": correlations(),
            "regression_coefficients": coefs, "regression_diagnostics": diags, "robustness": robustness(),
            "logistic": logistic(), "added_value": added_value(), "moran": mor, "turnout_age": turnout_age(),
            "temporal": D.temporal_table(), "dictionary": D.dictionary(), "gaps": D.GAPS, "analysis_table": table}
