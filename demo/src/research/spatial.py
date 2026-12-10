"""Spatial regression: do the links with living conditions survive once neighbouring seats are allowed to be alike?

Spatial error model   y = Xb + u,  u = lambda W u + e    (neighbours share things the model leaves out)
Spatial lag model     y = rho W y + Xb + e               (neighbours' results move together directly)

W links seats whose boundaries touch, each row summing to 1. Both are fitted by maximum likelihood. Standard errors
come from the likelihood, not from state clusters, so they are not directly comparable with the main regressions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

from . import socio_stats as S

GRID = (-0.95, 0.98)


def weights(codes: list) -> tuple[np.ndarray, np.ndarray]:
    """(row-standardised W, mask of seats that have a neighbour in the sample)"""
    pos = {c: i for i, c in enumerate(codes)}
    nb = S.neighbours()
    nb = nb[nb["a"].isin(pos) & nb["b"].isin(pos)]
    w = np.zeros((len(codes), len(codes)))
    w[nb["a"].map(pos), nb["b"].map(pos)] = 1
    keep = w.sum(axis=1) > 0
    w = w[np.ix_(keep, keep)]
    return w / w.sum(axis=1, keepdims=True), keep


def _ols(y, x):
    b, *_ = np.linalg.lstsq(x, y, rcond=None)
    return b, y - x @ b


def fit(y: np.ndarray, x: np.ndarray, w: np.ndarray, kind: str) -> dict:
    """Maximum likelihood for 'error' or 'lag'. Coefficient covariance is conditional on the spatial parameter for the
    error model; for the lag model it includes the uncertainty in rho (numerical Hessian over rho and b)."""
    n, eig, eye = len(y), np.linalg.eigvals(w).real, np.eye(len(y))

    def parts(r):
        a = eye - r * w
        b, e = _ols(a @ y, a @ x) if kind == "error" else _ols(a @ y, x)
        return b, e, float(e @ e) / n

    def nll(r):
        return 0.5 * n * np.log(parts(r)[2]) - np.log(1 - r * eig).sum()

    r = float(minimize_scalar(nll, bounds=GRID, method="bounded", options={"xatol": 1e-6}).x)
    b, e, s2 = parts(r)
    const = 0.5 * n * (np.log(2 * np.pi) + 1)
    ll, ll0 = -nll(r) - const, -nll(0.0) - const
    a = eye - r * w
    z = a @ x if kind == "error" else x
    info = z.T @ z / s2
    if kind == "lag":  # Ord (1975) information matrix in (b, rho), sigma^2 concentrated out
        g = w @ np.linalg.inv(a)
        gxb = g @ x @ b
        irr = np.trace(g @ g) + np.trace(g.T @ g) + gxb @ gxb / s2 - 2 * np.trace(g) ** 2 / n
        full = np.block([[info, (x.T @ gxb / s2)[:, None]], [(gxb @ x / s2)[None, :], np.array([[irr]])]])
        cov = np.linalg.inv(full)[:-1, :-1]
    else:
        cov = np.linalg.inv(info)
    return {"b": b, "se": np.sqrt(np.diag(cov)), "spatial": r, "loglik": ll, "aic": 2 * (x.shape[1] + 2) - 2 * ll,
            "aic_ols": 2 * (x.shape[1] + 1) - 2 * ll0, "lr_p": float(stats.chi2.sf(max(0, 2 * (ll - ll0)), 1)), "resid": e}


def run() -> dict:
    """Specification B of the main analysis (living conditions + state), refitted three ways."""
    coefs, diags = [], []
    for o in S.MODELLED:
        d = S.analysis_table().dropna(subset=S.REGRESSORS + [o]).reset_index(drop=True)
        w, keep = weights(d["code"].tolist())
        d = d[keep].reset_index(drop=True)
        x = S._design(d, "state", None)
        x = x.loc[:, (x != 0).any()]  # a state whose only seat has no neighbour has been dropped
        y, names = d[o].to_numpy(float), list(x.columns)
        xv = x.to_numpy(float)
        b0, e0 = _ols(y, xv)
        se0 = np.sqrt(np.diag(np.linalg.inv(xv.T @ xv)) * (e0 @ e0) / len(y))
        fits = {"Ordinary": {"b": b0, "se": se0, "resid": e0}, "Spatial error": fit(y, xv, w, "error"), "Spatial lag": fit(y, xv, w, "lag")}
        fits["Ordinary"]["aic"] = fits["Spatial error"]["aic_ols"]
        for m, f in fits.items():
            mi = S.moran(pd.Series(f["resid"], index=d["code"]))
            diags.append({"outcome": o, "outcome_label": S.OUTCOMES[o], "model": m, "seats": len(d), "aic": f["aic"],
                          "spatial_parameter": f.get("spatial"), "improves_on_ordinary_p": f.get("lr_p"), "leftover_moran_i": mi["moran_i"],
                          "leftover_moran_p": mi["p_value"]})
            for v in S.REGRESSORS:
                i = names.index(v)
                coefs.append({"outcome": o, "outcome_label": S.OUTCOMES[o], "model": m, "variable": v, "label": S.REG_LABEL[v],
                              "coef_pp_per_sd": f["b"][i], "lo95": f["b"][i] - 1.96 * f["se"][i], "hi95": f["b"][i] + 1.96 * f["se"][i]})
    c = pd.DataFrame(coefs)
    c["clear"] = (c["lo95"] > 0) | (c["hi95"] < 0)
    return {"spatial_coefficients": c, "spatial_diagnostics": pd.DataFrame(diags)}
