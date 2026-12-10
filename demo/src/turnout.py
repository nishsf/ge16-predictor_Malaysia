"""Turnout modelling on the one definition that is valid for GE12-GE15.

Observation = in-person turnout of a seat (ballots issued / registered voters
over ordinary and early-voting streams). Excluded, with reasons recorded:
  * postal streams: voters_total is 0 (no denominator) in all four elections;
  * walkover seats (GE12: 8 seats with no poll): no ballots, turnout undefined.
Electorate growth is NOT a feature: the GE16 electoral roll is not in the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C, features as F, loader

TURNOUT_FEATURES = ["src_turnout", "src_state_turnout", "src_national_turnout", "region_sabah", "region_sarawak",
                    "boundary_changed"]


def turnout_panel() -> pd.DataFrame:
    t = loader.seat_turnout().copy()
    t["valid_obs"] = t["turnout_valid"]
    return t


def _agg_turnout(t: pd.DataFrame, by: list[str]) -> pd.Series:
    v = t[t["turnout_valid"]]
    g = v.groupby(by)[["ballots_inperson", "electorate_inperson"]].sum()
    return g["ballots_inperson"] / g["electorate_inperson"] * 100


def turnout_transition(target_ge: int) -> pd.DataFrame:
    t = turnout_panel()
    s = target_ge - 1
    src = t[t["ge"] == s].set_index("code")
    base = t[t["ge"] == (15 if target_ge == F.FUTURE_GE else target_ge)][["code", "seat", "state", "region",
                                                                           "turnout_inperson", "turnout_valid",
                                                                           "electorate_inperson"]].copy()
    if target_ge == F.FUTURE_GE:
        base["turnout_inperson"] = np.nan
    base = base.rename(columns={"turnout_inperson": "actual_turnout", "turnout_valid": "target_valid"})
    base["target_ge"] = target_ge
    base["src_turnout"] = base["code"].map(src["turnout_inperson"])
    base["src_valid"] = base["code"].map(src["turnout_valid"]).eq(True)
    st = _agg_turnout(t[t["ge"] == s], ["state"])
    base["src_state_turnout"] = base["state"].map(st)
    base["src_national_turnout"] = float(_agg_turnout(t[t["ge"] == s], ["ge"]).iloc[0])
    if s - 1 in C.ELECTIONS:
        base["src2_national_turnout"] = float(_agg_turnout(t[t["ge"] == s - 1], ["ge"]).iloc[0])
    else:
        base["src2_national_turnout"] = np.nan
    base["src_turnout"] = base["src_turnout"].where(base["src_valid"], base["src_state_turnout"])
    base["region_sabah"] = (base["region"] == "Sabah").astype(int)
    base["region_sarawak"] = (base["region"] == "Sarawak").astype(int)
    base["comparability"] = [F.comparability(c, r, s, target_ge) for c, r in zip(base["code"], base["region"])]
    base["boundary_changed"] = base["comparability"].str.startswith("redelineated").astype(int)
    return base


def _ridge():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def predict(model: str, target_ge: int) -> pd.Series | None:
    d = turnout_transition(target_ge)
    if model == "persistence":
        return d["src_turnout"]
    if model == "national_change":
        if d["src2_national_turnout"].isna().all():
            return None
        return d["src_turnout"] + (d["src_national_turnout"] - d["src2_national_turnout"])
    if model == "ridge":
        train = pd.concat([turnout_transition(t) for t in [13, 14, 15] if t < target_ge], ignore_index=True) \
            if target_ge > 13 else pd.DataFrame()
        if train.empty:
            return None
        train = train[train["target_valid"] & train["src_valid"]]
        m = _ridge().fit(train[TURNOUT_FEATURES].to_numpy(float), train["actual_turnout"].to_numpy(float))
        return pd.Series(m.predict(d[TURNOUT_FEATURES].to_numpy(float)), index=d.index)
    raise ValueError(model)


TURNOUT_MODELS = {"persistence": "Persistence (previous turnout)",
                  "national_change": "National change continuation",
                  "ridge": "Ridge regression (ML)"}


def backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, preds = [], []
    for t in [13, 14, 15]:
        d = turnout_transition(t)
        for m, label in TURNOUT_MODELS.items():
            p = predict(m, t)
            if p is None:
                metrics.append({"target": f"GE{t}", "model": m, "model_label": label, "status": "not evaluable"})
                continue
            ok = d["target_valid"] & d["src_valid"]
            e = (p - d["actual_turnout"])[ok]
            metrics.append({"target": f"GE{t}", "model": m, "model_label": label, "status": "evaluated",
                            "seats": int(ok.sum()), "excluded_seats": int((~ok).sum()),
                            "mae_pp": float(e.abs().mean()), "bias_pp": float(e.mean()),
                            "rmse_pp": float(np.sqrt((e ** 2).mean()))})
            preds.append(d.assign(model=m, pred_turnout=p, evaluated=ok))
    return pd.DataFrame(metrics), pd.concat(preds, ignore_index=True)


def select_model() -> str:
    """Lowest mean MAE over the GE14 and GE15 backtests (models evaluable on both)."""
    m, _ = backtest()
    ev = m[(m["status"] == "evaluated") & m["target"].isin(["GE14", "GE15"])]
    agg = ev.groupby("model").agg(n=("target", "nunique"), mae=("mae_pp", "mean"))
    return agg[agg["n"] == 2].sort_values("mae").index[0]


def forecast_ge16(model: str | None = None) -> pd.DataFrame:
    model = model or select_model()
    d = turnout_transition(F.FUTURE_GE)
    d["pred_turnout"] = predict(model, F.FUTURE_GE).clip(0, 100)
    d["turnout_model"] = model
    d["electorate_basis"] = "GE15 in-person electorate (GE16 roll not in data)"
    return d
