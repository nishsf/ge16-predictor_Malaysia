"""Turnout regression on FULL-ROLL turnout: every ballot issued (ordinary, early, postal) over the seat's roll.

Postal channels carry no voter count of their own, so channel-level turnout is undefined for them; their voters
are in the seat roll, so the seat-level ratio is valid. Seats won without a poll are excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C, features as F, loader

FEATURES = ["src_turnout", "src_state_turnout", "src_national_turnout", "log_src_roll", "src_margin",
            "region_sabah", "region_sarawak", "boundary_changed"]
TARGETS = [13, 14, 15]


def _agg(t, by=None):
    v = t.dropna(subset=["turnout_total"])
    if by is None:
        return v["ballots"].sum() / v["roll"].sum() * 100
    g = v.groupby(by)[["ballots", "roll"]].sum()
    return g["ballots"] / g["roll"] * 100


@loader.cached_frame
def transition(target_ge: int) -> pd.DataFrame:
    t = loader.seat_total_turnout()
    s = target_ge - 1
    for g, regions in C.HISTORY_EXCLUDED_REGIONS.items():
        t = t[~((t["ge"] == g) & t["state"].isin(regions))]
    src = t[t["ge"] == s].set_index("code")
    frame_ge = 15 if target_ge == F.FUTURE_GE else target_ge
    d = t[t["ge"] == frame_ge][["code", "seat", "state", "roll", "turnout_total"]].copy()
    d["actual"] = np.nan if target_ge == F.FUTURE_GE else d["turnout_total"]
    d["region"] = d["state"].map(C.region_of)
    d = d[d["code"].isin(src.index)].reset_index(drop=True)
    st = _agg(t[t["ge"] == s], "state")
    d["src_state_turnout"] = d["state"].map(st)
    d["src_national_turnout"] = _agg(t[t["ge"] == s])
    d["src_valid"] = d["code"].map(src["turnout_total"]).notna()
    d["src_turnout"] = d["code"].map(src["turnout_total"]).fillna(d["src_state_turnout"])
    d["log_src_roll"] = np.log(d["code"].map(src["roll"]))
    d["log_src_roll"] = d["log_src_roll"].fillna(d["log_src_roll"].median())
    d["src_margin"] = d["code"].map(F.seat_context(s)["margin_pct"])
    d["src_margin"] = d["src_margin"].fillna(d["src_margin"].median())
    d["region_sabah"] = (d["region"] == "Sabah").astype(int)
    d["region_sarawak"] = (d["region"] == "Sarawak").astype(int)
    d["comparability"] = [F.comparability(c, r, s, target_ge) for c, r in zip(d["code"], d["region"])]
    d["boundary_changed"] = d["comparability"].str.startswith("redelineated").astype(int)
    # National turnout needs the same seats at both elections, so a changing set of seats is not read as a trend.
    d["national_change"] = 0.0
    if s - 1 in C.LAG_ELECTIONS:
        older = t[t["ge"] == s - 1].set_index("code")["turnout_total"]
        both = src["turnout_total"].to_frame("a").join(older.rename("b")).dropna()
        d["national_change"] = float((both["a"] - both["b"]).mean())
    d["target_ge"] = target_ge
    return d


def train_rows(target_ge: int) -> pd.DataFrame:
    tr = pd.concat([transition(t) for t in [12, 13, 14, 15] if t < target_ge], ignore_index=True)
    return tr[tr["actual"].notna() & tr["src_valid"] & ~tr["comparability"].isin(F.NOT_COMPARABLE)]


def _estimators():
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    s = C.RANDOM_SEED
    return {
        "linear": ("Linear regression", make_pipeline(StandardScaler(), LinearRegression())),
        "ridge": ("Ridge regression", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))),
        "rf": ("Random forest", RandomForestRegressor(n_estimators=400, min_samples_leaf=8, random_state=s, n_jobs=-1)),
        "xgb": ("XGBoost", XGBRegressor(n_estimators=200, learning_rate=0.04, max_depth=3, min_child_weight=10,
                                        subsample=0.8, reg_lambda=5, random_state=s)),
        "lgbm": ("LightGBM", LGBMRegressor(n_estimators=200, learning_rate=0.04, num_leaves=8, min_child_samples=20,
                                           random_state=s, verbose=-1, deterministic=True, force_row_wise=True)),
        "cat": ("CatBoost", CatBoostRegressor(iterations=300, learning_rate=0.04, depth=4, random_seed=s,
                                              verbose=False, allow_writing_files=False)),
    }


LABELS = {"persistence": "Persistence (previous turnout)", "national_change": "National change continuation",
          "state_mean": "State average at previous election"}
ORDER = list(LABELS) + ["linear", "ridge", "rf", "xgb", "lgbm", "cat"]


class TurnoutModel:
    def __init__(self, key):
        self.key, self.features = key, FEATURES
        self.label, self.estimator = (LABELS[key], None) if key in LABELS else _estimators()[key]

    def fit(self, train):
        if self.estimator is not None:
            self.estimator.fit(train[FEATURES].to_numpy(float), train["actual"].to_numpy(float))
        self.n_train_ = len(train) if self.estimator is not None else 0
        return self

    def predict(self, d):
        if self.key == "persistence":
            p = d["src_turnout"]
        elif self.key == "national_change":
            p = d["src_turnout"] + d["national_change"]
        elif self.key == "state_mean":
            p = d["src_state_turnout"]
        else:
            p = self.estimator.predict(d[FEATURES].to_numpy(float))
        return np.clip(np.asarray(p, float), 0, 100)


def backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, preds = [], []
    for t in TARGETS:
        d = transition(t)
        d = d[d["actual"].notna() & d["src_valid"]]
        tr = train_rows(t)
        for key in ORDER:
            m = TurnoutModel(key).fit(tr)
            p = d[["code", "seat", "state", "region", "actual", "target_ge"]].assign(model=key, pred=m.predict(d))
            e = p["pred"] - p["actual"]
            rows.append({"target": f"GE{t}", "model": key, "model_label": m.label, "n_train_rows": m.n_train_,
                         "seats": len(p), "mae_pp": float(e.abs().mean()), "rmse_pp": float(np.sqrt((e ** 2).mean())),
                         "bias_pp": float(e.mean())})
            preds.append(p)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def select(metrics: pd.DataFrame) -> str:
    from .intervals import simplest_good_enough
    return simplest_good_enough(metrics, "mae_pp", list(LABELS))
