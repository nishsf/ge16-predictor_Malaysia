"""Temporal backtesting: train only on elections before the held-out target.

    GE13 held out: ML trained on GE11->GE12 (Peninsular and Sabah only).
    GE14 held out: ML trained on GE11->GE12 and GE12->GE13.
    GE15 held out: ML trained on GE11->GE12, GE12->GE13 and GE13->GE14.

Metrics are computed on the held-out election's actual results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C, features as F, models as M

TARGETS = [13, 14, 15]
TRAIN_TARGETS = [12] + TARGETS  # GE11->GE12 is used for training only
MODEL_ORDER = list(M.MODEL_FACTORIES)


def training_rows(target_ge: int, exclude_non_comparable: bool = True) -> pd.DataFrame:
    parts = [F.transition(t) for t in TRAIN_TARGETS if t < target_ge]
    if not parts:
        return pd.DataFrame()
    tr = pd.concat(parts, ignore_index=True)
    tr = tr[tr["has_vote_data"] & tr["actual_share"].notna()]
    if exclude_non_comparable:
        tr = tr[~tr["comparability"].isin(F.NOT_COMPARABLE)]
    return tr


def evaluable(model: M.BaseModel, target_ge: int) -> tuple[bool, str]:
    if model.needs_lag2 and target_ge - 2 not in C.LAG_ELECTIONS:
        return False, f"needs GE{target_ge - 2}, not in the data"
    if model.needs_training and target_ge - 1 <= C.LAG_ELECTIONS[0]:
        return False, "no earlier labelled transition to train on"
    return True, ""


def predict_target(name: str, target_ge: int) -> pd.DataFrame | None:
    model = M.make(name)
    ok, _ = evaluable(model, target_ge)
    if not ok:
        return None
    test = F.transition(target_ge)
    test = test[test["has_vote_data"]].copy()
    if model.needs_training:
        model.fit(training_rows(target_ge))
    test["pred_share"] = model.predict(test).to_numpy()
    test["model"] = name
    return test


def score(pred: pd.DataFrame) -> dict:
    p = pred.dropna(subset=["actual_share"])
    err = p["pred_share"] - p["actual_share"]
    w_pred = M.winners(p, "pred_share")
    w_act = M.winners(p, "actual_share")
    seats = w_pred.add_suffix("_pred").join(w_act.add_suffix("_act"))
    acc = (seats["winner_pred"] == seats["winner_act"]).mean()
    pc = seats["winner_pred"].value_counts()
    ac = seats["winner_act"].value_counts()
    allb = pc.index.union(ac.index)
    seat_err = (pc.reindex(allb, fill_value=0) - ac.reindex(allb, fill_value=0)).abs().sum() / 2
    big = p[p["lin_national_share"] >= 5]
    return {
        "rows": len(p), "seats": len(seats),
        "share_mae_pp": float(err.abs().mean()), "share_rmse_pp": float(np.sqrt((err ** 2).mean())),
        "share_mae_major_pp": float((big["pred_share"] - big["actual_share"]).abs().mean()) if len(big) else np.nan,
        "winner_accuracy": float(acc), "seats_misallocated": float(seat_err),
        "margin_mae_pp": float((seats["margin_pred"] - seats["margin_act"]).abs().mean()),
    }


def run_backtests() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (metrics, predictions, metrics by comparability class)."""
    metrics, preds, by_class = [], [], []
    for t in TARGETS:
        for name in MODEL_ORDER:
            model = M.make(name)
            ok, why = evaluable(model, t)
            row = {"target": f"GE{t}", "target_ge": t, "model": name, "model_label": model.label,
                   "trained_on": ", ".join(f"GE{s}->GE{s + 1}" for s in range(11, t - 1)) if model.needs_training else "not trained"}
            if not ok:
                metrics.append({**row, "status": f"not evaluable: {why}"})
                continue
            p = predict_target(name, t)
            metrics.append({**row, "status": "evaluated", "n_train_rows": len(training_rows(t)) if model.needs_training else 0,
                            **score(p)})
            preds.append(p)
            for cls, g in p.groupby("comparability"):
                by_class.append({"target": f"GE{t}", "model": name, "comparability": cls, **score(g)})
    return pd.DataFrame(metrics), pd.concat(preds, ignore_index=True), pd.DataFrame(by_class)


def seat_totals(pred: pd.DataFrame) -> pd.DataFrame:
    """Predicted vs actual seats won by bloc, for each (target, model)."""
    rows = []
    for (t, m), g in pred.groupby(["target_ge", "model"]):
        wp = M.winners(g, "pred_share")["winner"].value_counts()
        wa = M.winners(g, "actual_share")["winner"].value_counts()
        for b in wp.index.union(wa.index):
            rows.append({"target_ge": t, "model": m, "bloc": b, "predicted_seats": int(wp.get(b, 0)),
                         "actual_seats": int(wa.get(b, 0))})
    return pd.DataFrame(rows)


def select_model(metrics: pd.DataFrame) -> str:
    """Pick the model with the best mean winner accuracy over the GE13, GE14 and GE15 tests
    (vote-share MAE breaks ties). Only models evaluable on all three are eligible.
    Note: the selection uses the same held-out elections it is judged on, so the
    selected model's backtest scores are optimistic by construction."""
    ev = metrics[(metrics["status"] == "evaluated") & metrics["target_ge"].isin(TARGETS)]
    agg = ev.groupby("model").agg(n=("target_ge", "nunique"), acc=("winner_accuracy", "mean"),
                                  mae=("share_mae_pp", "mean"))
    agg = agg[agg["n"] == len(TARGETS)].sort_values(["acc", "mae"], ascending=[False, True])
    return agg.index[0]
