"""Prediction intervals from past out-of-sample errors, and bootstrap comparison of models.

An interval is the forecast plus or minus the size of error that covered X% of EARLIER backtest errors
(split-conformal style). Its stated level is only nominal: it assumes the next election's errors look like past
ones, and elections are few. So the level actually achieved is measured on elections the interval never saw,
and shown beside the stated one. These are prediction intervals, not confidence intervals or a polling margin of error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C, models as M

LEVELS = [0.8, 0.9]
SHARE_EDGES = [0, 15, 35, 100.01]


MIN_GAIN = 0.05


def simplest_good_enough(metrics: pd.DataFrame, col: str, simple: list) -> str:
    """Pick the best simple rule unless another model earns its complexity: at least 5% less error on average over
    GE13-GE15, AND less error on at least two of the three. Lower `col` is better. Only models tested on all three."""
    p = metrics.pivot(index="model", columns="target", values=col).dropna()
    base = p.loc[simple].mean(axis=1).idxmin()
    rest = p.drop(index=simple)
    ok = rest[(rest.mean(axis=1) <= p.loc[base].mean() * (1 - MIN_GAIN)) & ((rest < p.loc[base]).sum(axis=1) >= 2)]
    return ok.mean(axis=1).idxmin() if len(ok) else base


def _band(x, edges):
    return np.clip(np.searchsorted(edges, np.asarray(x, float), side="right") - 1, 0, len(edges) - 2)


def half_widths(pred, actual, edges=None) -> dict:
    """Conformal quantile of |error| per band of predicted value."""
    pred, err = np.asarray(pred, float), np.abs(np.asarray(pred, float) - np.asarray(actual, float))
    edges = edges or [0, 100.01]
    b = _band(pred, edges)
    out = {"edges": edges}
    for lv in LEVELS:
        qs = []
        for k in range(len(edges) - 1):
            e = err[b == k] if (b == k).sum() >= 30 else err
            qs.append(float(np.quantile(e, min(1.0, np.ceil((len(e) + 1) * lv) / len(e)))))
        out[str(lv)] = qs
    return out


def apply(pred, hw: dict) -> pd.DataFrame:
    pred = np.asarray(pred, float)
    b = _band(pred, hw["edges"])
    out = {}
    for lv in LEVELS:
        w = np.asarray(hw[str(lv)])[b]
        out[f"lo{int(lv * 100)}"], out[f"hi{int(lv * 100)}"] = np.clip(pred - w, 0, 100), np.clip(pred + w, 0, 100)
    return pd.DataFrame(out)


def coverage(preds: pd.DataFrame, model: str, pred_col: str, actual_col: str, edges=None) -> pd.DataFrame:
    """For each election with an earlier backtest: stated versus achieved coverage."""
    p = preds[(preds["model"] == model)].dropna(subset=[actual_col])
    rows = []
    for t in sorted(p["target_ge"].unique()):
        prior, now = p[p["target_ge"] < t], p[p["target_ge"] == t]
        if prior.empty:
            continue
        iv = apply(now[pred_col], half_widths(prior[pred_col], prior[actual_col], edges))
        for lv in LEVELS:
            k = int(lv * 100)
            a = now[actual_col].to_numpy(float)
            rows.append({"model": model, "target": f"GE{t}", "stated_level": lv, "n": len(now),
                         "achieved": float(((a >= iv[f"lo{k}"]) & (a <= iv[f"hi{k}"])).mean()),
                         "mean_width_pp": float((iv[f"hi{k}"] - iv[f"lo{k}"]).mean())})
    return pd.DataFrame(rows)


def accuracy_vs_baseline(preds: pd.DataFrame, baseline: str = "persistence", n: int = 2000) -> pd.DataFrame:
    """Winner-accuracy gap to the baseline with a bootstrap interval. Whole states are resampled, because seats in
    one state move together; resampling seats as if independent would make the interval too narrow."""
    rng = np.random.default_rng(C.RANDOM_SEED)
    hits = []
    for (t, m), g in preds.groupby(["target_ge", "model"]):
        h = (M.winners(g, "pred_share")["winner"] == M.winners(g, "actual_share")["winner"]).rename("hit").reset_index()
        hits.append(h.assign(target_ge=t, model=m, state=h["code"].map(g.drop_duplicates("code").set_index("code")["state"])))
    h = pd.concat(hits)
    rows = []
    for t in [None] + sorted(h["target_ge"].unique()):
        s = h if t is None else h[h["target_ge"] == t]
        w = s.pivot_table(index=["state", "target_ge", "code"], columns="model", values="hit").astype(float)
        states = w.index.get_level_values("state").unique()
        for m in w.columns.drop(baseline):
            d = (w[m] - w[baseline]).groupby(level="state").agg(["sum", "size"]).reindex(states)
            ix = rng.integers(0, len(states), (n, len(states)))
            boot = d["sum"].to_numpy()[ix].sum(1) / d["size"].to_numpy()[ix].sum(1) * 100
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({"target": "All three" if t is None else f"GE{t}", "model": m,
                         "gap_pp": float(d["sum"].sum() / d["size"].sum() * 100), "lo95": lo, "hi95": hi,
                         "clearly_different": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)
