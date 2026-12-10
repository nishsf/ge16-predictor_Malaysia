"""Empirical uncertainty from out-of-sample backtest errors, and a calibration check.

Error model (estimated only from backtests whose target precedes the
election being forecast):
    actual = predicted + heavy-tailed bloc-wide shift (shared by all seats of a bloc in one
             election) + seat-level noise (scale depends on the predicted-share band)
Win probabilities come from Monte Carlo draws of both terms, followed by
renormalisation within each seat. The bloc-wide term is what makes seat
outcomes correlated; it is estimated from very few elections, so the
probabilities are experimental. Calibration is checked on GE15 using error
scales learned from the GE14 backtest only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C, models as M

MAJOR_SHARE = 5.0  # blocs with >= 5% national lineage share estimate the bloc-wide term
# Seat noise is heteroscedastic: its scale is estimated separately by predicted-share band.
SHARE_BANDS = [0, 5, 15, 30, 50, 100.01]


def _band(share) -> np.ndarray:
    return np.clip(np.searchsorted(SHARE_BANDS, np.asarray(share, float), side="right") - 1, 0, len(SHARE_BANDS) - 2)


def error_scales(pred: pd.DataFrame) -> dict:
    p = pred.dropna(subset=["actual_share"]).copy()
    p["resid"] = p["actual_share"] - p["pred_share"]
    major = p[p["lin_national_share"] >= MAJOR_SHARE]
    shifts = major.groupby(["target_ge", "bloc"])["resid"].mean()
    p["resid_within"] = p["resid"] - p.groupby(["target_ge", "bloc"])["resid"].transform("mean")
    overall = float(p["resid_within"].std(ddof=1))
    p["band"] = _band(p["pred_share"])
    by_band = p.groupby("band")["resid_within"].agg(["std", "size"])
    sig_band = [float(by_band.loc[b, "std"]) if b in by_band.index and by_band.loc[b, "size"] >= 20 else overall
                for b in range(len(SHARE_BANDS) - 1)]
    return {
        "sigma_bloc": float(np.sqrt((shifts ** 2).mean())) if len(shifts) else 0.0,
        "sigma_seat": overall,
        "sigma_seat_by_band": sig_band,
        "share_bands": SHARE_BANDS,
        "shift_df": int(p["target_ge"].nunique()),
        "n_bloc_shifts": int(len(shifts)), "n_rows": int(len(p)),
        "source_targets": sorted(int(t) for t in p["target_ge"].unique()),
    }


def seat_sigma(share, scales: dict) -> np.ndarray:
    if "sigma_seat_by_band" not in scales:
        return np.full(len(np.asarray(share)), scales["sigma_seat"])
    return np.asarray(scales["sigma_seat_by_band"])[_band(share)]


def _shift_draws(rng, scales: dict, size):
    """Bloc-wide shifts in units of sigma_bloc. Heavy-tailed (Student-t) because sigma_bloc is learned from very few
    elections: degrees of freedom = that number. Tested in research/shocks.py."""
    df = scales.get("shift_df")
    return rng.standard_t(df, size=size) if df else rng.normal(0, 1, size=size)


def half_width(share, scales: dict, level: float = 0.8, n: int = 20000) -> np.ndarray:
    """Half-width of the range holding `level` of simulated errors, for each predicted share."""
    rng = np.random.default_rng(C.RANDOM_SEED)
    shift, z = _shift_draws(rng, scales, n) * scales["sigma_bloc"], rng.normal(size=n)
    return np.array([np.quantile(np.abs(shift + z * s), level) for s in np.atleast_1d(seat_sigma(share, scales))])


def simulate(df: pd.DataFrame, share_col: str, scales: dict, n_sims: int = 2000, seed: int = C.RANDOM_SEED):
    """Returns (per-row win probability, seat-count draws DataFrame [sim x bloc])."""
    prob, (draws,) = simulate_groups(df, share_col, scales, [df["bloc"]], n_sims, seed)
    return prob, draws


def simulate_groups(df: pd.DataFrame, share_col: str, scales: dict, group_keys: list, n_sims: int = 2000,
                    seed: int = C.RANDOM_SEED):
    """As simulate(), but counts seats per value of each key in `group_keys` (e.g. bloc, "state|bloc").
    The same seed gives the same simulated elections, so all counts describe one set of draws."""
    rng = np.random.default_rng(seed)
    order = np.argsort(df["code"].to_numpy(), kind="stable")  # rows of one seat contiguous
    d = df.iloc[order].reset_index(drop=True)
    _, code_idx = np.unique(d["code"].to_numpy(), return_inverse=True)
    starts = np.flatnonzero(np.r_[True, code_idx[1:] != code_idx[:-1]])
    blocs_u, bloc_idx = np.unique(d["bloc"].to_numpy(), return_inverse=True)
    keys = [np.unique(pd.Series(k).to_numpy()[order], return_inverse=True) for k in group_keys]
    onehots = [np.eye(len(u), dtype=np.int32)[i] for u, i in keys]
    base = d[share_col].to_numpy(float)
    sig = seat_sigma(base, scales)
    wins = np.zeros(len(d))
    counts = [[] for _ in keys]
    for start in range(0, n_sims, 250):
        k = min(250, n_sims - start)
        z = _shift_draws(rng, scales, (k, len(blocs_u)))
        shift = (z * scales["sigma_bloc"])[:, bloc_idx]
        # Not floored at 0.1%: the winner is the highest value either way, but two blocs on the floor would tie and
        # the seat would be counted twice.
        sims = base + shift + rng.normal(0, 1, size=(k, len(d))) * sig
        seat_max = np.maximum.reduceat(sims, starts, axis=1)[:, code_idx]
        is_win = (sims == seat_max).astype(np.int32)
        wins += is_win.sum(axis=0)
        for store, oh in zip(counts, onehots):
            store.append(is_win @ oh)
    prob = np.empty(len(d))
    prob[order] = wins / n_sims
    return prob, [pd.DataFrame(np.vstack(c), columns=u) for c, (u, _) in zip(counts, keys)]


def calibration_check(pred_all: pd.DataFrame, model: str, test_ge: int = 15, n_sims: int = 2000) -> dict:
    """Probabilities for test_ge from error scales of earlier backtests of the same model."""
    p = pred_all[pred_all["model"] == model]
    prior = p[p["target_ge"] < test_ge]
    test = p[p["target_ge"] == test_ge].reset_index(drop=True)
    if prior.empty or test.empty:
        return {"supported": False, "reason": f"no earlier backtest of '{model}' before GE{test_ge}"}
    scales = error_scales(prior)
    prob, _ = simulate(test, "pred_share", scales, n_sims=n_sims)
    test = test.assign(win_prob=prob, won=test["actual_won"].astype(float))
    brier = float(((test["win_prob"] - test["won"]) ** 2).mean())
    # Deterministic reference: probability 1 for the predicted winner, 0 otherwise.
    w = M.winners(test, "pred_share")["winner"]
    det = (test["bloc"] == test["code"].map(w)).astype(float)
    brier_det = float(((det - test["won"]) ** 2).mean())
    eps = 1e-3
    logloss = float(-(test["won"] * np.log(test["win_prob"].clip(eps, 1 - eps)) +
                      (1 - test["won"]) * np.log((1 - test["win_prob"]).clip(eps, 1 - eps))).mean())
    bins = pd.cut(test["win_prob"], [0, .1, .3, .5, .7, .9, 1.0], include_lowest=True)
    rel = test.groupby(bins, observed=True).agg(n=("won", "size"), mean_prob=("win_prob", "mean"),
                                                observed_rate=("won", "mean")).reset_index()
    rel["win_prob_bin"] = rel["win_prob"].astype(str)
    ece = float((rel["n"] * (rel["mean_prob"] - rel["observed_rate"]).abs()).sum() / rel["n"].sum())
    return {"supported": True, "model": model, "test_ge": test_ge, "scales": scales, "brier": brier,
            "brier_deterministic": brier_det, "log_loss": logloss, "ece": ece,
            "reliability": rel.drop(columns=["win_prob"]), "rows": len(test)}
