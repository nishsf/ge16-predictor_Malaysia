"""Two studies of national shocks, which hit every seat at once and which seat-by-seat errors understate.

1. Vote: does a heavier-tailed error model give better win chances than the normal one?
   Student-t party-wide shifts, with degrees of freedom = number of past elections the scale was learned from. That
   is the textbook correction for a scale estimated from few observations, so there is nothing to tune.
   Rule fixed in advance: adopt only if log loss is lower at BOTH GE14 and GE15, learning only from earlier elections.

2. Turnout: how much of the error is one nationwide movement, and is it linked to growth in the voter roll?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import config as C, loader, uncertainty as U
from . import turnout_ml as T, winner as W


# ------------------------------------------------------------------ vote
def vote_tails(share_preds: pd.DataFrame, n_sims: int = 4000) -> pd.DataFrame:
    p = share_preds[share_preds["model"] == "persistence"]
    rows = []
    designs = [("Earlier elections only", t, [s for s in (13, 14, 15) if s < t]) for t in (14, 15)]
    designs += [("All other elections", t, [s for s in (13, 14, 15) if s != t]) for t in (13, 14, 15)]
    for design, t, train in designs:
        test = p[p["target_ge"] == t].reset_index(drop=True)
        scales = U.error_scales(p[p["target_ge"].isin(train)])
        for tails, df in (("Normal", None), ("Heavy (Student-t)", len(train))):
            prob, draws = U.simulate(test, "pred_share", {**scales, "shift_df": df}, n_sims=n_sims)
            s = W.score(test.assign(prob=W.per_seat(test, prob)))
            won = test[test["actual_won"].astype(bool)]["bloc"].value_counts()
            q = draws.quantile([.1, .9])
            big = [b for b in won.index if won[b] >= 10]
            rows.append({"learned_from": design, "target": f"GE{t}", "tails": tails, "log_loss": s["log_loss"], "brier": s["brier"], "ece": s["ece"],
                         "seat_ranges_right": sum(q.loc[.1, b] <= won[b] <= q.loc[.9, b] for b in big if b in q), "seat_ranges": len(big)})
    return pd.DataFrame(rows)


def adopt_heavy_tails(v: pd.DataFrame) -> bool:
    x = v[v["learned_from"] == "Earlier elections only"].pivot(index="target", columns="tails", values="log_loss")
    return bool((x["Heavy (Student-t)"] < x["Normal"]).all())


# ------------------------------------------------------------------ turnout
def turnout_decomposition() -> pd.DataFrame:
    """Split each test's squared error (repeat-last model) into a national shift, state shifts and the rest."""
    rows = []
    for t in T.TARGETS:
        d = T.transition(t)
        d = d[d["actual"].notna() & d["src_valid"]]
        e = d["actual"] - d["src_turnout"]
        st = e.groupby(d["state"]).transform("mean")
        tot = (e ** 2).sum()
        nat, state, seat = len(e) * e.mean() ** 2, ((st - e.mean()) ** 2).sum(), ((e - st) ** 2).sum()
        rows.append({"target": f"GE{t}", "seats": len(e), "national_shift_pp": e.mean(), "average_error_pp": e.abs().mean(),
                     "error_if_national_shift_known_pp": (e - e.mean()).abs().mean(), "pct_national": nat / tot * 100,
                     "pct_state": state / tot * 100, "pct_seat": seat / tot * 100,
                     "moved_same_way_pct": max((e > 0).mean(), (e < 0).mean()) * 100})
    return pd.DataFrame(rows)


def _growth(a: pd.Series, b: pd.Series) -> float:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    return (d["b"].sum() / d["a"].sum() - 1) * 100


def roll_growth() -> pd.DataFrame:
    """Within each election: did turnout fall more where the voter roll grew more? Seats on unchanged boundaries only."""
    t = loader.seat_total_turnout()
    rows = []
    for g in (13, 14, 15):
        a, b = (t[t["ge"] == x].set_index("code") for x in (g - 1, g))
        same = T.transition(g).set_index("code")["comparability"].eq("same_delimitation")
        d = pd.DataFrame({"growth": (b["roll"] / a["roll"] - 1) * 100, "change": b["turnout_total"] - a["turnout_total"],
                          "state": b["state"]})[same.reindex(b.index, fill_value=False)].dropna()
        within = d[["growth", "change"]] - d.groupby("state")[["growth", "change"]].transform("mean")
        rows.append({"target": f"GE{g}", "seats": len(d), "national_roll_growth_pct": _growth(a["roll"], b["roll"]),
                     "median_seat_growth_pct": d["growth"].median(), "mean_turnout_change_pp": d["change"].mean(),
                     "rank_correlation": stats.spearmanr(d["growth"], d["change"]).statistic,
                     "rank_correlation_within_state": stats.spearmanr(within["growth"], within["change"]).statistic})
    return pd.DataFrame(rows)


def run(share_preds: pd.DataFrame) -> dict:
    return {"shock_vote_tails": vote_tails(share_preds), "turnout_decomposition": turnout_decomposition(), "turnout_roll_growth": roll_growth()}
