"""National and state aggregates: trends, competitiveness, government formation, state outlook.

Everything here is an aggregation of actual results, or of the constituency-level
forecast and its simulated elections. Nothing is modelled separately at this level.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from . import blocs, config as C, features as F, loader, uncertainty as U

CLOSE_PP = 5.0  # a winning margin below this is called close


# --------------------------------------------------------------------------- history
def party_trend(state: str | None = None) -> pd.DataFrame:
    """Votes, vote share and seats per PARTY (party_uid), GE12-GE15. Unlike coalitions, a party_uid
    keeps its identity between elections, so it can be drawn as one line."""
    rows = []
    for g in C.ELECTIONS:
        c = loader.load_candidates(g)
        c = c[c["party"] != "BEBAS"]
        s = loader.load_seats(g)
        if state:
            c, s = c[c["state"] == state], s[s["state"] == state]
        total = s["total_valid_votes"].sum()
        a = c.groupby(["party_uid", "party"]).agg(votes=("total_votes", "sum"), candidates=("candidate_uid", "size"),
                                                  seats=("candidate_rank", lambda r: int((r == 1).sum()))).reset_index()
        a["ge"], a["share_pct"] = g, a["votes"] / total * 100
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def bloc_trend(state: str | None = None) -> pd.DataFrame:
    """Seats and vote share per bloc as it stood at each election (blocs are not one continuous series)."""
    rows = []
    for g in C.ELECTIONS:
        r = blocs.seat_bloc_results(g)
        if state:
            r = r[r["state"] == state]
        a = r.groupby("bloc").agg(votes=("votes", "sum"), seats=("won", "sum")).reset_index()
        a["ge"], a["share_pct"] = g, a["votes"] / a["votes"].sum() * 100
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def turnout_trend() -> pd.DataFrame:
    """National and state turnout on all ballots; falls back to in-person if headline data is absent."""
    t = loader.seat_total_turnout()
    if t.empty:
        t = loader.seat_turnout().rename(columns={"ballots_inperson": "ballots", "electorate_inperson": "roll"})
        t = t[t["turnout_valid"]]
    s = t.groupby(["ge", "state"])[["ballots", "roll"]].sum().reset_index()
    n = t.groupby("ge")[["ballots", "roll"]].sum().reset_index().assign(state="Malaysia")
    out = pd.concat([n, s], ignore_index=True)
    out["turnout"] = out["ballots"] / out["roll"] * 100
    return out


def competitiveness() -> pd.DataFrame:
    """How close seats were: per state and nationally, GE12-GE15 (walkovers excluded)."""
    h = F.historical_seat_panel()
    h = h[h["has_vote_data"]]
    both = pd.concat([h, h.assign(state="Malaysia")])
    return both.groupby(["ge", "state"]).agg(seats=("code", "size"), median_margin_pp=("margin_pct", "median"),
                                             close_seats=("margin_pct", lambda m: int((m < CLOSE_PP).sum())),
                                             minority_winners=("top_share", lambda s: int((s < 50).sum()))).reset_index()


# --------------------------------------------------------------------------- forecast aggregates
def forecast_vote_share(rows: pd.DataFrame, state: str | None = None) -> pd.DataFrame:
    """Vote share implied by the seat forecasts, weighted by each seat's GE15 valid votes."""
    d = rows if state is None else rows[rows["state"] == state]
    w = d["code"].map(loader.load_seats(15).set_index("code")["total_valid_votes"])
    v = (d["pred_share"] / 100 * w).groupby(d["bloc"]).sum()
    return (v / v.sum() * 100).rename("share_pct").reset_index().sort_values("share_pct", ascending=False)


def state_draws(rows: pd.DataFrame, scales: dict, n_sims: int) -> pd.DataFrame:
    """Simulated seats per 'state|bloc', from the same simulated elections as the national ranges."""
    _, (d,) = U.simulate_groups(rows, "pred_share", scales, [rows["state"] + "|" + rows["bloc"]], n_sims)
    return d


def government_key(rows: pd.DataFrame) -> pd.Series:
    """Bloc, except that PN is split by the party that stood for it in the seat at GE15, because
    BERSATU's membership of PN is now disputed (config.UNSETTLED_CHANGES)."""
    pn = rows["bloc"] == "PN"
    bersatu = rows["parties"].str.contains("BERSATU")
    return rows["bloc"].where(~pn, np.where(bersatu, "PN: BERSATU", "PN: PAS and others"))


def government_draws(rows: pd.DataFrame, scales: dict, n_sims: int) -> pd.DataFrame:
    _, (d,) = U.simulate_groups(rows, "pred_share", scales, [government_key(rows)], n_sims)
    return d


def government_point(rows: pd.DataFrame) -> dict:
    """Forecast seats by the same split."""
    w = rows.loc[rows.groupby("code")["pred_share"].idxmax()]
    return government_key(w).value_counts().to_dict()


def state_outlook(draws: pd.DataFrame, state: str) -> pd.DataFrame:
    """Per bloc in one state: simulated range and the chance of winning the most seats (ties excluded)."""
    cols = [c for c in draws.columns if c.split("|")[0] == state]
    d = draws[cols].rename(columns=lambda c: c.split("|")[1])
    top = d.max(axis=1)
    sole = d.eq(top, axis=0).sum(axis=1) == 1
    out = pd.DataFrame({"bloc": d.columns, "p10": d.quantile(0.1).astype(int).to_numpy(),
                        "median": d.median().astype(int).to_numpy(), "p90": d.quantile(0.9).astype(int).to_numpy(),
                        "prob_most_seats": (d.eq(top, axis=0).mul(sole, axis=0)).mean().to_numpy()})
    return out.sort_values("prob_most_seats", ascending=False).reset_index(drop=True)


def state_summary(res: dict) -> pd.DataFrame:
    """One row per state or Federal Territory: every one is listed, with what is known about it."""
    seats, draws = res["forecast_seats"], res["state_draws"]
    h = F.historical_seat_panel()
    t = turnout_trend()
    t15 = t[t["ge"] == 15].set_index("state")["turnout"]
    rows = []
    for state, g in seats.groupby("state"):
        h15 = h[(h["state"] == state) & (h["ge"] == 15)]
        won = h15["winner_bloc"].value_counts()
        o = state_outlook(draws, state).set_index("bloc")
        fc = g["winner"].value_counts()
        lead = fc.index[0] if fc.iloc[0] > fc.iloc[1:2].sum() else "tie"
        rows.append({
            "state": state, "seats": len(g), "ge15_leading_bloc": won.index[0] if won.iloc[0] > won.iloc[1:2].sum() else "tie",
            "ge15_seats_won": " · ".join(f"{b} {n}" for b, n in won.items()),
            "forecast_leading_bloc": lead,
            "prob_most_seats": o["prob_most_seats"].get(lead, np.nan),  # chance the leader has most seats outright
            "close_seats_ge15": int((h15["margin_pct"] < CLOSE_PP).sum()),
            "toss_up_seats": int((g["confidence"] == "toss-up").sum()),
            "ge15_turnout_pct": t15.get(state), "region": g["region"].iloc[0],
            "boundary_status": "audited 2003→2018" if g["region"].iloc[0] == "Peninsular" else "not audited",
            "limited_history_seats": int(g["insufficient_history"].sum()),
        })
    return pd.DataFrame(rows).sort_values("seats", ascending=False).reset_index(drop=True)


def seats_at_risk(seats: pd.DataFrame) -> pd.DataFrame:
    """Per GE15 holder: how many of its seats are insecure in the simulations."""
    s = seats.assign(defended=seats["ge15_winner"])
    return s.groupby("defended").agg(seats_held=("code", "size"),
                                     toss_up=("confidence", lambda c: int((c == "toss-up").sum())),
                                     lean=("confidence", lambda c: int((c == "lean").sum())),
                                     likely=("confidence", lambda c: int((c == "likely").sum()))) \
        .reset_index().rename(columns={"defended": "bloc"}).sort_values("seats_held", ascending=False)


# --------------------------------------------------------------------------- government formation
def coalition_chance(draws: pd.DataFrame, members: list[str], point: dict | None = None) -> dict:
    """Seats and chance of a majority if `members` governed together. Arithmetic on the simulated
    elections only: it says nothing about whether the blocs would agree to."""
    have = [m for m in members if m in draws.columns]
    tot = draws[have].sum(axis=1) if have else pd.Series(0, index=draws.index)
    return {"members": have, "prob_majority": float((tot >= C.MAJORITY).mean()),
            "prob_two_thirds": float((tot >= 148).mean()), "p10": int(tot.quantile(0.1)),
            "median": int(tot.median()), "p90": int(tot.quantile(0.9)),
            "point": int(sum((point or {}).get(m, 0) for m in have)), "total": tot}


def minimal_majorities(draws: pd.DataFrame, pool: list[str], point: dict, max_size: int = 4) -> pd.DataFrame:
    """Combinations that reach a majority in the point forecast with no member to spare."""
    found, rows = [], []
    for k in range(1, max_size + 1):
        for combo in combinations(pool, k):
            if sum(point.get(b, 0) for b in combo) < C.MAJORITY or any(set(f) <= set(combo) for f in found):
                continue
            found.append(combo)
            c = coalition_chance(draws, list(combo), point)
            rows.append({"combination": " + ".join(combo), "forecast_seats": c["point"], "low_80": c["p10"],
                         "high_80": c["p90"], "prob_majority": c["prob_majority"]})
    if not rows:
        return pd.DataFrame(columns=["combination", "forecast_seats", "low_80", "high_80", "prob_majority"])
    return pd.DataFrame(rows).sort_values("prob_majority", ascending=False).reset_index(drop=True)
