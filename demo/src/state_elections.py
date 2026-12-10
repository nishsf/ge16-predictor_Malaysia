"""State Legislative Assembly (DUN) elections, summarised by state.

These are separate contests from parliamentary elections: they are shown as recent
context and are NOT used by the GE16 forecast. Elections whose results are not yet
in the data are reported as pending, never as zero.
"""
from __future__ import annotations

import pandas as pd

from . import blocs, loader

START = "2008-01-01"


def _state_ballots() -> pd.DataFrame:
    b = loader.load_headline_ballots()
    if b.empty:
        return b
    b = b[b["election"].str.startswith("SE-") & (b["date"] >= START)].copy()
    b["bloc"] = blocs.candidate_bloc(b)
    b["year"] = b.groupby(["state", "election"])["date"].transform("max").dt.year
    return b


def elections() -> pd.DataFrame:
    """One row per state election since 2008, with its status."""
    b = _state_ballots()
    if b.empty:
        return pd.DataFrame(columns=["state", "election", "year", "date", "seats", "status", "turnout_pct"])
    g = b.groupby(["state", "election"]).agg(date=("date", "max"), seats=("seat", "nunique"),
                                             pending=("result", lambda r: (r == "pending").any())).reset_index()
    g["status"] = g["pending"].map({True: "pending", False: "completed"})
    g["year"] = g["date"].dt.year
    s = loader.load_headline_stats()
    s = s[s["votes_valid"].fillna(0) > 0].groupby(["state", "election"])[["ballots_issued", "voters_total"]].sum()
    s["turnout_pct"] = s["ballots_issued"] / s["voters_total"] * 100
    g = g.join(s["turnout_pct"], on=["state", "election"])
    g.loc[g["status"] == "pending", "turnout_pct"] = None
    return g.drop(columns="pending").sort_values(["state", "date"]).reset_index(drop=True)


def results() -> pd.DataFrame:
    """Seats and vote share per (state, election, bloc), completed elections only."""
    b = _state_ballots()
    if b.empty:
        return pd.DataFrame(columns=["state", "election", "year", "bloc", "seats", "votes", "share_pct"])
    done = elections().query("status == 'completed'")[["state", "election"]]
    b = b.merge(done, on=["state", "election"])
    g = b.groupby(["state", "election", "year", "bloc"]).agg(
        seats=("result", lambda r: r.isin(["won", "won_uncontested"]).sum()), votes=("votes", "sum"),
        candidates=("candidate_uid", "size")).reset_index()
    g["share_pct"] = g["votes"] / g.groupby(["state", "election"])["votes"].transform("sum") * 100
    return g


def latest() -> pd.DataFrame:
    """Latest completed state election per state."""
    e = elections()
    e = e[e["status"] == "completed"]
    return e.sort_values("date").groupby("state").tail(1).reset_index(drop=True)


def coalition_changes() -> pd.DataFrame:
    """Parties whose coalition in an election after GE15 differs from the one they stood for at GE15.

    Read from the data, so it shows where the forecast's "same blocs as GE15"
    assumption is already out of date. New parties appear as 'did not stand'.
    """
    b = loader.load_headline_ballots()
    if b.empty:
        return pd.DataFrame()
    c15 = blocs.candidates_with_bloc(15)
    c15 = c15[c15["party"] != "BEBAS"].groupby("party_uid")["bloc"].agg(lambda s: s.mode()[0])
    n = b[(b["date"] > "2022-12-31") & (b["party"] != "BEBAS") & (b["result"] != "pending")].copy()
    n["bloc_now"] = blocs.candidate_bloc(n)
    g = n.groupby(["party_uid", "party", "bloc_now"]).agg(
        last_seen=("date", "max"), candidates=("votes", "size"), states=("state", lambda s: ", ".join(sorted(set(s)))),
        won=("result", lambda r: r.isin(["won", "won_uncontested"]).sum())).reset_index()
    g["ge15_bloc"] = g["party_uid"].map(c15).fillna("did not stand")
    g = g[(g["ge15_bloc"] != g["bloc_now"]) & ((g["bloc_now"] != g["party"]) | (g["ge15_bloc"] != "did not stand") | (g["won"] > 0))]
    g["last_seen"] = g["last_seen"].dt.date.astype(str)
    return g[["party", "ge15_bloc", "bloc_now", "last_seen", "states", "candidates", "won"]] \
        .sort_values(["won", "last_seen"], ascending=False).reset_index(drop=True)
