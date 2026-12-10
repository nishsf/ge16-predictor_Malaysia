"""Bloc definitions and party-composition lineage.

Parties and coalitions are NOT treated as interchangeable. The unit of
forecasting is the *bloc* a candidate stood for at a given election:

    bloc = coalition            if the candidate stood for a coalition
         = party                if the coalition is "ALONE" (party stood on its own)
         = "IND"                if the candidate was an independent (BEBAS)

History for a bloc at target election T is reconstructed bottom-up from the
party_uid values that made up that bloc *at T*: its "lineage share" at an
earlier election is the vote share won there by those same parties, whatever
coalition they stood for then. Example: PN at GE15 = {BERSATU, PAS, GERAKAN};
its GE14 lineage share in a seat is the GE14 vote of those parties
(PAS under GS, BERSATU under PH). A party that did not yet exist contributes
nothing, which is exactly the structural break a swing model cannot see.
"""
from __future__ import annotations

import pandas as pd

from . import loader


def candidate_bloc(df: pd.DataFrame) -> pd.Series:
    """Coalition first (GE15 GRS candidates stood as BEBAS under the GRS coalition),
    then the party for stand-alone parties, then IND for unaligned independents."""
    alone = df["coalition"] == "ALONE"
    bloc = df["coalition"].where(~alone, df["party"])
    return bloc.where(~(alone & (df["party"] == "BEBAS")), "IND")


def lineage_key(df: pd.DataFrame) -> pd.Series:
    """party_uid, except that independents are split by the coalition they stood for:
    '000-BEBAS|GRS' (GRS candidates on an independent ticket) is not '000-BEBAS|ALONE'."""
    return df["party_uid"].where(df["party"] != "BEBAS", df["party_uid"] + "|" + df["coalition"])


def candidates_with_bloc(ge: int) -> pd.DataFrame:
    c = loader.load_candidates(ge).copy()
    c["bloc"] = candidate_bloc(c)
    c["lineage_key"] = lineage_key(c)
    return c


def party_to_bloc(ge: int) -> pd.DataFrame:
    """Map each lineage key (party_uid; BEBAS split by coalition) to the bloc it stood for at ge.

    If a key stood for more than one bloc, the bloc with the most candidates
    wins and the conflict is reported in the 'n_blocs' column.
    """
    c = candidates_with_bloc(ge)
    counts = c.groupby(["lineage_key", "bloc"]).size().rename("candidates").reset_index()
    counts = counts.sort_values(["lineage_key", "candidates"], ascending=[True, False])
    n_blocs = counts.groupby("lineage_key")["bloc"].nunique().rename("n_blocs")
    top = counts.drop_duplicates("lineage_key").set_index("lineage_key").join(n_blocs).reset_index()
    top["ge"] = ge
    return top


def seat_bloc_results(ge: int) -> pd.DataFrame:
    """One row per (seat, bloc) actually contesting at ge, with votes and share."""
    c = candidates_with_bloc(ge)
    seats = loader.load_seats(ge)[["code", "has_vote_data", "total_valid_votes"]]
    g = c.groupby(["ge", "state", "region", "code", "seat", "bloc"], as_index=False).agg(
        votes=("total_votes", "sum"), candidates=("candidate_uid", "size"),
        parties=("party", lambda s: "+".join(sorted(set(s)))),
    )
    g = g.merge(seats, on="code", how="left")
    g["share"] = (g["votes"] / g["total_valid_votes"] * 100).where(g["has_vote_data"])
    g["rank"] = g.groupby("code")["votes"].rank(ascending=False, method="min")
    win = c.loc[c["candidate_rank"] == 1, ["code", "bloc"]].rename(columns={"bloc": "winner_bloc"})
    g = g.merge(win.drop_duplicates("code"), on="code", how="left")
    g["won"] = g["bloc"] == g["winner_bloc"]
    return g


def lineage_shares(target_ge: int, source_ge: int) -> pd.DataFrame:
    """Vote share at source_ge of the parties that formed each bloc at target_ge.

    Returns one row per (code, bloc_of_target) for every target bloc,
    at seat, state and national level. Rows exist for every seat, also where
    the lineage parties did not stand (share 0, contested False).
    """
    pmap = party_to_bloc(target_ge)[["lineage_key", "bloc"]]
    src = loader.load_candidates(source_ge).assign(lineage_key=lambda d: lineage_key(d)).merge(
        pmap, on="lineage_key", how="inner")
    seats = loader.load_seats(source_ge)
    valid = seats.set_index("code")["total_valid_votes"]
    has_data = seats.set_index("code")["has_vote_data"]

    seat_votes = src.groupby(["code", "bloc"])["total_votes"].sum()
    blocs = sorted(pmap["bloc"].unique())
    idx = pd.MultiIndex.from_product([seats["code"], blocs], names=["code", "bloc"])
    out = seat_votes.reindex(idx, fill_value=0).rename("lin_votes").reset_index()
    contested = src.groupby(["code", "bloc"]).size().rename("lin_candidates")
    out = out.merge(contested.reset_index(), on=["code", "bloc"], how="left")
    out["lin_candidates"] = out["lin_candidates"].fillna(0).astype(int)
    out["lin_contested"] = out["lin_candidates"] > 0
    out["lin_share"] = (out["lin_votes"] / out["code"].map(valid) * 100).where(out["code"].map(has_data))

    out["lin_valid"] = out["code"].map(valid).where(out["code"].map(has_data))

    # Did a lineage party hold the seat?
    winners = src[src["candidate_rank"] == 1][["code", "bloc"]].drop_duplicates()
    winners["lin_won"] = True
    out = out.merge(winners, on=["code", "bloc"], how="left")
    out["lin_won"] = out["lin_won"].eq(True)

    state_of = seats.set_index("code")["state"]
    out["state"] = out["code"].map(state_of)
    ok = seats[seats["has_vote_data"]]
    state_valid = ok.groupby("state")["total_valid_votes"].sum()
    src_ok = src[src["code"].isin(ok["code"])]
    st = src_ok.groupby(["state", "bloc"])["total_votes"].sum().rename("st_votes").reset_index()
    out = out.merge(st, on=["state", "bloc"], how="left")
    out["lin_state_share"] = out["st_votes"].fillna(0) / out["state"].map(state_valid) * 100
    nat = src_ok.groupby("bloc")["total_votes"].sum() / ok["total_valid_votes"].sum() * 100
    out["lin_national_share"] = out["bloc"].map(nat).fillna(0.0)
    out["source_has_vote_data"] = out["code"].map(has_data)
    out["target_ge"], out["source_ge"] = target_ge, source_ge
    return out.drop(columns=["st_votes"])
