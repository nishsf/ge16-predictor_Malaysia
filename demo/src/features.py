"""Feature engineering and constituency comparability.

A *transition* links a source election S (features) to a target election T
(label). Only information available before T's polling day is used:
results of S and S-1, and T's nomination-day contest (which blocs stood where).
No result of T, or of any later election, enters a feature.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import blocs, config as C, loader

FUTURE_GE = 16


# --------------------------------------------------------------------------- comparability
@lru_cache(maxsize=None)
def _same_code_overlap() -> pd.DataFrame:
    """Same-code overlap for every audited change (Peninsular 2018, Sarawak 2015, Sabah 2019).
    Each P-code was redrawn once at most, so one row per code is enough."""
    o = loader.load_boundary_overlap()
    borneo = C.REFERENCE_DIR / "boundary_overlap_borneo.csv"
    if borneo.exists():
        o = pd.concat([o, pd.read_csv(borneo)], ignore_index=True)
    s = o[o["old_code"] == o["new_code"]][["old_code", "pct_of_old_area", "pct_of_new_area"]]
    s = s.rename(columns={"old_code": "code"})
    s["min_overlap_pct"] = s[["pct_of_old_area", "pct_of_new_area"]].min(axis=1)
    return s.set_index("code")


def comparability(code: str, region: str, source_ge: int, target_ge: int) -> str:
    """Classify how comparable seat `code` is between two elections.

    Same P-code is NOT assumed to mean the same constituency. The class records
    what is known about the boundary between the two elections.
    """
    if target_ge == FUTURE_GE:
        return "assumed_same_delimitation"  # no GE16 delimitation in the data
    d = C.DELIMITATION[region]
    if d[source_ge] == d[target_ge]:
        return "same_delimitation"
    if source_ge in C.HISTORY_ELECTIONS:  # Sarawak 1996->2005: not audited, and the seats were renumbered
        return "redelineated_unaudited"
    if region == "Peninsular" or code in _same_code_overlap().index:
        ov = _same_code_overlap()
        if code not in ov.index:
            return "redelineated_no_overlap_record"
        m = ov.loc[code, "min_overlap_pct"]
        if m >= C.OVERLAP_HIGH:
            return "redelineated_high_area_overlap"
        if m >= C.OVERLAP_MODERATE:
            return "redelineated_moderate_area_overlap"
        return "redelineated_low_area_overlap"
    return "redelineated_unaudited"  # Sarawak 1996->2005, or the Borneo audit file is missing


NOT_COMPARABLE = {"redelineated_low_area_overlap", "redelineated_no_overlap_record"}


def comparability_table() -> pd.DataFrame:
    seats = loader.load_seats(15)[["code", "seat", "state", "region"]]
    rows = []
    for s, t in [(12, 13), (13, 14), (14, 15), (15, FUTURE_GE)]:
        for r in seats.itertuples():
            rows.append({"code": r.code, "seat": r.seat, "state": r.state, "region": r.region,
                         "transition": f"GE{s}->GE{t}", "source_ge": s, "target_ge": t,
                         "comparability": comparability(r.code, r.region, s, t)})
    df = pd.DataFrame(rows)
    ov = _same_code_overlap()
    df["min_same_code_area_overlap_pct"] = np.where(
        df["comparability"].str.contains("area_overlap"),
        df["code"].map(ov["min_overlap_pct"]), np.nan)
    return df


# --------------------------------------------------------------------------- seat context
@loader.cached_frame
def seat_context(ge: int) -> pd.DataFrame:
    """Per-seat context at election ge: margin, field size, turnout."""
    r = blocs.seat_bloc_results(ge)
    ordered = r.sort_values(["code", "votes"], ascending=[True, False])
    pos = ordered.groupby("code").cumcount()
    ctx = pd.DataFrame(index=pd.Index(sorted(r["code"].unique()), name="code"))
    ctx["top_share"] = ordered[pos == 0].set_index("code")["share"]
    ctx["second_share"] = ordered[pos == 1].set_index("code")["share"]
    ctx["margin_pct"] = ctx["top_share"] - ctx["second_share"].fillna(0)  # NaN for walkovers
    ctx["n_blocs"] = r.groupby("code")["bloc"].nunique()
    ctx["winner_bloc"] = r.drop_duplicates("code").set_index("code")["winner_bloc"]
    if ge in C.HISTORY_ELECTIONS:  # no channel files: full-roll turnout, the only figure recorded
        t = loader.seat_total_turnout()
        t = t[t["ge"] == ge].set_index("code").rename(columns={"turnout_total": "turnout_inperson",
                                                               "roll": "electorate_inperson"})
    else:
        t = loader.seat_turnout()
        t = t[t["ge"] == ge].set_index("code")
    ctx["turnout"] = t["turnout_inperson"]
    ctx["electorate_inperson"] = t["electorate_inperson"]
    return ctx


# --------------------------------------------------------------------------- transitions
# lin_national_share is computed but deliberately NOT a model input. Among the major blocs it takes only a handful of
# values per election, so a flexible model uses it to memorise which bloc did well last time: with it, one classifier
# gave BN about 90 seats at GE16 and without it 26, for the same backtest score. See research/explain.py, feature_fragility.
FEATURES = [
    "lin_share", "lin_share_norm", "lin_contested", "lin_won", "lin_state_share",
    "lin_gap_to_top", "src_margin", "src_turnout", "n_blocs_target", "n_blocs_source",
    "bloc_candidates_target", "src_missing", "region_sabah", "region_sarawak", "boundary_changed",
]


def _add_like_for_like_swing(df: pd.DataFrame, lin: pd.DataFrame, lin2: pd.DataFrame) -> pd.DataFrame:
    """Swing of each bloc's lineage, measured only over seats it contested at BOTH earlier elections.

    Without this restriction a party that first stood at S, or that stood in more
    seats at S than at S-1, shows a large 'swing' from zero that is really a change
    in where it stood. Continuing that artefact would add its support twice.
    A bloc with no seat in common gets swing 0 (its last result is carried forward).
    """
    cols = ["code", "bloc", "lin_votes", "lin_valid"]
    both = lin[lin["lin_contested"] & lin["lin_valid"].notna()][cols + ["state"]].merge(
        lin2[lin2["lin_contested"] & lin2["lin_valid"].notna()][cols], on=["code", "bloc"], suffixes=("", "_2"))
    for level, by in (("state", ["state", "bloc"]), ("national", ["bloc"])):
        g = both.groupby(by).agg(v=("lin_votes", "sum"), n=("lin_valid", "sum"), v2=("lin_votes_2", "sum"),
                                 n2=("lin_valid_2", "sum"), seats=("code", "nunique")).reset_index()
        g["swing"] = (g["v"] / g["n"] - g["v2"] / g["n2"]) * 100
        m = df[by].merge(g[by + ["swing", "seats"]], on=by, how="left")
        df[f"l4l_{level}_swing"] = m["swing"].fillna(0.0).to_numpy()
        df[f"l4l_{level}_seats"] = m["seats"].fillna(0).astype(int).to_numpy()
    seat = both.assign(sw=both["lin_votes"] / both["lin_valid"] * 100 - both["lin_votes_2"] / both["lin_valid_2"] * 100)
    df["l4l_seat_swing"] = df[["code", "bloc"]].merge(seat[["code", "bloc", "sw"]], on=["code", "bloc"],
                                                      how="left")["sw"].to_numpy()
    s = int(df["source_ge"].iloc[0])
    ok = [comparability(c, r, s - 1, s) not in NOT_COMPARABLE | {"redelineated_unaudited"}
          for c, r in zip(df["code"], df["region"])]
    df["l4l_seat_swing"] = df["l4l_seat_swing"].where(ok).fillna(0.0)
    return df


def build_transition(target_ge: int, source_ge: int | None = None) -> pd.DataFrame:
    """Rows = (seat, bloc) contesting at target_ge; features from source_ge = target_ge - 1.

    For target_ge == 16 the contest is not yet known: the GE15 contest
    configuration (which blocs stood in which seat) is used as a stated
    assumption, and lineage is identity (GE15 blocs on GE15 results).
    """
    source_ge = source_ge or target_ge - 1
    lineage_map_ge = 15 if target_ge == FUTURE_GE else target_ge

    if target_ge == FUTURE_GE:
        tgt = blocs.seat_bloc_results(15)[["state", "region", "code", "seat", "bloc", "candidates", "parties"]].copy()
        # Parties documented as dissolved since GE15 cannot stand (see config); their GE15
        # votes are redistributed proportionally, not handed to a successor party.
        tgt = tgt[~tgt["bloc"].isin(C.DISSOLVED_SINCE_GE15)].reset_index(drop=True)
        tgt["share"] = np.nan
        tgt["won"] = np.nan
        tgt["has_vote_data"] = True
    else:
        tgt = blocs.seat_bloc_results(target_ge)[
            ["state", "region", "code", "seat", "bloc", "candidates", "parties", "share", "won", "has_vote_data"]].copy()
    tgt = tgt[~tgt["region"].isin(C.HISTORY_EXCLUDED_REGIONS.get(source_ge, []))].reset_index(drop=True)
    tgt["target_ge"], tgt["source_ge"] = target_ge, source_ge
    tgt = tgt.rename(columns={"candidates": "bloc_candidates_target", "share": "actual_share", "won": "actual_won"})

    lin = blocs.lineage_shares(lineage_map_ge, source_ge)
    keep = ["code", "bloc", "lin_share", "lin_contested", "lin_won", "lin_state_share", "lin_national_share",
            "source_has_vote_data"]
    df = tgt.merge(lin[keep], on=["code", "bloc"], how="left")
    df["lin_contested"] = df["lin_contested"].eq(True)
    df["lin_won"] = df["lin_won"].eq(True)
    for c in ["lin_state_share", "lin_national_share"]:
        df[c] = df[c].fillna(0.0)

    # Like-for-like swing between the two previous elections (swing-continuation models only).
    df["l4l_seat_swing"] = np.nan
    for level in ("state", "national"):
        df[f"l4l_{level}_swing"] = np.nan
        df[f"l4l_{level}_seats"] = 0
    if source_ge - 1 in C.LAG_ELECTIONS:
        df = _add_like_for_like_swing(df, lin, blocs.lineage_shares(lineage_map_ge, source_ge - 1))

    ctx = seat_context(source_ge)
    df["src_missing"] = ~df["code"].map(ctx["top_share"].notna())
    # A walkover seat has no vote shares: fall back to the bloc's state share, flagged.
    df["lin_share"] = df["lin_share"].where(~df["src_missing"], df["lin_state_share"]).fillna(0.0)
    df["src_margin"] = df["code"].map(ctx["margin_pct"])
    df["src_top_share"] = df["code"].map(ctx["top_share"])
    df["src_turnout"] = df["code"].map(ctx["turnout"])
    df["n_blocs_source"] = df["code"].map(ctx["n_blocs"])
    df["lin_gap_to_top"] = df["lin_share"] - df["src_top_share"].fillna(df["lin_share"])
    df["n_blocs_target"] = df.groupby("code")["bloc"].transform("size")
    tot = df.groupby("code")["lin_share"].transform("sum")
    df["lin_share_norm"] = np.where(tot > 0, df["lin_share"] / tot.replace(0, np.nan) * 100,
                                    100 / df["n_blocs_target"])
    df["region_sabah"] = (df["region"] == "Sabah").astype(int)
    df["region_sarawak"] = (df["region"] == "Sarawak").astype(int)
    df["comparability"] = [comparability(c, r, source_ge, target_ge) for c, r in zip(df["code"], df["region"])]
    df["boundary_changed"] = df["comparability"].str.startswith("redelineated").astype(int)
    # Median imputation inside the frame only; marked by src_missing.
    for c in ["src_margin", "src_turnout", "n_blocs_source"]:
        df[c] = df[c].fillna(df[c].median())
    for c in ["lin_contested", "lin_won", "src_missing"]:
        df[c] = df[c].astype(int)
    return df


@loader.cached_frame
def transition(target_ge: int) -> pd.DataFrame:
    return build_transition(target_ge)


def all_transitions() -> pd.DataFrame:
    return pd.concat([transition(t) for t in [13, 14, 15]], ignore_index=True)


# --------------------------------------------------------------------------- descriptive features
def historical_seat_panel() -> pd.DataFrame:
    """Seat-level history GE12-GE15 for exploration: winner, margin, turnout."""
    rows = []
    for g in C.ELECTIONS:
        s = loader.load_seats(g)
        ctx = seat_context(g)
        d = s[["ge", "state", "region", "code", "seat", "candidate_count", "total_valid_votes", "has_vote_data",
               "leading_candidate", "leading_party", "leading_coalition", "majority"]].copy()
        d = d.join(ctx[["winner_bloc", "top_share", "margin_pct", "n_blocs", "turnout", "electorate_inperson"]], on="code")
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def bloc_swing_table() -> pd.DataFrame:
    """Lineage-based swing for each target bloc: share at T minus lineage share at T-1, by seat."""
    rows = []
    for t in [13, 14, 15]:
        d = transition(t)
        d = d[d["has_vote_data"] & (d["src_missing"] == 0)].copy()
        d["swing_pp"] = d["actual_share"] - d["lin_share"]
        rows.append(d[["target_ge", "state", "region", "code", "seat", "bloc", "parties", "lin_share",
                       "actual_share", "swing_pp", "lin_contested", "comparability"]])
    return pd.concat(rows, ignore_index=True)
