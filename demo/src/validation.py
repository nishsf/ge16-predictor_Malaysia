"""Data validation: every check reports observed values, nothing is silently fixed."""
from __future__ import annotations

import pandas as pd

from . import config as C, loader

EXPECTED_GE12_ZERO_VOTE_SEATS = 8
EXPECTED_GE15_POSTAL_ZERO = 222


def _check(name, observed, expected, passed, detail=""):
    return {"check": name, "observed": observed, "expected": expected,
            "status": "PASS" if passed else "FAIL", "detail": detail}


def run_checks() -> pd.DataFrame:
    out = []
    for g in C.ELECTIONS:
        s, c = loader.load_seats(g), loader.load_candidates(g)
        out.append(_check(f"GE{g}: seats", len(s), C.N_SEATS, len(s) == C.N_SEATS))
        out.append(_check(f"GE{g}: unique P-codes", s["code"].nunique(), C.N_SEATS, s["code"].nunique() == C.N_SEATS))
        out.append(_check(f"GE{g}: candidate records", len(c), "-", len(c) > 0))
        tot = c.groupby("code")["total_votes"].sum()
        diff = (tot - s.set_index("code")["total_valid_votes"]).abs().sum()
        out.append(_check(f"GE{g}: candidate votes sum to seat valid votes", int(diff), 0, diff == 0))
        winners = c[c["candidate_rank"] == 1].groupby("code").size()
        out.append(_check(f"GE{g}: one rank-1 candidate per seat", int((winners != 1).sum()), 0, (winners == 1).all()))
        zero = s[~s["has_vote_data"]]
        out.append(_check(f"GE{g}: seats with zero counted votes", len(zero),
                          EXPECTED_GE12_ZERO_VOTE_SEATS if g == 12 else 0,
                          len(zero) == (EXPECTED_GE12_ZERO_VOTE_SEATS if g == 12 else 0),
                          ", ".join(zero["seat"]) if len(zero) else ""))
        out.append(_check(f"GE{g}: zero-vote candidate records preserved", int(c["zero_vote_record"].sum()),
                          int((s["candidates_with_zero_votes"]).sum()),
                          int(c["zero_vote_record"].sum()) == int(s["candidates_with_zero_votes"].sum())))
        st = loader.load_saluran_stats(g)
        post = st[st["is_postal"]]
        n0 = int((post["voters_total"] == 0).sum())
        out.append(_check(f"GE{g}: postal streams with voters_total = 0 (excluded from turnout)", n0,
                          EXPECTED_GE15_POSTAL_ZERO if g == 15 else "reported", True if g != 15 else n0 == EXPECTED_GE15_POSTAL_ZERO,
                          f"{len(post)} postal streams in total"))
        np_zero = int(((~st["is_postal"]) & (st["voters_total"] == 0)).sum())
        out.append(_check(f"GE{g}: non-postal streams with voters_total = 0", np_zero, 0, np_zero == 0))
        stat_valid = st.groupby("code")["votes_valid"].sum()
        d2 = (stat_valid - s.set_index("code")["total_valid_votes"]).abs().sum()
        out.append(_check(f"GE{g}: saluran stats valid votes = seat valid votes", int(d2), 0, d2 == 0))
    xv = loader.load_cross_validation_summary()
    for r in xv.itertuples():
        out.append(_check(f"{r.election}: existing ballots-vs-stats cross-validation (unmatched/mismatched groups)",
                          f"{r.unmatched_groups}/{r.mismatched_groups}", "0/0",
                          r.unmatched_groups == 0 and r.mismatched_groups == 0, f"{r.matched_groups} groups matched"))
    spr = spr_crosscheck()
    for g, grp in spr.groupby("ge"):
        n_ok = int(grp["votes_match"].sum())
        dup = grp[grp.duplicated("code", keep=False)]["code"].unique()
        bad = grp[~grp["votes_match"] & ~grp["code"].isin(dup)]["kawasan"].tolist()
        detail = (f"{grp['code'].nunique()} seats listed by SPR. "
                  + (f"SPR lists 2 winners for {', '.join(dup)}. " if len(dup) else "")
                  + (f"Winner votes differ for: {', '.join(bad)}. " if bad else "")
                  + "Processed (MECo-derived) values are kept; differences are reported, not corrected.")
        row = _check(f"GE{g}: winner votes match SPR open-data winner table (independent source)",
                     f"{n_ok}/{len(grp)}", "all listed", n_ok == len(grp), detail)
        if n_ok != len(grp):
            row["status"] = "WARN"  # cross-source discrepancy, documented for review
        out.append(row)
    return pd.DataFrame(out)


def spr_crosscheck() -> pd.DataFrame:
    spr = loader.load_spr_winners()
    if spr.empty:
        return pd.DataFrame(columns=["ge", "code", "votes_match"])
    seats = loader.all_seats()[["ge", "code", "seat", "leading_votes", "majority", "leading_coalition", "leading_party"]]
    m = spr.merge(seats, on=["ge", "code"], how="left")
    m["spr_votes"] = pd.to_numeric(m["spr_votes"], errors="coerce")
    m["spr_majority"] = pd.to_numeric(m["spr_majority"], errors="coerce")
    m["votes_match"] = m["spr_votes"] == m["leading_votes"]
    m["majority_match"] = m["spr_majority"] == m["majority"]
    return m


def coverage_matrix() -> pd.DataFrame:
    rows = []
    t = loader.seat_turnout()
    for g in C.ELECTIONS:
        s = loader.load_seats(g)
        tt = t[t["ge"] == g]
        rows.append({"election": f"GE{g}", "date": C.ELECTION_DATES[g], "seats": len(s),
                     "seats_with_vote_data": int(s["has_vote_data"].sum()),
                     "candidate_records": len(loader.load_candidates(g)),
                     "saluran_stat_rows": len(loader.load_saluran_stats(g)),
                     "seats_with_valid_turnout": int(tt["turnout_valid"].sum()),
                     "peninsular_boundary": C.DELIMITATION["Peninsular"][g],
                     "sabah_boundary": C.DELIMITATION["Sabah"][g],
                     "sarawak_boundary": C.DELIMITATION["Sarawak"][g]})
    return pd.DataFrame(rows)
