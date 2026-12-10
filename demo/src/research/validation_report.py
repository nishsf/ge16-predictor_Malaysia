"""Full validation of each election, from the raw polling-channel files up. Nothing is corrected: findings are listed.

Severity: ERROR = data that cannot be right · REVIEW = suspicious, needs a person · INFO = a known, explained condition.
"""
from __future__ import annotations

import pandas as pd

from .. import config as C, loader
from .experiments import OUT

CHANNEL = ["seat", "dm", "pm", "saluran"]


def _raw(ge: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = pd.read_parquet(loader._latest_raw(f"saluran_ballots_ge{ge}", "*.parquet"),
                        columns=CHANNEL + ["state", "ballot_order", "candidate_uid", "party_uid", "party", "coalition_uid",
                                           "coalition", "votes", "votes_perc"])
    s = pd.read_parquet(loader._latest_raw(f"saluran_stats_ge{ge}", "*.parquet"))
    return b, s


def check_election(ge: int) -> pd.DataFrame:
    b, s = (x.reset_index(drop=True) for x in _raw(ge))
    rows = []

    def add(severity, check, n, note=""):
        n = int(n)
        rows.append({"election": f"GE{ge}", "check": check, "records": n, "note": note,
                     "result": "OK" if n == 0 else severity})

    # identity
    add("ERROR", "Duplicate candidate records in one channel", b.duplicated(CHANNEL + ["candidate_uid"]).sum())
    add("ERROR", "Duplicate channels in the statistics file", s.duplicated(CHANNEL).sum())
    add("ERROR", "Missing candidate identifier", b["candidate_uid"].isna().sum())
    add("ERROR", "Missing party or coalition identifier", b[["party_uid", "coalition_uid"]].isna().any(axis=1).sum())
    add("ERROR", "Constituency code not in the form P.nnn", (~b["seat"].str.match(r"^P\.\d{3} ")).sum())
    add("ERROR", "Seat codes missing from, or outside, P.001 to P.222",
        len(set(b["seat"].str[:5]) ^ {f"P.{i:03d}" for i in range(1, 223)}))
    add("REVIEW", "One seat code with more than one name", (b.groupby(b["seat"].str[:5])["seat"].nunique() > 1).sum())
    add("REVIEW", "Party identifier with more than one name", (b.groupby("party_uid")["party"].nunique() > 1).sum())
    add("REVIEW", "Coalition identifier with more than one name", (b.groupby("coalition_uid")["coalition"].nunique() > 1).sum())
    multi = b[b["party"] != "BEBAS"].groupby("party_uid")["coalition"].nunique()
    add("REVIEW", "Party standing under more than one coalition", (multi > 1).sum(), ", ".join(multi[multi > 1].index[:8]))
    ind = b[b["party"] == "BEBAS"].groupby("coalition")["candidate_uid"].nunique().drop("ALONE", errors="ignore")
    add("INFO", "Independents standing under a coalition (kept with that coalition)", ind.sum(), ", ".join(ind.index))

    # values
    add("ERROR", "Negative votes", (b["votes"] < 0).sum())
    add("ERROR", "Missing votes", b["votes"].isna().sum())
    tot = b.groupby(CHANNEL)["votes"].transform("sum")
    undefined = b["votes_perc"].isna()
    add("INFO", "Vote percentage undefined (channel with no votes)", (undefined & (tot == 0)).sum(), "0 ÷ 0; kept, never treated as 0%")
    add("ERROR", "Vote percentage missing although votes were cast", (undefined & (tot > 0)).sum())
    calc = b["votes"] / tot.where(tot > 0) * 100
    add("ERROR", "Vote percentage does not match the votes (over 0.1 pp)", ((b["votes_perc"] - calc).abs() > 0.1).sum())
    seat_tot = b.groupby("seat")["votes"].sum()
    walk = seat_tot[seat_tot == 0]
    add("INFO", "Seats with no votes counted (won unopposed)", len(walk), ", ".join(walk.index))
    add("INFO", "Candidate-channel records with zero votes (kept)", (b["votes"] == 0).sum())

    # reconciliation
    m = b.groupby(CHANNEL, as_index=False)["votes"].sum().merge(s, on=CHANNEL, how="outer", indicator=True)
    add("ERROR", "Channels in only one of the two files", (m["_merge"] != "both").sum())
    add("ERROR", "Candidate votes do not sum to valid votes", (m["votes"] != m["votes_valid"]).sum())
    cols = set(s.columns)
    if {"ballots_not_returned", "votes_rejected"} <= cols:
        gap = s["ballots_issued"] - s[["votes_valid", "votes_rejected", "ballots_not_returned"]].sum(axis=1)
        add("REVIEW", "Ballots issued ≠ valid + rejected + not returned", (gap != 0).sum(),
            f"largest gap {int(gap.abs().max())} ballots" if (gap != 0).any() else "")
    postal = s["dm"].str.contains("/UP", regex=False) | (s["pm"] == "Undi Pos")
    add("INFO", "Postal channels with no voter count", (postal & (s["voters_total"] == 0)).sum(), "Excluded from turnout; ballots kept")
    add("ERROR", "Ordinary channels with no voter count", (~postal & (s["voters_total"] == 0) & (s["ballots_issued"] > 0)).sum())
    over = ~postal & (s["ballots_issued"] > s["voters_total"])
    add("REVIEW", "Ordinary channels with more ballots than voters", over.sum())

    # processed tables
    c, st = loader.load_candidates(ge), loader.load_seats(ge)
    raw_c = b.groupby([b["seat"].str[:5], "candidate_uid"])["votes"].sum()
    pro = c.set_index(["code", "candidate_uid"])["total_votes"]
    add("ERROR", "Processed candidate totals differ from the raw channels", (raw_c - pro.reindex(raw_c.index)).fillna(1).ne(0).sum())
    share = c["total_votes"] / c["code"].map(st.set_index("code")["total_valid_votes"]).where(lambda x: x > 0) * 100
    add("ERROR", "Processed vote share is wrong (over 0.01 pp)", ((c["seat_vote_share_pct"] - share).abs() > 0.01).sum())
    n_ch = b.drop_duplicates(CHANNEL).groupby(b["seat"].str[:5]).size()
    rec = c.groupby("code")["channels_recorded"].max()
    add("INFO", "Seats where channels_recorded is not the number of polling channels", (rec != n_ch.reindex(rec.index)).sum(),
        "It counts distinct saluran numbers, not channels contested")
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    d = pd.concat([check_election(g) for g in C.ELECTIONS], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "validation_report.csv", index=False)
    return d
