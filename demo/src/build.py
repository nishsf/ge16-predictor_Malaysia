"""Make the processed tables the forecast needs from the downloaded files. A table that already exists is left alone.

    python -m demo.src.build

Makes, in data/:
  processed/historical/geNN/    candidates and seats, GE12 to GE15, from the polling-channel ballots
  processed/boundary_crosswalk/ how much land each Peninsular seat kept in the 2018 redrawing
  interim/historical_cross_validation/ whether ballots and turnout files agree, channel by channel
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import boundary_audit, config as C, loader, rebuild

CHANNEL = ["date", "election", "state", "seat", "dm", "pm", "saluran"]
SEAT = ["date", "election", "state", "seat"]
CANDIDATE_COLUMNS = SEAT + ["candidate_uid", "candidate_name", "candidate_name_standard", "party_on_ballot", "party_uid", "party",
                            "coalition_uid", "coalition", "total_votes", "channels_recorded", "seat_total_votes",
                            "seat_vote_share_pct", "candidate_rank"]
WHO = {"candidate_name": "", "party_uid": "_party_uid", "party": "_party", "coalition_uid": "_coalition_uid", "coalition": "_coalition",
       "total_votes": "_votes"}
OVERLAP = ["old_code", "old_name", "new_code", "new_name", "overlap_km2", "old_area_km2", "new_area_km2", "pct_of_old_area",
           "pct_of_new_area"]


def seats(c: pd.DataFrame) -> pd.DataFrame:
    """One row per seat: the first two candidates and the gap between them. A seat with one candidate has no runner-up."""
    g = c.groupby(SEAT)["total_votes"]
    d = pd.DataFrame({"candidate_count": g.size(), "total_valid_votes": g.sum(),
                      "candidates_with_zero_votes": g.agg(lambda s: int((s == 0).sum())), "highest_candidate_votes": g.max(),
                      "tied_first_place": c["candidate_rank"].eq(1).groupby([c[k] for k in SEAT]).sum() > 1})
    o = c.sort_values("candidate_rank", kind="stable")
    place = o.groupby("seat").cumcount()
    for n, who in enumerate(["leading", "runner_up"]):
        names = {k: who + v for k, v in WHO.items()} | {"candidate_name": "leading_candidate" if n == 0 else "runner_up"}
        d = d.join(o[place == n].set_index(SEAT)[list(WHO)].rename(columns=names))
    d["majority"] = d["leading_votes"] - d["runner_up_votes"]
    return d.reset_index()


def overlap() -> pd.DataFrame:
    d = boundary_audit.overlap("Peninsular", "2003", "2018", keep_geom_type=False)
    return d[OVERLAP].sort_values(["old_code", "overlap_km2"], ascending=[True, False], kind="stable")


def cross_validation() -> pd.DataFrame:
    """Do the candidates' votes in each polling channel add up to the valid votes in the turnout file?"""
    rows = []
    for ge in C.ELECTIONS:
        b = pd.read_parquet(loader._latest_raw(f"saluran_ballots_ge{ge}", "*.parquet"), columns=CHANNEL + ["votes"])
        s = pd.read_parquet(loader._latest_raw(f"saluran_stats_ge{ge}", "*.parquet"), columns=CHANNEL + ["votes_valid"])
        x = b.groupby(CHANNEL)["votes"].sum().reset_index()
        y = s.groupby(CHANNEL)["votes_valid"].sum().reset_index()
        m = x.merge(y, on=CHANNEL, how="outer", indicator=True)
        both = m[m["_merge"] == "both"]
        wrong = int((both["votes"] != both["votes_valid"]).sum())
        rows.append({"election": f"GE{ge}", "ballot_rows": len(b), "stats_rows": len(s), "ballot_channel_groups": len(x),
                     "stats_channel_groups": len(y), "matched_groups": len(both), "unmatched_groups": len(m) - len(both),
                     "mismatched_groups": wrong, "exact_matches": len(both) - wrong})
    return pd.DataFrame(rows)


def targets() -> dict:
    """Each file and how to make it."""
    out = {}
    for ge in C.ELECTIONS:
        base = C.HIST_DIR / f"ge{ge}"
        out[base / f"ge{ge}_parliament_candidates.csv"] = lambda ge=ge: rebuild.candidates(ge).sort_values(
            SEAT + ["candidate_uid"])[CANDIDATE_COLUMNS]
        out[base / f"ge{ge}_parliament_seats.csv"] = lambda ge=ge: seats(rebuild.candidates(ge))
    out[C.BOUNDARY_AUDIT_DIR / "peninsular_2003_to_2018_overlap.csv"] = overlap
    out[C.XVAL_DIR / "historical_cross_validation_summary.csv"] = cross_validation
    return out


def run() -> list[Path]:
    """Make whatever is missing. Returns the files made."""
    made = []
    for path, make in targets().items():
        if path.exists():
            continue
        d = make()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # so that an interrupted run never leaves half a table behind
        d.to_csv(part, index=False)
        part.replace(path)
        made.append(path)
    return made


if __name__ == "__main__":
    files = run()
    print("\n".join(str(f.relative_to(C.PROJECT_DIR)) for f in files) or "Nothing to make: every processed table is already there.")
