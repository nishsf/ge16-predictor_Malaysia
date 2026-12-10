"""Rebuild the processed GE12-GE15 tables from the raw polling-channel ballots, and compare with the stored ones.

The stored tables in data/processed/historical were made without a script in the project. This shows they follow
from the raw files. It writes to demo/outputs/rebuilt and never changes data/.

    python -m demo.src.rebuild
"""
from __future__ import annotations

import pandas as pd

from . import config as C, loader

OUT = C.OUTPUT_DIR / "rebuilt"
ID = ["party_on_ballot", "party_uid", "party", "coalition_uid", "coalition"]


def candidates(ge: int) -> pd.DataFrame:
    b = pd.read_parquet(loader._latest_raw(f"saluran_ballots_ge{ge}", "*.parquet"))
    d = b.groupby(["date", "election", "state", "seat", "candidate_uid"], as_index=False).agg(
        candidate_name=("name_on_ballot", "first"), candidate_name_standard=("name", "first"),
        **{c: (c, "first") for c in ID}, total_votes=("votes", "sum"), channels_recorded=("saluran", "nunique"))
    d["seat_total_votes"] = d.groupby("seat")["total_votes"].transform("sum")
    d["seat_vote_share_pct"] = d["total_votes"] / d["seat_total_votes"].where(d["seat_total_votes"] > 0) * 100
    d["candidate_rank"] = d.groupby("seat")["total_votes"].rank(ascending=False, method="min").astype(int)
    return d


def seats(c: pd.DataFrame) -> pd.DataFrame:
    o = c.sort_values(["seat", "candidate_rank"])
    pos = o.groupby("seat").cumcount()
    one, two = o[pos == 0].set_index("seat"), o[pos == 1].set_index("seat")
    g = c.groupby("seat")
    d = pd.DataFrame({"candidate_count": g.size(), "total_valid_votes": g["total_votes"].sum(),
                      "candidates_with_zero_votes": g["total_votes"].agg(lambda s: int((s == 0).sum())),
                      "leading_candidate": one["candidate_name"], "leading_party_uid": one["party_uid"], "leading_coalition": one["coalition"],
                      "leading_votes": one["total_votes"], "runner_up": two["candidate_name"], "runner_up_votes": two["total_votes"]})
    d["majority"] = d["leading_votes"] - d["runner_up_votes"]
    return d.reset_index()


def compare(mine: pd.DataFrame, stored: pd.DataFrame, key: list) -> dict:
    """Number of differing values per shared column. An empty result means identical."""
    a, b = mine.set_index(key).sort_index(), stored.set_index(key).sort_index()
    if not a.index.equals(b.index):
        return {"rows": len(a.index.symmetric_difference(b.index))}
    out = {}
    for col in a.columns.intersection(b.columns):
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x):
            diff = ~(((x - y).abs() < 1e-6) | (x.isna() & y.isna()))
        else:
            diff = x.fillna("").astype(str) != y.fillna("").astype(str)
        if diff.any():
            out[col] = int(diff.sum())
    return out


def run() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ge in C.ELECTIONS:
        c = candidates(ge)
        s = seats(c)
        c.to_csv(OUT / f"ge{ge}_candidates.csv", index=False)
        s.to_csv(OUT / f"ge{ge}_seats.csv", index=False)
        base = C.HIST_DIR / f"ge{ge}" / f"ge{ge}_parliament_"
        for name, mine, key in [("candidates", c, ["seat", "candidate_uid"]), ("seats", s, ["seat"])]:
            stored = pd.read_csv(f"{base}{name}.csv")
            d = compare(mine, stored, key)
            rows.append({"election": f"GE{ge}", "table": name, "rows": len(stored),
                         "columns_compared": len(mine.columns.intersection(stored.columns)) - len(key),
                         "identical": not d, "differences": "; ".join(f"{k}: {v}" for k, v in d.items())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "comparison.csv", index=False)
    return t


if __name__ == "__main__":
    print(run().to_string(index=False))
