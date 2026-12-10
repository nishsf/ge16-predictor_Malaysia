"""Local areas: DUN seats, polling districts (DM) and polling channels (saluran).

Two different kinds of vote are kept apart throughout:
  * state election results in a DUN seat (headline file), and
  * parliamentary votes cast inside a DUN area or polling district (channel files).
The second is NOT a DUN result: voters chose between parliamentary candidates.

Cross-election comparison is allowed only where it can be supported:
  * DUN seats: both elections on the same boundary vintage;
  * polling districts: GE14 -> GE15 outside Sabah, and GE12 -> GE13, for districts
    whose code AND name are unchanged. Codes alone are not enough: they were
    reassigned at redelineation. Channels are never compared between elections.
"""
from __future__ import annotations

import pandas as pd

from . import blocs, config as C, loader

MIN_VOTES = 30  # channels with fewer valid votes are not broken down by party
DM_PATTERN = r"^(\d{3})/(\d{2})/(\w{2})\s+(.*)$"
FEDERAL_TERRITORIES = ("W.P. Kuala Lumpur", "W.P. Labuan", "W.P. Putrajaya")


def _split_dm(df: pd.DataFrame) -> pd.DataFrame:
    k = df["dm"].str.extract(DM_PATTERN)
    df["dm_code"] = df["dm"].str.slice(0, 9)
    df["dm_name"] = k[3]
    df["dun_code"] = ("N." + k[1]).where(k[1] != "00")
    df["stream"] = "ordinary"
    df.loc[k[2] == "UP", "stream"] = "postal"
    df.loc[(k[2] != "UP") & df["dm"].str.contains("Undi Awal", regex=False), "stream"] = "early"
    return df


@loader.cached_frame
def channel_votes(ge: int) -> pd.DataFrame:
    """Votes per candidate per channel. Candidate attributes such as ethnicity are not loaded."""
    path = loader._latest_raw(f"saluran_ballots_ge{ge}", f"ge{ge}_ballots.parquet")
    df = pd.read_parquet(path, columns=["state", "seat", "dm", "pm", "saluran", "candidate_uid", "name_on_ballot",
                                        "party", "party_uid", "coalition", "votes"])
    df["code"] = df["seat"].str.slice(0, 5)
    df["bloc"] = blocs.candidate_bloc(df)
    return _split_dm(df)


@loader.cached_frame
def channel_stats(ge: int) -> pd.DataFrame:
    return _split_dm(loader.load_saluran_stats(ge))


def _turnout(st: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Ballots issued over registered voters, for streams that have a roll."""
    g = st[st["voters_total"] > 0].groupby(by)[["voters_total", "ballots_issued", "votes_valid", "votes_rejected",
                                                "ballots_not_returned"]].sum()
    g["turnout"] = g["ballots_issued"] / g["voters_total"] * 100
    return g.reset_index()


# --------------------------------------------------------------------------- DUN: parliamentary vote inside it
@loader.cached_frame
def dun_areas() -> pd.DataFrame:
    """Every DUN (GE15 delimitation) with the parliamentary seat it lies in."""
    s = channel_stats(15)
    d = s[s["dun_code"].notna()][["state", "code", "seat", "dun_code"]].drop_duplicates()
    return d.sort_values(["state", "dun_code"]).reset_index(drop=True)


@loader.cached_frame
def parliament_vote_by_dun(ge: int) -> pd.DataFrame:
    """Parliamentary votes cast inside each DUN area (ordinary and early; postal votes have no DUN)."""
    v = channel_votes(ge)
    v = v[v["dun_code"].notna() & (v["stream"] != "postal")]
    g = v.groupby(["state", "code", "dun_code", "bloc"], as_index=False)["votes"].sum()
    g["share"] = g["votes"] / g.groupby(["state", "dun_code"])["votes"].transform("sum") * 100
    g["ge"] = ge
    return g


# --------------------------------------------------------------------------- DUN: state elections
def dun_vintage(state: str, date) -> str:
    """Boundary vintage a state election was held on (inferred from seat numbers and names in the data)."""
    d = pd.Timestamp(date)
    if state == "Sabah":
        return "2003" if d < pd.Timestamp("2020-01-01") else "2019"
    if state == "Sarawak":
        return "2005" if d < pd.Timestamp("2016-01-01") else "2015"
    return "2003" if d < pd.Timestamp("2018-01-01") else "2018"


@loader.cached_frame
def dun_candidates() -> pd.DataFrame:
    """Candidates in state general elections and DUN by-elections since 2008 with a declared result."""
    b = loader.load_headline_ballots()
    if b.empty:
        return b
    b = b[(b["date"] >= "2008-01-01") & b["seat"].str.startswith("N.") & (b["result"] != "pending")].copy()
    b["dun_code"] = b["seat"].str.extract(r"^(N\.\d+)")[0]
    b["dun_name"] = b["seat"].str.replace(r"^N\.\d+\s+", "", regex=True)
    b["bloc"] = blocs.candidate_bloc(b)
    b["is_by"] = b["election"] == "BY-ELECTION"
    b["label"] = b["date"].dt.strftime("%b %Y") + b["is_by"].map({True: " (by-election)", False: ""})
    b["vintage"] = [dun_vintage(s, d) for s, d in zip(b["state"], b["date"])]
    b["share"] = b["votes"] / b.groupby(["state", "dun_code", "date"])["votes"].transform("sum") * 100
    return b.sort_values(["state", "dun_code", "date", "rank"]).reset_index(drop=True)


@loader.cached_frame
def dun_results() -> pd.DataFrame:
    """One row per DUN contest: winner, margin, turnout."""
    b = dun_candidates()
    if b.empty:
        return b
    key = ["state", "dun_code", "date"]
    g = b.groupby(key)
    first = b[b["result"].isin(["won", "won_uncontested"])].drop_duplicates(key).set_index(key)
    out = first[["dun_name", "label", "is_by", "vintage", "bloc", "party", "name_on_ballot", "votes", "share", "result"]].copy()
    second = b[b["rank"] == 2].drop_duplicates(key).set_index(key)
    out["runner_up"], out["runner_up_share"] = second["bloc"], second["share"]
    out["margin_pp"] = out["share"] - out["runner_up_share"]
    out["candidates"] = g.size()
    out["valid_votes"] = g["votes"].sum()
    s = loader.load_headline_stats()
    s = s[s["seat"].str.startswith("N.") & (s["voters_total"] > 0)].copy()
    s["dun_code"] = s["seat"].str.extract(r"^(N\.\d+)")[0]
    s = s.drop_duplicates(key).set_index(key)
    out["roll"], out["turnout"] = s["voters_total"], s["ballots_issued"] / s["voters_total"] * 100
    out.loc[out["result"] == "won_uncontested", ["share", "margin_pp", "turnout"]] = None
    return out.rename(columns={"bloc": "winner_bloc", "party": "winner_party", "name_on_ballot": "winner"}).reset_index()


def latest_dun_results(state: str | None = None) -> pd.DataFrame:
    """Most recent declared contest in each DUN of the current delimitation, by-elections included."""
    r = dun_results()
    if r.empty:
        return r
    if state:
        r = r[r["state"] == state]
    r = r.sort_values("date").groupby(["state", "dun_code"]).tail(1)
    return r.merge(dun_areas(), on=["state", "dun_code"], how="inner").sort_values(["state", "dun_code"]).reset_index(drop=True)


def dun_swing(state: str, dun_code: str) -> pd.DataFrame:
    """Change in vote share between consecutive state general elections on the SAME boundaries.
    Each bloc is measured against the earlier vote of the parties that formed it in that state."""
    b = dun_candidates()
    b = b[(b["state"] == state) & ~b["is_by"]]
    dates = sorted(b["date"].dt.year.unique())
    rows = []
    for y0, y1 in zip(dates, dates[1:]):
        t1, t0 = b[b["date"].dt.year == y1], b[b["date"].dt.year == y0]
        if t1["vintage"].iloc[0] != t0["vintage"].iloc[0]:
            continue
        pmap = t1[t1["party"] != "BEBAS"].groupby("party_uid")["bloc"].agg(lambda s: s.mode()[0])
        now = t1[t1["dun_code"] == dun_code]
        was = t0[t0["dun_code"] == dun_code]
        if (now["result"] == "won_uncontested").any() or (was["result"] == "won_uncontested").any():
            continue
        was = was.assign(b=was["party_uid"].map(pmap)).dropna(subset=["b"])
        was_share, now_share = was.groupby("b")["share"].sum(), now.groupby("bloc")["share"].sum()
        for bl in now_share.index.intersection(was_share.index):
            rows.append({"transition": f"{y0}→{y1}", "bloc": bl, "before": was_share[bl], "after": now_share[bl],
                         "swing_pp": now_share[bl] - was_share[bl]})
    return pd.DataFrame(rows, columns=["transition", "bloc", "before", "after", "swing_pp"])


def dun_competitiveness(state: str) -> pd.DataFrame:
    r = latest_dun_results(state)
    return r if r.empty else r.sort_values("margin_pp")


def state_vote_in_parliament(code: str) -> pd.DataFrame:
    """Latest state-election votes by bloc, summed over the DUNs inside one parliamentary seat."""
    a = dun_areas()
    a = a[a["code"] == code]
    b = dun_candidates()
    if a.empty or b.empty:
        return pd.DataFrame(columns=["bloc", "votes", "share", "label", "duns_contested"])
    # votes > 0 skips a partly pending election in which only unopposed seats are decided
    b = b[(b["state"] == a["state"].iloc[0]) & ~b["is_by"] & b["dun_code"].isin(a["dun_code"]) & (b["votes"] > 0)]
    b = b[b["date"].dt.year == b["date"].dt.year.max()]
    g = b.groupby("bloc").agg(votes=("votes", "sum"), duns_contested=("dun_code", "nunique")).reset_index()
    g["share"] = g["votes"] / g["votes"].sum() * 100
    g["label"] = b["date"].max().strftime("%B %Y")
    return g.sort_values("votes", ascending=False)


# --------------------------------------------------------------------------- polling districts
def dm_results(ge: int, code: str) -> pd.DataFrame:
    """Ordinary polling districts of one parliamentary seat: leading bloc, shares, turnout."""
    v = channel_votes(ge)
    v = v[(v["code"] == code) & (v["stream"] == "ordinary")]
    g = v.groupby(["dm_code", "dm_name", "dun_code", "bloc"], as_index=False, dropna=False)["votes"].sum()
    wide = g.pivot_table(index=["dm_code", "dm_name"], columns="bloc", values="votes", aggfunc="sum", fill_value=0)
    if wide.empty:
        return pd.DataFrame()
    tot = wide.sum(axis=1)
    share = wide.div(tot.where(tot > 0), axis=0) * 100
    share = share.where(tot >= MIN_VOTES)  # too few votes: counts only, no party breakdown
    out = pd.DataFrame({"valid_votes": tot, "leader": wide.idxmax(axis=1).where(tot >= MIN_VOTES),
                        "leader_share": share.max(axis=1)})
    s = share.apply(lambda r: r.nlargest(2).iloc[-1] if r.notna().sum() > 1 else float("nan"), axis=1)
    out["margin_pp"] = out["leader_share"] - s
    out = out.join(share.add_prefix("share_")).reset_index()
    st = channel_stats(ge)
    t = _turnout(st[(st["code"] == code) & (st["stream"] == "ordinary")], ["dm_code"])
    out = out.merge(t[["dm_code", "voters_total", "turnout", "votes_rejected"]], on="dm_code", how="left")
    out["dun_code"] = out["dm_code"].str.slice(4, 6).map(lambda n: None if n == "00" else f"N.{n}")
    return out


def dm_comparable(state: str, ge_from: int, ge_to: int) -> tuple[bool, str]:
    if (ge_from, ge_to) == (14, 15):
        if state == "Sabah":
            return False, "Sabah's polling districts were renumbered in the 2019 redelineation."
        return True, "Same boundaries, and every district has the same code and name at both elections."
    if (ge_from, ge_to) == (12, 13):
        return True, "Same boundaries. Only districts with the same code and name at both elections are compared."
    return False, "Polling districts were redrawn and renumbered between these elections."


def dm_change(code: str, state: str, ge_from: int, ge_to: int) -> pd.DataFrame:
    """Change per polling district for pairs of elections where it is supported. Blocs are compared
    through the parties that formed them at the later election."""
    ok, _ = dm_comparable(state, ge_from, ge_to)
    if not ok:
        return pd.DataFrame()

    def votes(ge):
        v = channel_votes(ge)
        return v[(v["code"] == code) & (v["stream"] == "ordinary")].copy()

    now, was = votes(ge_to), votes(ge_from)
    pmap = blocs.party_to_bloc(ge_to).set_index("lineage_key")["bloc"]
    was["bloc"] = blocs.lineage_key(was).map(pmap)

    def norm(s):
        return s.str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)

    def share(v):
        tot = v.groupby(["dm_code", "dm_name"])["votes"].sum().rename("tot").reset_index()
        g = v.dropna(subset=["bloc"]).groupby(["dm_code", "dm_name", "bloc"])["votes"].sum().reset_index()
        g = g.merge(tot, on=["dm_code", "dm_name"])
        g["share"] = g["votes"] / g["tot"].where(g["tot"] > 0) * 100
        g["key"] = g["dm_code"] + norm(g["dm_name"])
        return g

    a, b = share(now), share(was)
    m = a.merge(b[["key", "bloc", "share"]], on=["key", "bloc"], suffixes=("_after", "_before"))
    m = m[m["dm_code"].isin(a.loc[a["tot"] >= MIN_VOTES, "dm_code"])]
    m["change_pp"] = m["share_after"] - m["share_before"]
    return m[["dm_code", "dm_name", "bloc", "share_before", "share_after", "change_pp"]].dropna()


# --------------------------------------------------------------------------- channels
def channels(ge: int, code: str, dm_code: str | None = None, stream: str | None = None) -> pd.DataFrame:
    """Channel-level counts. Party shares are withheld where fewer than MIN_VOTES valid votes were cast."""
    st = channel_stats(ge)
    st = st[st["code"] == code]
    v = channel_votes(ge)
    v = v[v["code"] == code]
    if dm_code:
        st, v = st[st["dm_code"] == dm_code], v[v["dm_code"] == dm_code]
    if stream:
        st, v = st[st["stream"] == stream], v[v["stream"] == stream]
    key = ["dm", "pm", "saluran"]
    w = v.pivot_table(index=key, columns="bloc", values="votes", aggfunc="sum", fill_value=0)
    share = w.div(w.sum(axis=1).where(w.sum(axis=1) >= MIN_VOTES), axis=0) * 100
    out = st[key + ["stream", "voters_total", "ballots_issued", "votes_valid", "votes_rejected", "ballots_not_returned"]].copy()
    out["turnout"] = (out["ballots_issued"] / out["voters_total"].where(out["voters_total"] > 0)) * 100
    return out.merge(share.add_prefix("share_").reset_index(), on=key, how="left").reset_index(drop=True)
