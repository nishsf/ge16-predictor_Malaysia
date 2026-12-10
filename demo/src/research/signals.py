"""Would state elections and by-elections held between general elections have improved the forecast?

Seat forecast tested: (1 - w) x last general election + w x the latest state election or by-election in that seat.
w = 0 is the published forecast. Rule fixed before looking at any result: use a signal only if one weight cuts the
vote-share error by at least 5% overall, cuts it in at least two of the three elections, and does not call fewer
seats correctly overall.

Comparable contests only: a seat's signal is used when every bloc with at least 5% of its vote last time also stood in
the later contest (in every DUN, for state elections). Otherwise a pact, such as PH and BN sharing out seats in 2023,
would look like a collapse in support for whichever partner stood aside. Results without this filter are kept for
comparison.

State elections on the same day as a general election (or within 60 days) tell us nothing new and are left out.
"""
from __future__ import annotations

import pandas as pd

from .. import backtest as B, blocs, config as C, features as F, loader, local, models as M, state_elections as SE

WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
GAP_DAYS = 60
NOW = "2100-01-01"
MIN_SHARE = 5.0


@loader.cached_frame
def dun_parents() -> pd.DataFrame:
    """Parliamentary seat that contains each DUN, for every boundary vintage."""
    rows = []
    for region, vintages in {"Peninsular": ["2003", "2018"], "Sabah": ["2003", "2019"], "Sarawak": ["2005", "2015"]}.items():
        for v in vintages:
            g = loader.load_area_boundaries("dun", region, v)
            rows.append(pd.DataFrame({"state": g["state"], "code": g["code"], "vintage": v,
                                      "dun_code": g["dun"].str.extract(r"^(N\.\d+)")[0]}))
    return pd.concat(rows).drop_duplicates(["state", "vintage", "dun_code"]).reset_index(drop=True)


def _lineage_shares(v: pd.DataFrame, target_ge: int) -> pd.DataFrame:
    """Votes -> share per (code, bloc), with parties put in the bloc they belong to at the target election."""
    pmap = blocs.party_to_bloc(min(target_ge, 15)).set_index("lineage_key")["bloc"]
    v = v.assign(bloc=blocs.lineage_key(v).map(pmap))
    total = v.groupby("code")["votes"].sum()
    g = v.dropna(subset=["bloc"]).groupby(["code", "bloc"])["votes"].sum().rename("votes").reset_index()
    g["signal"] = g["votes"] / g["code"].map(total) * 100
    area = v["dun_code"] if "dun_code" in v else v["code"]
    stood = v.assign(area=area).dropna(subset=["bloc"]).groupby(["code", "bloc"])["area"].nunique()
    n = area.groupby(v["code"]).nunique()
    g["stood_everywhere"] = [stood.get((c, b), 0) == n[c] for c, b in zip(g["code"], g["bloc"])]
    return g[["code", "bloc", "signal", "stood_everywhere"]]


def comparable_seats(target_ge: int, signal: pd.DataFrame) -> set:
    t = F.transition(target_ge)
    t = t[t["code"].isin(signal["code"])]
    t = t.assign(last=M.make("persistence").predict(t))
    big = t[t["last"] >= MIN_SHARE].merge(signal, on=["code", "bloc"], how="left")
    return set(big.groupby("code")["stood_everywhere"].agg(lambda s: s.eq(True).all()).loc[lambda s: s].index)


def _completed(d: pd.DataFrame) -> pd.DataFrame:
    """Drop elections still under way: their unopposed wins are already in the file."""
    done = SE.elections().query("status == 'completed'")[["state", "election"]]
    return d.merge(done, on=["state", "election"])


def _window(target_ge: int):
    lo = pd.Timestamp(C.ELECTION_DATES[target_ge - 1]) + pd.Timedelta(days=GAP_DAYS)
    hi = pd.Timestamp(C.ELECTION_DATES.get(target_ge, NOW)) - pd.Timedelta(days=1)
    return lo, hi


def state_signal(target_ge: int) -> pd.DataFrame:
    lo, hi = _window(target_ge)
    d = local.dun_candidates()
    d = _completed(d[~d["is_by"] & d["date"].between(lo, hi)])
    if d.empty:
        return pd.DataFrame(columns=["code", "bloc", "signal", "stood_everywhere", "source"])
    last = d.groupby("state")["date"].transform("max")
    d = d[d["date"] == last].merge(dun_parents(), on=["state", "vintage", "dun_code"], how="left")
    if d["code"].isna().any():
        raise ValueError(f"DUNs without a parent seat: {d[d['code'].isna()][['state', 'dun_code']].drop_duplicates().head().values}")
    src = d.drop_duplicates("code").set_index("code").apply(lambda r: f"{r['state']} {r['date']:%b %Y}", axis=1)
    s = _lineage_shares(d, target_ge)
    return s.assign(source=s["code"].map(src))


def by_election_signal(target_ge: int) -> pd.DataFrame:
    lo, hi = _window(target_ge)
    b = loader.load_headline_ballots()
    b = b[(b["election"] == "BY-ELECTION") & b["seat"].str.startswith("P.") & b["date"].between(lo, hi) & (b["result"] != "pending")].copy()
    b["code"] = b["seat"].str[:5]
    # A by-election fought on old boundaries says little about a seat that was then redrawn.
    region = b["state"].map(C.region_of)
    b = b[[F.comparability(c, r, target_ge - 1, target_ge) not in F.NOT_COMPARABLE for c, r in zip(b["code"], region)]]
    b = b[b["date"] == b.groupby("code")["date"].transform("max")]
    src = b.drop_duplicates("code").set_index("code").apply(lambda r: f"{r['seat']} {r['date']:%b %Y}", axis=1)
    s = _lineage_shares(b, target_ge)
    return s.assign(source=s["code"].map(src))


KINDS = {"State elections": state_signal, "By-elections": by_election_signal}


def blended(target_ge: int, signal: pd.DataFrame, w: float) -> pd.DataFrame:
    """Seats that have a signal, forecast with weight w on it."""
    t = F.transition(target_ge)
    t = t[t["code"].isin(signal["code"]) & t["has_vote_data"]].copy()
    t = t.merge(signal, on=["code", "bloc"], how="left")
    t["source"] = t["source"].fillna(t["code"].map(signal.drop_duplicates("code").set_index("code")["source"]))
    base = M.make("persistence").predict(t)
    t["pred_share"] = (1 - w) * base + w * M.normalise(t.assign(raw_pred=t["signal"].fillna(0.0)))
    return t


def backtest(comparable_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per kind x target x weight, per-source detail)"""
    rows, detail = [], []
    for kind, fn in KINDS.items():
        for t in B.TARGETS:
            sig = fn(t)
            if comparable_only and len(sig):
                sig = sig[sig["code"].isin(comparable_seats(t, sig))]
            if sig.empty:
                continue
            for w in WEIGHTS:
                p = blended(t, sig, w)
                rows.append({"signal": kind, "target": f"GE{t}", "weight": w, **_score(p)})
                for src, g in p.groupby("source"):
                    detail.append({"signal": kind, "target": f"GE{t}", "source": src, "weight": w, **_score(g)})
    return pd.DataFrame(rows), pd.DataFrame(detail)


def _score(p: pd.DataFrame) -> dict:
    s = B.score(p)
    return {"seats": s["seats"], "correct": int(round(s["winner_accuracy"] * s["seats"])), "rows": s["rows"], "mae_pp": s["share_mae_pp"]}


def verdict(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, g in summary.groupby("signal"):
        base = g[g["weight"] == 0].set_index("target")
        for w, x in g[g["weight"] > 0].groupby("weight"):
            x = x.set_index("target").reindex(base.index)
            m0, m1 = ((d["mae_pp"] * d["rows"]).sum() / d["rows"].sum() for d in (base, x))
            rows.append({"signal": kind, "weight": w, "seats": int(x["seats"].sum()), "error_without_pp": m0, "error_with_pp": m1,
                         "change_pct": (m1 / m0 - 1) * 100, "elections_improved": int((x["mae_pp"] < base["mae_pp"]).sum()),
                         "elections": len(base), "seats_correct_without": int(base["correct"].sum()),
                         "seats_correct_with": int(x["correct"].sum())})
    v = pd.DataFrame(rows)
    v["passes_rule"] = (v["change_pct"] <= -5) & (v["elections_improved"] >= 2) & (v["seats_correct_with"] >= v["seats_correct_without"])
    return v


def ge16_context() -> pd.DataFrame:
    """State elections since GE15: how often PH and BN faced each other. At GE15 they did in almost every seat."""
    d = local.dun_candidates()
    d = d[~d["is_by"] & (d["date"] > pd.Timestamp(C.ELECTION_DATES[15]) + pd.Timedelta(days=GAP_DAYS))]
    d = _completed(d)
    d = d[d["date"] == d.groupby("state")["date"].transform("max")]
    s = d.groupby(["state", "date", "dun_code"])["bloc"].agg(set).reset_index()
    s["both"] = s["bloc"].map(lambda x: {"PH", "BN"} <= x)
    return s.groupby(["state", "date"]).agg(dun_seats=("both", "size"), ph_and_bn_both_stood=("both", "sum")).reset_index()


def ge16_usable() -> pd.DataFrame:
    """Seats where a contest since GE15 passes the comparable-contest test, and what it would say."""
    out = []
    for kind, fn in KINDS.items():
        sig = fn(F.FUTURE_GE)
        ok = comparable_seats(F.FUTURE_GE, sig)
        out.append({"signal": kind, "seats_with_a_contest": sig["code"].nunique(), "seats_comparable": len(ok),
                    "where": ", ".join(sorted(sig[sig["code"].isin(ok)]["source"].unique()))})
    return pd.DataFrame(out)


def ge16_alternative(w: float = 0.25) -> pd.DataFrame:
    """Seats whose forecast winner would change if usable signals had weight w. Not applied to the forecast."""
    rows = []
    for kind, fn in KINDS.items():
        sig = fn(F.FUTURE_GE)
        sig = sig[sig["code"].isin(comparable_seats(F.FUTURE_GE, sig))]
        if sig.empty:
            continue
        p = blended(F.FUTURE_GE, sig, w)
        p["base"] = M.make("persistence").predict(p)
        a, b = M.winners(p, "base"), M.winners(p, "pred_share")
        x = p.drop_duplicates("code").set_index("code")[["seat", "state", "source"]].join(a[["winner", "margin"]]).join(
            b[["winner", "margin"]], rsuffix="_with_signal")
        rows.append(x.assign(signal=kind).reset_index())
    cols = ["code", "seat", "state", "source", "winner", "margin", "winner_with_signal", "margin_with_signal", "signal"]
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def run() -> dict:
    s, d = backtest()
    s0, _ = backtest(comparable_only=False)
    return {"signals_verdict_unfiltered": verdict(s0), "signals_ge16_usable": ge16_usable(), "signals_ge16_alternative": ge16_alternative(),
            "signals_summary": s, "signals_detail": d, "signals_verdict": verdict(s), "signals_ge16_context": ge16_context()}
