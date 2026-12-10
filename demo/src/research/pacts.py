"""Using state elections fought under a pact, when one partner stands aside for the other.

Method, fixed before any result was seen:
  1. Two main blocs are pact partners in a state election if they met in at most a quarter of the DUNs that the one
     with fewer candidates contested (and each stood in at least three).
  2. DUN by DUN, if a main bloc (at least 5% of the seat's vote last time) did not stand:
       a partner stood   -> the partner's vote is split between them in the ratio of the last general election;
       none stood        -> it keeps its share from the last general election, and the others divide the rest.
  3. Judged at the weight already chosen in signals.py (0.25), by the same rule, on seats that study had to leave out.

Step 2 assumes a partner's voters follow the pact. transfer() estimates how far they did, and
negeri_sembilan_test() checks the result against an election where both partners stood again.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .. import backtest as B, blocs, config as C, features as F, loader, local, models as M
from . import signals as G

WEIGHT = 0.25
MEET_MAX = 0.25
MIN_DUNS = 3


def candidates(target_ge: int) -> pd.DataFrame:
    """Latest state election per state in the window before target_ge: one row per (DUN, bloc at the target)."""
    lo, hi = G._window(target_ge)
    d = local.dun_candidates()
    d = G._completed(d[~d["is_by"] & d["date"].between(lo, hi)])
    if d.empty:
        return d
    d = d[d["date"] == d.groupby("state")["date"].transform("max")]
    d = d.merge(G.dun_parents(), on=["state", "vintage", "dun_code"], how="left")
    pmap = blocs.party_to_bloc(min(target_ge, 15)).set_index("lineage_key")["bloc"]
    d["bloc"] = blocs.lineage_key(d).map(pmap).fillna("OTHER")
    d["source"] = d["state"] + d["date"].dt.strftime(" %b %Y")
    g = d.groupby(["state", "date", "source", "code", "dun_code", "bloc"], as_index=False)["votes"].sum()
    total = g.groupby(["state", "dun_code"])["votes"].transform("sum")
    g = g[total > 0].copy()  # a DUN won unopposed has no votes to read
    g["share"] = g["votes"] / total[total > 0] * 100
    return g


def base_shares(target_ge: int) -> pd.DataFrame:
    t = F.transition(target_ge)
    return t.assign(base=M.make("persistence").predict(t))[["code", "bloc", "base"]]


def find_pacts(d: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """Partner pairs per state. `main`: (code, bloc) pairs that count as main blocs."""
    rows = []
    for state, g in d.groupby("state"):
        blocs_here = set(main[main["code"].isin(g["code"])]["bloc"])
        stood = {b: set(x["dun_code"]) for b, x in g.groupby("bloc") if b in blocs_here and b not in ("OTHER", "IND")}
        for i, a in enumerate(sorted(stood)):
            for b in sorted(stood)[i + 1:]:
                small = min(len(stood[a]), len(stood[b]))
                both = len(stood[a] & stood[b])
                rows.append({"state": state, "source": g["source"].iloc[0], "bloc_a": a, "bloc_b": b, "duns_a": len(stood[a]),
                             "duns_b": len(stood[b]), "met_in": both, "pact": small >= MIN_DUNS and both <= MEET_MAX * small})
    return pd.DataFrame(rows, columns=["state", "source", "bloc_a", "bloc_b", "duns_a", "duns_b", "met_in", "pact"])


def impute_dun(observed: dict, base: dict, partners: set) -> dict:
    """Shares in one DUN as if every main bloc had stood. observed, base: bloc -> %. partners: frozenset pairs."""
    out, absent = dict(observed), [b for b in base if b not in observed]
    alone = []
    for m in absent:
        here = [p for p in observed if frozenset((m, p)) in partners and base.get(p, 0) > 0]
        if not here:
            alone.append(m)
    for p in observed:
        team = [m for m in absent if m not in alone and frozenset((m, p)) in partners]
        if team and base.get(p, 0) > 0:
            total = base[p] + sum(base[m] for m in team)
            for m in team:
                out[m] = out.get(m, 0.0) + observed[p] * base[m] / total
            out[p] = observed[p] * base[p] / total
    kept = sum(base[m] for m in alone)
    scale = (100 - kept) / sum(out.values())
    out = {b: s * scale for b, s in out.items()}
    out.update({m: base[m] for m in alone})
    return out


def signal(target_ge: int) -> pd.DataFrame:
    """(code, bloc) -> share the state election implies if every main bloc had stood."""
    d = candidates(target_ge)
    if d.empty:
        return pd.DataFrame(columns=["code", "bloc", "signal", "source", "imputed"])
    base = base_shares(target_ge)
    main = base[base["base"] >= G.MIN_SHARE]
    pacts = find_pacts(d, main)
    partner_of = {s: {frozenset((r.bloc_a, r.bloc_b)) for r in g[g["pact"]].itertuples()} for s, g in pacts.groupby("state")}
    main_of = {c: g.set_index("bloc")["base"].to_dict() for c, g in main.groupby("code")}
    rows = []
    for (state, src, code, dun), g in d.groupby(["state", "source", "code", "dun_code"]):
        if code not in main_of:
            continue
        obs = g.set_index("bloc")["share"].to_dict()
        for b, s in impute_dun(obs, main_of[code], partner_of.get(state, set())).items():
            rows.append((code, src, b, s, g["votes"].sum(), not set(main_of[code]) <= set(obs)))
    x = pd.DataFrame(rows, columns=["code", "source", "bloc", "share", "w", "imputed"])
    x["sw"] = x["share"] * x["w"]
    votes = d.groupby("code")["votes"].sum()
    out = x.groupby(["code", "source", "bloc"], as_index=False)["sw"].sum()
    out["signal"] = out["sw"] / out["code"].map(votes)
    out["imputed"] = out["code"].map(x.groupby("code")["imputed"].any())
    return out.drop(columns="sw")


def backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every weight, on seats the earlier study left out, and on all seats; with the same seats read naively."""
    rows, detail = [], []
    for t in B.TARGETS:
        fixed, raw = signal(t), G.state_signal(t)
        if fixed.empty:
            continue
        ok = G.comparable_seats(t, raw)
        for label, keep in (("Left out before", set(fixed["code"]) - ok), ("All seats", set(fixed["code"]))):
            for method, sig in (("Pact-adjusted", fixed), ("Read naively", raw)):
                s = sig[sig["code"].isin(keep)]
                for w in G.WEIGHTS:
                    p = G.blended(t, s, w)
                    rows.append({"signal": f"{label} | {method}", "seats_group": label, "method": method, "target": f"GE{t}", "weight": w, **G._score(p)})
                    if method == "Pact-adjusted" and label == "Left out before" and w in (0, WEIGHT):
                        for src, g in p.groupby("source"):
                            detail.append({"target": f"GE{t}", "source": src, "weight": w, **G._score(g)})
    return pd.DataFrame(rows), pd.DataFrame(detail)


# ------------------------------------------------------------------ natural experiment
def negeri_sembilan_test() -> pd.DataFrame:
    """Predict Negeri Sembilan's 2026 state election (PH and BN both standing) from GE15, with and without 2023's
    pact election. A state election is not a general election, so this tests the pact step, not the forecast."""
    pmap = blocs.party_to_bloc(15).set_index("lineage_key")["bloc"]
    c = local.dun_candidates()
    c = c[(c["state"] == "Negeri Sembilan") & ~c["is_by"] & (c["date"] > C.ELECTION_DATES[15])].copy()
    c["bloc"] = blocs.lineage_key(c).map(pmap).fillna("OTHER")
    c["year"] = c["date"].dt.year
    v = c.groupby(["year", "dun_code", "bloc"])["votes"].sum().reset_index()
    v["share"] = v["votes"] / v.groupby(["year", "dun_code"])["votes"].transform("sum") * 100
    obs = {y: {k: g.set_index("bloc")["share"].to_dict() for k, g in x.groupby("dun_code")} for y, x in v[v["votes"] > 0].groupby("year")}
    base = local.parliament_vote_by_dun(15)
    base = {k: g.set_index("bloc")["share"].to_dict() for k, g in base[base["state"] == "Negeri Sembilan"].groupby("dun_code")}
    big3, pact = ["PH", "BN", "PN"], {frozenset(("PH", "BN"))}
    rows = []
    for dun, actual in obs[2026].items():
        if not {"PH", "BN"} <= set(actual) or dun not in obs[2023]:
            continue
        here = [b for b in big3 if b in actual]
        b0 = {b: base[dun].get(b, 0.0) for b in big3}
        ways = {"GE15 result only": b0, "2023 read naively": {b: obs[2023][dun].get(b, 0.0) for b in big3},
                "2023 pact-adjusted": impute_dun(obs[2023][dun], {b: s for b, s in b0.items() if s >= G.MIN_SHARE}, pact)}

        def norm(s):
            tot = sum(s.get(b, 0.0) for b in here)
            return {b: s.get(b, 0.0) / tot * 100 for b in here}
        a, n = norm(actual), {k: norm(s) for k, s in ways.items()}
        for k in list(n):
            if k != "GE15 result only":
                n[f"{k}, quarter weight"] = {b: (1 - WEIGHT) * n["GE15 result only"][b] + WEIGHT * n[k][b] for b in here}
        for k, s in n.items():
            rows.append({"method": k, "dun": dun, "error": np.mean([abs(s[b] - a[b]) for b in here]), "ph_error": s["PH"] - a["PH"],
                         "bn_error": s["BN"] - a["BN"], "right": max(s, key=s.get) == max(a, key=a.get)})
    r = pd.DataFrame(rows)
    return r.groupby("method").agg(duns=("dun", "size"), average_error_pp=("error", "mean"), ph_bias_pp=("ph_error", "mean"),
                                   bn_bias_pp=("bn_error", "mean"), winners_right=("right", "sum")).reset_index().sort_values("average_error_pp")


# ------------------------------------------------------------------ did voters follow the pact?
STATES_2023 = {"Selangor": "sgr", "Pulau Pinang": "png", "Kedah": "kdh", "Kelantan": "ktn", "Terengganu": "trg", "Negeri Sembilan": "nsn"}


def _polling_districts() -> pd.DataFrame:
    """Polling districts in the 2023 pact states: GE15 shares beside the pact candidate's 2023 share."""
    g = local.channel_votes(15)
    g = g[(g["stream"] == "ordinary") & g["state"].isin(STATES_2023)]
    w = g.pivot_table(index=["state", "dun_code", "dm_code", "dm_name"], columns="bloc", values="votes", aggfunc="sum", fill_value=0)
    tot = w.sum(axis=1)
    x = pd.DataFrame({b: w[b] / tot for b in ("PH", "BN", "PN")})
    x["OTHER"] = 1 - x.sum(axis=1)
    x = x[tot >= local.MIN_VOTES].reset_index()
    rows = []
    for state, s in STATES_2023.items():
        b = pd.read_parquet(loader._latest_raw(f"saluran_ballots_{s}_se15", "*.parquet"),
                            columns=["dm", "party", "party_uid", "coalition", "votes"])
        b["bloc"] = blocs.candidate_bloc(b)
        rows.append(local._split_dm(b).assign(state=state))
    v = pd.concat(rows)
    v = v[v["stream"] == "ordinary"].groupby(["state", "dun_code", "dm_code", "dm_name", "bloc"])["votes"].sum().unstack(fill_value=0)
    stood = v.groupby(["state", "dun_code"]).sum() > 0
    y = pd.DataFrame({"votes23": v.sum(axis=1), "pact": (v["PH"] + v["BN"]) / v.sum(axis=1)}).reset_index()
    y["candidate"] = [("both" if stood.loc[k, "PH"] and stood.loc[k, "BN"] else "PH" if stood.loc[k, "PH"] else "BN" if stood.loc[k, "BN"] else "none")
                      for k in zip(y["state"], y["dun_code"])]
    d = x.merge(y, on=["state", "dun_code", "dm_code", "dm_name"])  # same code AND same name
    return d[(d["votes23"] >= local.MIN_VOTES) & d["candidate"].isin(["PH", "BN"])]


def transfer(n_boot: int = 300) -> pd.DataFrame:
    """Ecological regression across polling districts: of those voting in 2023, what share of each bloc's GE15 support
    went to the pact's candidate? Bounded 0 to 100%. Interval: resampling whole DUNs.

    Assumes a bloc's supporters behaved alike everywhere and turned out alike. Neither holds exactly, so this is a
    rough guide to areas, not a count of voters."""
    d = _polling_districts()
    cols, rng, rows = ["PH", "BN", "PN", "OTHER"], np.random.default_rng(C.RANDOM_SEED), []

    def est(x):
        w = np.sqrt(x["votes23"].to_numpy(float))
        return lsq_linear(x[cols].to_numpy(float) * w[:, None], x["pact"].to_numpy(float) * w, bounds=(0, 1)).x * 100

    for label, g in [(f"{c} candidate", d[d["candidate"] == c]) for c in ("PH", "BN")]:
        parts = [x for _, x in g.groupby(["state", "dun_code"])]
        point = est(g)
        boot = np.array([est(pd.concat([parts[i] for i in rng.integers(0, len(parts), len(parts))])) for _ in range(n_boot)])
        for i, c in enumerate(cols[:3]):
            rows.append({"pact_stood_as": label, "ge15_support": c, "to_pact_pct": point[i], "lo95": np.quantile(boot[:, i], .025),
                         "hi95": np.quantile(boot[:, i], .975), "polling_districts": len(g), "duns": len(parts)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ GE16
def ge16_alternative() -> pd.DataFrame:
    """Every seat with a state election since GE15: forecast with and without it. Not applied to the forecast."""
    sig = signal(F.FUTURE_GE)
    p = G.blended(F.FUTURE_GE, sig, WEIGHT)
    p["base"] = M.make("persistence").predict(p)
    a, b = M.winners(p, "base"), M.winners(p, "pred_share")
    out = p.drop_duplicates("code").set_index("code")[["seat", "state", "source"]].join(a[["winner", "margin"]]).join(
        b[["winner", "margin"]], rsuffix="_with_state_election")
    out["pact_adjusted"] = sig.drop_duplicates("code").set_index("code")["imputed"]
    return out.reset_index()


def ge16_pacts() -> pd.DataFrame:
    base = base_shares(F.FUTURE_GE)
    return find_pacts(candidates(F.FUTURE_GE), base[base["base"] >= G.MIN_SHARE])


def state_election_lean() -> pd.DataFrame:
    """How far each bloc's state-election share in a seat overstated its share at the general election that followed."""
    out = []
    for t in B.TARGETS:
        d = G.state_signal(t).merge(F.transition(t)[["code", "bloc", "actual_share"]], on=["code", "bloc"])
        d["over"] = d["signal"] - d["actual_share"]
        g = d.groupby(["source", "bloc"]).agg(seats=("over", "size"), state_election_pct=("signal", "mean"), general_election_pct=("actual_share", "mean"),
                                              overstated_pp=("over", "mean"), seats_overstated=("over", lambda x: int((x > 0).sum()))).reset_index()
        out.append(g.assign(before=f"GE{t}"))
    r = pd.concat(out, ignore_index=True)
    return r[r["bloc"].isin(["PH", "PN", "BN", "PR", "GPS", "GRS", "WARISAN"]) & (r["seats"] >= 5)]


def run() -> dict:
    s, d = backtest()
    return {"pacts_verdict": G.verdict(s), "pacts_detail": d, "pacts_found": pd.concat(
        [find_pacts(candidates(t), base_shares(t).query("base >= @G.MIN_SHARE")).assign(before=f"GE{t}") for t in (13, 14, 15, 16)]),
        "pacts_ns_test": negeri_sembilan_test(), "pacts_transfer": transfer(), "state_election_lean": state_election_lean(), "pacts_ge16": ge16_alternative()}
