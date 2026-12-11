"""Does it help to know whether a seat's sitting MP is standing again?

Candidates are matched across elections by the source's own candidate ID. `id_audit()` checks those IDs first.
Sitting MP = winner of the seat's latest contest, by-elections included. Nothing about a candidate other than the ID,
the name (only to check the ID) and the seat is used.

Rule fixed before any forecast was tested: use it only if, over GE13 to GE15, it cuts the error by at least 5% on
average AND in at least two of the three, without calling fewer seats right. Seats redrawn too much to compare are
treated as having no sitting MP.

GE16 nominations are unknown, so even a pass could not change the forecast before nomination day.
"""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd

from .. import backtest as B, blocs, config as C, features as F, loader, models as M
from . import winner as W

TITLES = set("dato datuk dr haji hj tan sri seri tun ir hajah prof ustaz ustazah datin paduka ts tuan bin binti a/l a/p anak cikgu utama panglima pehin mejar".split())
MIN_GAIN = 0.05
N_BOOT = 2000


# ------------------------------------------------------------------ can the IDs be trusted?
def _key(name: str) -> str:
    return " ".join(sorted(w for w in re.split(r"[^a-z/]+", str(name).lower().replace("'", "")) if w and w not in TITLES))


def id_audit() -> pd.DataFrame:
    c = pd.concat([loader.load_candidates(g) for g in C.LAG_ELECTIONS], ignore_index=True)
    c["key"] = c["candidate_name"].map(_key)
    n = c.groupby("candidate_uid")["ge"].nunique()
    rep = c[c["candidate_uid"].isin(n[n > 1].index)]
    differ = [u for u, x in rep.groupby("candidate_uid") if min(difflib.SequenceMatcher(None, a, b).ratio() for a in x["key"] for b in x["key"]) < .75]
    # Of those, a shared word is enough to show a short ballot name. Anything else needs a look.
    unclear = []
    for u in differ:
        words = [set(k.split()) for k in c[c["candidate_uid"] == u]["key"]]
        if not all(any(w & v for j, v in enumerate(words) if j != i) for i, w in enumerate(words)):
            unclear.append(u)
    # A winner who seems to vanish while someone with almost the same name stands in the same seat would be a missed match.
    missed = 0
    for g in C.ELECTIONS:
        prev, now = (c[c["ge"] == x] for x in (g - 1, g))
        gone = prev[(prev["candidate_rank"] == 1) & ~prev["candidate_uid"].isin(now["candidate_uid"])]
        for r in gone.itertuples():
            others = now[(now["code"] == r.code) & ~now["candidate_uid"].isin(prev["candidate_uid"])]["key"]
            missed += any(difflib.SequenceMatcher(None, r.key, k).ratio() > .8 for k in others)
    return pd.DataFrame([
        ("Candidates without an ID", int(c["candidate_uid"].isna().sum()), len(c)),
        ("IDs used twice at one election", int(c.duplicated(["ge", "candidate_uid"]).sum()), len(c)),
        ("IDs that span elections under clearly different names", len(differ), int((n > 1).sum())),
        ("Of those, with no word in common", len(unclear), len(differ)),
        ("Winners who vanish while a near-identical name stands in the same seat", missed, sum(int((c[c["ge"] == g - 1]["candidate_rank"] == 1).sum()) for g in C.ELECTIONS)),
    ], columns=["check", "found", "of"])


# ------------------------------------------------------------------ who is the sitting MP?
def sitting_mps(target_ge: int) -> pd.Series:
    """Seat -> candidate ID of the latest winner before polling day, by-elections included."""
    c = loader.load_candidates(target_ge - 1)
    mp = c[c["candidate_rank"] == 1].drop_duplicates("code").set_index("code")["candidate_uid"]
    b = by_elections()
    lo, hi = pd.Timestamp(C.ELECTION_DATES[target_ge - 1]), pd.Timestamp(C.ELECTION_DATES[target_ge])
    b = b[(b["date"] > lo + pd.Timedelta(days=60)) & (b["date"] < hi)].sort_values("date").drop_duplicates("code", keep="last")
    return pd.concat([mp[~mp.index.isin(b["code"])], b.set_index("code")["candidate_uid"]])


def by_elections() -> pd.DataFrame:
    b = loader.load_headline_ballots()
    b = b[b["seat"].str.startswith("P.") & b["election"].str.contains("BY", case=False)].copy()
    b["code"], b["date"] = b["seat"].str.extract(r"^(P\.\d+)")[0], pd.to_datetime(b["date"])
    return b[b["result"].str.startswith("won")][["date", "code", "candidate_uid", "party"]]


@loader.cached_frame
def transition(target_ge: int) -> pd.DataFrame:
    """The existing inputs, plus whether the bloc is fielding the seat's sitting MP."""
    d = F.transition(target_ge).reset_index(drop=True)
    mp = sitting_mps(target_ge)
    now = blocs.candidates_with_bloc(target_ge)
    stands = now[now["candidate_uid"] == now["code"].map(mp)][["code", "bloc"]].drop_duplicates().assign(mp_standing=1)
    d = d.merge(stands, on=["code", "bloc"], how="left")
    d["mp_standing"] = d["mp_standing"].where(~d["comparability"].isin(F.NOT_COMPARABLE)).fillna(0).astype(int)
    return d


def training_rows(target_ge: int) -> pd.DataFrame:
    t = pd.concat([transition(t) for t in B.TRAIN_TARGETS if t < target_ge], ignore_index=True)
    return t[t["has_vote_data"] & t["actual_share"].notna() & ~t["comparability"].isin(F.NOT_COMPARABLE)]


# ------------------------------------------------------------------ what difference is there?
def _effect_rows(ts) -> pd.DataFrame:
    """Blocs that hold the seat: how far each did from its last share, and whether its MP stood again. Compared only
    within the same bloc at the same election, so a national wave is not mistaken for an MP's appeal."""
    d = pd.concat([transition(t) for t in ts], ignore_index=True)
    d = d[d["has_vote_data"] & (d["lin_won"] == 1) & (d["src_missing"] == 0) & ~d["comparability"].isin(F.NOT_COMPARABLE) & d["actual_share"].notna()]
    d = d.assign(moved=d["actual_share"] - d["lin_share"])
    g = d.groupby(["target_ge", "bloc"])
    return d.assign(y=d["moved"] - g["moved"].transform("mean"), x=d["mp_standing"] - g["mp_standing"].transform("mean"))


def _slope(d: pd.DataFrame) -> float:
    return float((d["x"] * d["y"]).sum() / (d["x"] ** 2).sum()) if (d["x"] ** 2).sum() > 0 else 0.0


def effects() -> pd.DataFrame:
    rng, out = np.random.default_rng(C.RANDOM_SEED), []
    for label, ts in [(f"GE{t}", [t]) for t in B.TRAIN_TARGETS] + [("All four", B.TRAIN_TARGETS)]:
        d = _effect_rows(ts)
        g = d.assign(xy=d["x"] * d["y"], xx=d["x"] ** 2).groupby("state")[["xy", "xx"]].sum().to_numpy()
        s = g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(1)
        lo, hi = np.quantile(s[:, 0] / s[:, 1], [.025, .975])
        a, b = d[d["mp_standing"] == 1], d[d["mp_standing"] == 0]
        out.append({"target": label, "mp_stood": len(a), "mp_did_not": len(b), "held_with_mp_pct": a["actual_won"].astype(float).mean() * 100,
                    "held_without_mp_pct": b["actual_won"].astype(float).mean() * 100, "effect_pp": _slope(d), "lo95": lo, "hi95": hi})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ does it improve forecasts?
def tests() -> pd.DataFrame:
    out = []
    for t in B.TARGETS:
        d, tr = transition(t), training_rows(t)
        d = d[d["has_vote_data"]].reset_index(drop=True)

        def add(kind, name, version, share=None, prob=None):
            x = B.score(d.assign(pred_share=np.asarray(share))) if prob is None else W.score(d.assign(prob=prob))
            out.append({"target": f"GE{t}", "kind": kind, "model": name, "version": version, "error": x["share_mae_pp"] if prob is None else x["log_loss"],
                        "accuracy": x["winner_accuracy"] if prob is None else x["accuracy"]})
        p = M.make("persistence")
        add("share", "Repeat the last result", "without", p.predict(d))
        bonus = _slope(_effect_rows([x for x in B.TRAIN_TARGETS if x < t]))
        add("share", "Repeat the last result", "with", M.normalise(d[["code"]].assign(raw_pred=d["lin_share"] + bonus * d["mp_standing"])))
        for key in [k for k in M.MODEL_FACTORIES if M.make(k).needs_training]:
            for version in ("without", "with"):
                m = M.make(key)
                if version == "with":
                    if key == "multilevel":
                        m.fixed = [*m.fixed, "mp_standing"]
                    else:
                        m.features = [*m.features, "mp_standing"]
                add("share", m.label, version, m.fit(tr).predict(d))
        for key in W.CLASSIFIERS:
            for version, feats in (("without", F.FEATURES), ("with", [*F.FEATURES, "mp_standing"])):
                m = W.Classifier(key, *W.CLASSIFIERS[key], features=feats).fit(tr)
                add("chance", m.label, version, prob=m.predict(d))
    return pd.DataFrame(out)


def verdict(t: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (kind, model), x in t.groupby(["kind", "model"], sort=False):
        e, a = (x.pivot(index="target", columns="version", values=c) for c in ("error", "accuracy"))
        cut = (1 - e["with"].mean() / e["without"].mean()) * 100
        better, seats = int((e["with"] < e["without"]).sum()), (a * C.N_SEATS).round().sum()
        out.append({"kind": kind, "model": model, "error_without": e["without"].mean(), "error_with": e["with"].mean(), "error_cut_pct": cut, "elections_improved": better,
                    "seats_right_without": int(seats["without"]), "seats_right_with": int(seats["with"]),
                    "passes_rule": bool(cut >= MIN_GAIN * 100 and better >= 2 and seats["with"] >= seats["without"])})
    return pd.DataFrame(out)


def run() -> dict:
    t = tests()
    return {"incumbency_ids": id_audit(), "incumbency_effects": effects(), "incumbency_tests": t, "incumbency_verdict": verdict(t)}
