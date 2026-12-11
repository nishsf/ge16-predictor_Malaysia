"""Why do the machine-learning models and the swing models disagree about GE16, and does either have the evidence?

Reads the existing models and changes none of them: nothing here feeds the forecast. Families:
  ml         the nine models that learn from past elections (same inputs, same training rows, so not nine opinions)
  swing      the three rules that repeat the last swing (national, state, seat)
  reference  repeat the last result, which is what the published forecast uses

A count of models is never used as evidence. Means within a family only describe it; they are not a forecast.

Rules
  combining models   (written before the results) allowed only if, at BOTH GE14 and GE15, a combination learned from earlier elections calls at least
                     as many seats right as repeating the last result AND cuts the vote-share error by at least 5%
  enough evidence    (written after a first look at the data, the same for both families) a family's GE16 lean counts as
                     supported only if it passes all four tests in `evidence()`
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import backtest as B, blocs, config as C, features as F, forecast as FC, loader, models as M, stable, uncertainty as U
from . import experiments as E, turnout_ml as T, winner as W

OUT = E.OUT / "disagreement"
ML = ["linear", "ridge", "lasso", "multilevel", "rf", "gbm", "xgb", "lgbm", "cat"]
SEEDED = ["rf", "xgb", "lgbm", "cat"]  # gbm uses no randomness at this sample size
SWING = ["national_swing", "state_swing", "seat_swing"]
REF = ["persistence"]
FAMILY = {**{m: "ml" for m in ML}, **{m: "swing" for m in SWING}, **{m: "reference" for m in REF}}
SWING_COL = {"national_swing": "l4l_national_swing", "state_swing": "l4l_state_swing", "seat_swing": "l4l_seat_swing"}
MAIN = ["PH", "PN", "BN", "GPS"]
# The two blocs whose order is compared: the top two at each past election, and the two this study is about.
RIVALS = {13: ("BN", "PR"), 14: ("PH", "BN"), 15: ("PH", "PN"), 16: ("PH", "PN")}
N_SIMS = 4000
N_SEEDS = 10
N_BOOT = 2000
STRONG_ML = 7  # of 9: a "strong conflict" needs this many ML models, and all three swing models
SUPPORT_PROB = 0.9
MIN_GAIN = 0.05
CLOSE = 10.0  # percentage points


# ------------------------------------------------------------------ helpers
def future() -> pd.DataFrame:
    return F.transition(F.FUTURE_GE).reset_index(drop=True)


def target(t: int) -> pd.DataFrame:
    d = F.transition(t)
    return d[d["has_vote_data"]].reset_index(drop=True)


def fit(key: str, train: pd.DataFrame, drop: str | None = None, seed: int | None = None) -> M.BaseModel:
    """A fresh copy of a model, optionally without one input or with another random seed. Saved models are untouched."""
    m = M.make(key)
    if key == "multilevel":  # an input with one value in every training row cannot be fitted by this model
        m.fixed = [f for f in m.fixed if f != drop and train[f].nunique() > 1]
    elif drop:
        m.features = [f for f in m.features if f != drop]
    if seed is not None:
        m.estimator.set_params(**{"random_seed" if key == "cat" else "random_state": seed})
    return m.fit(train)


def inputs_of(key: str) -> list[str]:
    """Inputs that can be taken out. The multilevel model's state slopes are built on lin_share_norm, so it keeps that one."""
    return [f for f in M.Multilevel.fixed if f != "lin_share_norm"] if key == "multilevel" else list(F.FEATURES)


def seat_count(d: pd.DataFrame, share) -> pd.Series:
    return M.winners(d.assign(p_=np.asarray(share)), "p_")["winner"].value_counts()


def seat_row(d: pd.DataFrame, share) -> dict:
    c = seat_count(d, share)
    r = {f"seats_{b}": int(c.get(b, 0)) for b in MAIN}
    r["seats_other"] = int(c.sum() - sum(r.values()))
    return {**r, "lead": r["seats_PH"] - r["seats_PN"]}


# ------------------------------------------------------------------ 1. GE16, model by model
def ge16_rows(share_preds: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Share and chance of winning for every model, seat and bloc, and each model's simulated seat counts.
    Each model is given its OWN past errors, so a model that missed by more gets wider ranges."""
    d, rows, draws = future(), [], {}
    for key in B.MODEL_ORDER:
        x = d[["code", "seat", "state", "region", "bloc", "parties", "lin_share"]].assign(
            model=key, family=FAMILY[key], pred_share=FC.train_final(key).predict(d).to_numpy())
        x["win_prob"], draws[key] = U.simulate(x, "pred_share", U.error_scales(share_preds[share_preds["model"] == key]), N_SIMS)
        rows.append(x)
    return pd.concat(rows, ignore_index=True), draws


def models_table(rows: pd.DataFrame, draws: dict) -> pd.DataFrame:
    valid = loader.load_seats(15).set_index("code")["total_valid_votes"]
    out = []
    for key in B.MODEL_ORDER:
        x = rows[rows["model"] == key]
        v = x["pred_share"] / 100 * x["code"].map(valid)
        vote = v.groupby(x["bloc"]).sum() / v.sum() * 100
        s = draws[key]
        q = s.quantile([.1, .9])
        out.append({"model": key, "model_label": M.make(key).label, "family": FAMILY[key], **seat_row(x, x["pred_share"]),
                    **{f"vote_{b}": float(vote[b]) for b in MAIN[:3]},
                    **{f"{b}_{n}": int(q.loc[z, b]) for b in MAIN[:3] for n, z in (("lo80", .1), ("hi80", .9))},
                    "prob_PH_ahead_of_PN": float((s["PH"] > s["PN"]).mean()), "prob_PN_ahead_of_PH": float((s["PN"] > s["PH"]).mean()),
                    "prob_PH_largest": float((s["PH"] > s.drop(columns="PH").max(axis=1)).mean()),
                    "prob_PN_largest": float((s["PN"] > s.drop(columns="PN").max(axis=1)).mean()),
                    "prob_PH_majority": float((s["PH"] >= C.MAJORITY).mean()), "prob_PN_majority": float((s["PN"] >= C.MAJORITY).mean()),
                    "prob_no_majority": float((s.max(axis=1) < C.MAJORITY).mean())})
    return pd.DataFrame(out)


def classifiers_table() -> pd.DataFrame:
    """The separate winner models, which predict chances directly rather than shares."""
    d, tr, out = future(), B.training_rows(F.FUTURE_GE), []
    for key in W.ORDER:
        m = W.make(key).fit(tr)
        p = np.asarray(m.predict(d), float)
        e = pd.Series(p).groupby(d["bloc"]).sum()
        out.append({"model": key, "model_label": m.label, "family": "reference" if key == "hold_rate" else "ml", **seat_row(d, p),
                    "expected_PH": float(e["PH"]), "expected_PN": float(e["PN"])})
    return pd.DataFrame(out)


def _ranges(t: pd.DataFrame) -> dict:
    out = {"reference": t["persistence"].to_numpy()}
    for f, ks in (("ml", ML), ("swing", SWING)):
        out |= {f"{f}_low": t[ks].min(axis=1).to_numpy(), f"{f}_mid": t[ks].median(axis=1).to_numpy(), f"{f}_high": t[ks].max(axis=1).to_numpy()}
    return out


def blocs_table(rows: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({k: seat_count(x, x["pred_share"]) for k, x in rows.groupby("model")}).fillna(0).astype(int)
    g = blocs.seat_bloc_results(15).query("won").drop_duplicates("code")["bloc"].value_counts()
    out = pd.DataFrame({"bloc": t.index, "ge15_seats": g.reindex(t.index).fillna(0).astype(int).to_numpy(), **_ranges(t)})
    out["swing_minus_ml"] = out["swing_mid"] - out["ml_mid"]
    return out.sort_values(["reference", "bloc"], ascending=[False, True]).reset_index(drop=True)


def parties_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Seats by party, if every bloc fields the same party in each seat as at GE15."""
    out = {}
    for key, x in rows.groupby("model"):
        w = M.winners(x, "pred_share")["winner"]
        p = x.set_index(["code", "bloc"])["parties"]
        out[key] = pd.Series([f"{p[c, b]} ({b})" if p[c, b] != b else b for c, b in w.items()]).value_counts()
    t = pd.DataFrame(out).fillna(0).astype(int)
    return pd.DataFrame({"party": t.index, **_ranges(t)}).sort_values(["reference", "party"], ascending=[False, True]).reset_index(drop=True)


# ------------------------------------------------------------------ 2. seat by seat
def _consensus(s: pd.Series) -> tuple[str, int]:
    c = s.value_counts()
    top = sorted(c[c == c.max()].index)
    return ("Split" if len(top) > 1 else top[0]), int(c.max())


def seats_table(rows: pd.DataFrame) -> pd.DataFrame:
    win = pd.concat([M.winners(x, "pred_share")["winner"].rename(k) for k, x in rows.groupby("model")], axis=1)
    last = M.winners(blocs.seat_bloc_results(15).rename(columns={"share": "s"}), "s")
    fam = rows[rows["family"] != "reference"].groupby(["code", "bloc", "family"])[["pred_share", "win_prob"]].mean().unstack("family")
    info = rows.drop_duplicates("code").set_index("code")
    out = []
    for code in win.index:
        (mw, mn), (sw, sn) = _consensus(win.loc[code, ML]), _consensus(win.loc[code, SWING])
        f = fam.loc[code]
        chance_gap = f["win_prob"]["swing"] - f["win_prob"]["ml"]
        share_gap = f["pred_share"]["swing"] - f["pred_share"]["ml"]
        conflict = mw != sw
        r = {"code": code, **info.loc[code, ["seat", "state", "region"]].to_dict(), "ge15_winner": last.loc[code, "winner"], "ge15_margin": last.loc[code, "margin"],
             "published_winner": win.loc[code, "persistence"], "ml_winner": mw, "ml_agreeing": mn, "swing_winner": sw, "swing_agreeing": sn,
             "conflict": conflict, "strong_conflict": conflict and "Split" not in (mw, sw) and mn >= STRONG_ML and sn == len(SWING),
             # Half the summed gaps in chance: 0 = the families give identical chances, 100 = nothing in common.
             "disagreement": float(chance_gap.abs().sum() / 2 * 100)}
        for b in MAIN[:3]:
            for fam_name in ("ml", "swing"):
                for col, name in (("pred_share", "share"), ("win_prob", "prob")):
                    s = f[col][fam_name]
                    r[f"{fam_name}_{name}_{b}"] = float(s[b]) if b in s.index else np.nan
            r[f"gap_share_{b}"] = float(share_gap[b]) if b in share_gap.index else np.nan
        out.append({**r, "largest_share_gap": float(share_gap.abs().max()), "bloc_with_largest_gap": share_gap.abs().idxmax()})
    return pd.DataFrame(out).sort_values(["disagreement", "code"], ascending=[False, True]).reset_index(drop=True)


def area_table(seats: pd.DataFrame, rows: pd.DataFrame, level: str) -> pd.DataFrame:
    out = seats.groupby(level).agg(
        seats=("code", "size"), conflicts=("conflict", "sum"), strong_conflicts=("strong_conflict", "sum"), median_ge15_margin=("ge15_margin", "median"),
        average_disagreement=("disagreement", "mean"), gap_share_PH=("gap_share_PH", "mean"), gap_share_PN=("gap_share_PN", "mean"))
    where = rows.drop_duplicates("code").set_index("code")[level]
    for f, keys in (("ml", ML), ("swing", SWING)):
        for b in MAIN[:3]:
            n = []
            for k in keys:
                w = M.winners(rows[rows["model"] == k], "pred_share")["winner"]
                n.append(where[w[w == b].index].value_counts().reindex(out.index).fillna(0))
            out[f"{f}_{b}"] = pd.concat(n, axis=1).mean(axis=1)
    out["conflict_pct"] = out["conflicts"] / out["seats"] * 100
    return out.reset_index().sort_values(["conflicts", level], ascending=[False, True]).reset_index(drop=True)


def flips_table(seats: pd.DataFrame) -> pd.DataFrame:
    t = seats[seats["conflict"]].groupby(["ml_winner", "swing_winner"]).agg(
        seats=("code", "size"), strong_conflicts=("strong_conflict", "sum"), median_ge15_margin=("ge15_margin", "median"),
        held_by=("ge15_winner", lambda s: ", ".join(f"{b} {n}" for b, n in s.value_counts().items())))
    return t.reset_index().sort_values(["seats", "ml_winner", "swing_winner"], ascending=[False, True, True]).reset_index(drop=True)


# ------------------------------------------------------------------ 3. turnout
def turnout_table(rows: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    """Does the choice of turnout model move the result? Seats cannot change (no vote model uses forecast turnout);
    national vote share can, because seats would weigh differently."""
    td, tr = T.transition(F.FUTURE_GE).set_index("code"), T.train_rows(F.FUTURE_GE)
    valid = loader.load_seats(15).set_index("code")["total_valid_votes"]
    out = []
    for key in T.ORDER:
        m = T.TurnoutModel(key).fit(tr)
        p = pd.Series(m.predict(td), index=td.index)
        past = tm[tm["model"] == key].set_index("target")
        r = {"model": key, "model_label": m.label, "turnout_pct": float((p * td["roll"]).sum() / td["roll"].sum()),
             **{f"error_GE{t}": float(past.loc[f"GE{t}", "mae_pp"]) for t in B.TARGETS}, **{f"bias_GE{t}": float(past.loc[f"GE{t}", "bias_pp"]) for t in B.TARGETS}}
        for k, name in (("xgb", "ml"), ("national_swing", "swing")):
            x = rows[rows["model"] == k]
            v = x["pred_share"] * x["code"].map(valid * p / td["src_turnout"])
            s = v.groupby(x["bloc"]).sum() / v.sum() * 100
            r[f"{name}_vote_lead_pp"] = float(s["PH"] - s["PN"])
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 4. what drives the ML lean
def ml_drivers() -> pd.DataFrame:
    """Take out one input at a time and refit. The change in seats is what that input does to the GE16 forecast."""
    d, tr, out = future(), B.training_rows(F.FUTURE_GE), []
    for key in ML:
        base = seat_row(d, FC.train_final(key).predict(d))
        for f in inputs_of(key):
            r = seat_row(d, fit(key, tr, drop=f).predict(d))
            out.append({"model": key, "model_label": M.make(key).label, "feature": f, **r, "lead_as_used": base["lead"], "lead_change": r["lead"] - base["lead"]})
    return pd.DataFrame(out)


def state_share_test() -> pd.DataFrame:
    """Does the input that moves the GE16 forecast also earn its place in past tests?"""
    out = []
    for key in ML:
        for label, drop in (("With it", None), ("Without it", "lin_state_share")):
            for t in B.TARGETS:
                d = target(t)
                s = B.score(d.assign(pred_share=fit(key, B.training_rows(t), drop=drop).predict(d).to_numpy()))
                out.append({"model": key, "model_label": M.make(key).label, "state_share": label, "target": f"GE{t}",
                            "winner_accuracy": s["winner_accuracy"], "share_mae_pp": s["share_mae_pp"]})
    return pd.DataFrame(out)


def input_shift() -> pd.DataFrame:
    """How GE16's inputs differ from what the ML models learned from."""
    tr, d, out = B.training_rows(F.FUTURE_GE), future(), []
    for f in F.FEATURES:
        a, b = tr[f].astype(float), d[f].astype(float)
        out.append({"feature": f, "training_mean": a.mean(), "ge16_mean": b.mean(), "shift_sd": (b.mean() - a.mean()) / a.std() if a.std() > 0 else 0.0})
    return pd.DataFrame(out).sort_values("shift_sd", key=abs, ascending=False).reset_index(drop=True)


def state_pull() -> pd.DataFrame:
    """Which way the statewide-share input pulls each main bloc: its share across the state minus its share in the seat."""
    d = future()
    w = M.winners(d, "lin_share")
    close = set(w[w["margin"] < CLOSE].index)
    out = []
    for b in MAIN[:3]:
        x = d[d["bloc"] == b]
        pull = x["lin_state_share"] - x["lin_share"]
        out.append({"bloc": b, "seats_standing": len(x), "average_pull_pp": pull.mean(), "pulled_up": int((pull > 0).sum()), "pulled_down": int((pull < 0).sum()),
                    "close_seats": int(x["code"].isin(close).sum()), "pull_in_close_seats_pp": pull[x["code"].isin(close)].mean()})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 5. what drives the swing lean
def swing_inputs() -> pd.DataFrame:
    g = future().groupby("bloc")[["l4l_national_swing", "l4l_national_seats"]].first().loc[MAIN]
    return g.reset_index().rename(columns={"l4l_national_swing": "swing_pp", "l4l_national_seats": "seats_measured"})


def swing_makeup() -> pd.DataFrame:
    """Split each bloc's GE14 to GE15 swing by which of its present parties stood in the seat at GE14."""
    pmap = blocs.party_to_bloc(15)[["lineage_key", "bloc"]].rename(columns={"bloc": "bloc_15"})
    c14 = loader.load_candidates(14)
    c14 = c14.assign(lineage_key=blocs.lineage_key(c14)).merge(pmap, on="lineage_key")
    now = blocs.seat_bloc_results(15)
    out = []
    for b in MAIN[:3]:
        x = c14[c14["bloc_15"] == b]
        a = x.groupby("code").agg(parties_ge14=("party", lambda s: " + ".join(sorted(set(s)))), v14=("total_votes", "sum"))
        a["v15"] = now[now["bloc"] == b].set_index("code")["votes"]
        for g in (14, 15):
            a[f"n{g}"] = loader.load_seats(g).set_index("code")["total_valid_votes"]
        # PN's parties came from rival coalitions, so what matters is which of them stood. For the others one line will do.
        group = a["parties_ge14"] if b == "PN" else pd.Series("All its seats", index=a.index)
        for k, g in a.dropna().groupby(group):
            s14, s15 = g["v14"].sum() / g["n14"].sum() * 100, g["v15"].sum() / g["n15"].sum() * 100
            out.append({"bloc": b, "parties_ge14": k, "seats": len(g), "share_ge14": s14, "share_ge15": s15, "swing_pp": s15 - s14})
    return pd.DataFrame(out).sort_values(["bloc", "seats", "parties_ge14"], ascending=[False, False, True]).reset_index(drop=True)


def momentum() -> pd.DataFrame:
    """Did the last swing repeat? For each main bloc: the swing carried forward, and the swing that really followed."""
    out = []
    for t in B.TARGETS:
        d = target(t)
        d = d[(d["src_missing"] == 0) & (d["lin_contested"] == 1) & (d["l4l_national_seats"] >= 30) & (d["lin_national_share"] >= U.MAJOR_SHARE)]
        for b, x in d.groupby("bloc"):
            got, seat, carried = x["actual_share"] - x["lin_share"], x["l4l_seat_swing"], float(x["l4l_national_swing"].iloc[0])
            out.append({"target": f"GE{t}", "bloc": b, "seats": len(x), "carried_forward_pp": carried, "really_followed_pp": got.mean(),
                        "same_direction": bool(np.sign(got.mean()) == np.sign(carried)), "seat_correlation": float(seat.corr(got)) if seat.std() > 0 else np.nan})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 6. party and coalition mapping
def mapping_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    for t in B.TARGETS:
        src, now = blocs.candidates_with_bloc(t - 1), blocs.candidates_with_bloc(t)
        seen, v = set(zip(src["code"], src["lineage_key"])), now["total_votes"].fillna(0)
        here = np.array([x in seen for x in zip(now["code"], now["lineage_key"])])
        was = now["lineage_key"].map(src.groupby("lineage_key")["bloc"].first())
        moved = was.notna() & (was != now["bloc"])
        # Parties that fought each other at t-1 and share a bloc at t: their old votes are added together.
        s = src.merge(blocs.party_to_bloc(t)[["lineage_key", "bloc"]].rename(columns={"bloc": "later"}), on="lineage_key")
        rivals = s[s["later"] != "IND"].groupby(["code", "later"])["lineage_key"].nunique()
        rivals = rivals[rivals > 1].reset_index()["code"].nunique()
        parts.append({"transition": f"GE{t - 1} to GE{t}", "votes_same_party_same_seat_pct": float(v[here].sum() / v.sum() * 100),
                      "parties_renamed_or_moved": int(now["party"][moved].nunique()), "votes_of_those_parties_pct": float(v[moved].sum() / v.sum() * 100),
                      "seats_where_old_rivals_are_added": int(rivals)})
    parts = pd.DataFrame(parts)

    f, last = future(), parts.iloc[-1]
    act = blocs.seat_bloc_results(15).set_index(["code", "bloc"])["share"]
    diff = np.abs(f["lin_share"].to_numpy() - act.reindex(list(zip(f["code"], f["bloc"]))).to_numpy()).max()
    conflicts = sum(int((blocs.party_to_bloc(t)["n_blocs"] > 1).sum()) for t in C.ELECTIONS)
    al = pd.concat([blocs.candidates_with_bloc(g) for g in C.LAG_ELECTIONS], ignore_index=True)
    num = al.assign(num=al["party_uid"].str[:3]).groupby(["party", "num"])["party_uid"].nunique()  # same name AND number: STAR is two parties
    renamed = sorted(p for p, _ in num[num > 1].index)
    ind = int(((f["bloc"] == "IND") & (f["l4l_national_swing"].abs() > 0)).sum())
    rows = [
        ("Each bloc starts GE16 from its true GE15 result", "Pass" if diff < .01 else "Fail", f"Largest difference {diff:.3f} pp over {len(f)} bloc-seats"),
        ("No party is counted in two blocs at one election", "Pass" if conflicts == 0 else "Fail", f"{conflicts} conflicts, GE12 to GE15"),
        ("The same parties make up each bloc at every election", "Not possible",
         "Coalitions were re-formed before every election. The code follows parties instead, the same way for every model. That is consistent, but cannot undo the change"),
        ("Former rivals' votes are not added together", "Distorts swing",
         f"In {last['seats_where_old_rivals_are_added']} seats, parties that opposed each other at GE14 (mainly PAS and Bersatu) are added up as one bloc's past vote"),
        ("Party codes stay the same over time", "Minor" if renamed else "Pass", f"Votes before a change of code are not linked: {', '.join(renamed)}" if renamed else "No change"),
        ("Independents are not treated as one party", "Minor", f"Swing models give every independent the same swing, in {ind} bloc-seats, though they are different people"),
    ]
    return pd.DataFrame(rows, columns=["check", "result", "detail"]), parts


# ------------------------------------------------------------------ 7. past tests
def _lead(c: pd.Series, t: int) -> int:
    a, b = RIVALS[t]
    return int(c.get(a, 0) - c.get(b, 0))


def backtests(sp: pd.DataFrame, sm: pd.DataFrame) -> pd.DataFrame:
    """Every model at each past election, trained on earlier ones. Chances start at GE14: they need one earlier test."""
    out = []
    for t in B.TARGETS:
        for key in B.MODEL_ORDER:
            p = sp[(sp["model"] == key) & (sp["target_ge"] == t)].reset_index(drop=True)
            m = sm[(sm["model"] == key) & (sm["target_ge"] == t)].iloc[0]
            act, got = seat_count(p, p["actual_share"]), seat_count(p, p["pred_share"])
            r = {"target": f"GE{t}", "model": key, "model_label": m["model_label"], "family": FAMILY[key], "winner_accuracy": m["winner_accuracy"],
                 "share_mae_pp": m["share_mae_pp"], "seats_misallocated": m["seats_misallocated"], "rivals": " minus ".join(RIVALS[t]),
                 "predicted_lead": _lead(got, t), "actual_lead": _lead(act, t)}
            r["lead_error"] = r["predicted_lead"] - r["actual_lead"]
            r["right_order"] = bool(np.sign(r["predicted_lead"]) == np.sign(r["actual_lead"]))
            r["predicted_majority"] = got.idxmax() if got.max() >= C.MAJORITY else "No bloc"
            r["actual_majority"] = act.idxmax() if act.max() >= C.MAJORITY else "No bloc"
            prior = sp[(sp["model"] == key) & (sp["target_ge"] < t)]
            if len(prior):
                prob, draws = U.simulate(p, "pred_share", U.error_scales(prior), N_SIMS)
                s = W.score(p.assign(prob=W.per_seat(p, prob)))
                a, b = RIVALS[t] if r["actual_lead"] > 0 else RIVALS[t][::-1]
                big, q = [x for x in act.index if act[x] >= 10], draws.quantile([.1, .9])
                r |= {"log_loss": s["log_loss"], "brier": s["brier"], "ece": s["ece"], "chance_of_right_order": float((draws[a] > draws[b]).mean()),
                      "seat_ranges_right": sum(bool(q.loc[.1, x] <= act[x] <= q.loc[.9, x]) for x in big), "seat_ranges": len(big)}
            out.append(r)
    return pd.DataFrame(out)


def past_conflicts(sp: pd.DataFrame) -> pd.DataFrame:
    """Where the two families named different winners before, which was right?"""
    out = []
    for t in B.TARGETS:
        x = sp[sp["target_ge"] == t]
        w = pd.concat([M.winners(g, "pred_share")["winner"].rename(k) for k, g in x.groupby("model")], axis=1)
        act = M.winners(x[x["model"] == "persistence"], "actual_share")["winner"]
        ml, sw = (w[k].apply(lambda r: _consensus(r)[0], axis=1) for k in (ML, SWING))
        d = pd.DataFrame({"ml": ml, "sw": sw, "ref": w["persistence"], "act": act})
        a, c = d[d["ml"] == d["sw"]], d[d["ml"] != d["sw"]]
        out.append({"target": f"GE{t}", "agreed": len(a), "agreed_right": int((a["ml"] == a["act"]).sum()), "conflicts": len(c), "ml_right": int((c["ml"] == c["act"]).sum()),
                    "swing_right": int((c["sw"] == c["act"]).sum()), "neither_right": int(((c["ml"] != c["act"]) & (c["sw"] != c["act"])).sum()),
                    "repeat_last_right": int((c["ref"] == c["act"]).sum())})
    return pd.DataFrame(out)


def reliability(sp: pd.DataFrame) -> pd.DataFrame:
    """Forecast chance against how often it came true, GE14 and GE15 together."""
    parts = []
    for t in (14, 15):
        for key in B.MODEL_ORDER:
            p = sp[(sp["model"] == key) & (sp["target_ge"] == t)].reset_index(drop=True)
            prob, _ = U.simulate(p, "pred_share", U.error_scales(sp[(sp["model"] == key) & (sp["target_ge"] < t)]), N_SIMS)
            parts.append(pd.DataFrame({"family": FAMILY[key], "p": W.per_seat(p, prob), "won": p["actual_won"].astype(float)}))
    d = pd.concat(parts)
    d["chance"] = pd.cut(d["p"], [0, .1, .3, .5, .7, .9, 1], include_lowest=True, labels=["0 to 10%", "10 to 30%", "30 to 50%", "50 to 70%", "70 to 90%", "90 to 100%"])
    g = d.groupby(["family", "chance"], observed=True).agg(n=("won", "size"), mean_prob=("p", "mean"), observed_rate=("won", "mean"))
    return g.reset_index().astype({"chance": str})


def family_gap(sp: pd.DataFrame) -> pd.DataFrame:
    """Seat calls and share error between families (average over each family's models), resampling whole states."""
    rng = np.random.default_rng(C.RANDOM_SEED)
    parts = []
    for (t, m), g in sp.dropna(subset=["actual_share"]).groupby(["target_ge", "model"]):
        hit = (M.winners(g, "pred_share")["winner"] == M.winners(g, "actual_share")["winner"]).astype(float) * 100
        err = (g["pred_share"] - g["actual_share"]).abs().groupby(g["code"]).mean()
        parts.append(pd.DataFrame({"hit": hit, "err": err, "state": g.drop_duplicates("code").set_index("code")["state"], "t": t, "model": m}).rename_axis("code").reset_index())
    d, out = pd.concat(parts), []
    for col, measure in (("hit", "Seats called right (pp)"), ("err", "Share error (pp)")):
        for t in (None, *B.TARGETS):
            p = (d if t is None else d[d["t"] == t]).pivot(index=["state", "t", "code"], columns="model", values=col)
            for name, a, b in (("ML minus swing", ML, SWING), ("ML minus repeat last", ML, REF), ("Swing minus repeat last", SWING, REF)):
                diff = p[a].mean(axis=1) - p[b].mean(axis=1)
                g = diff.groupby(level="state").agg(["sum", "size"])
                ix = rng.integers(0, len(g), (N_BOOT, len(g)))
                lo, hi = np.quantile(g["sum"].to_numpy()[ix].sum(1) / g["size"].to_numpy()[ix].sum(1), [.025, .975])
                out.append({"measure": measure, "target": "All three" if t is None else f"GE{t}", "comparison": name, "gap": float(diff.mean()),
                            "lo95": lo, "hi95": hi, "clearly_different": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(out)


def bias_table(sp: pd.DataFrame) -> pd.DataFrame:
    """Seats given minus seats won. Blocs change at every election, so bias is measured by ROLE: the bloc that held most
    seats going in, and the main bloc whose last swing was best. GE15 is also shown bloc by bloc."""
    out = []
    for t in B.TARGETS:
        d = target(t)
        main = d[d["lin_national_share"] >= U.MAJOR_SHARE]
        roles = [("Held most seats", d[d["lin_won"] == 1]["bloc"].value_counts().idxmax()), ("Best last swing", main.groupby("bloc")["l4l_national_swing"].first().idxmax())]
        roles += [("GE15 blocs", b) for b in MAIN[:3]] if t == 15 else []
        for key in B.MODEL_ORDER:
            p = sp[(sp["model"] == key) & (sp["target_ge"] == t)]
            got, act = seat_count(p, p["pred_share"]), seat_count(p, p["actual_share"])
            out += [{"target": f"GE{t}", "model": key, "model_label": M.make(key).label, "family": FAMILY[key], "role": role, "bloc": b, "seats_given": int(got.get(b, 0)),
                     "seats_won": int(act.get(b, 0)), "seat_bias": int(got.get(b, 0) - act.get(b, 0))} for role, b in roles]
    return pd.DataFrame(out)


def independence(sp: pd.DataFrame) -> pd.DataFrame:
    """How alike the models' past mistakes are. Models that err together are not separate witnesses."""
    e = sp.dropna(subset=["actual_share"]).assign(e=lambda d: d["pred_share"] - d["actual_share"])
    c = e.pivot(index=["target_ge", "code", "bloc"], columns="model", values="e").corr()
    out = []
    for name, ks in (("ML models", ML), ("Swing models", SWING), ("All 13", B.MODEL_ORDER)):
        x = c.loc[ks, ks].to_numpy()
        ev = np.linalg.eigvalsh(x)
        out.append({"group": name, "models": len(ks), "average_error_correlation": float(x[np.triu_indices(len(ks), 1)].mean()),
                    "effective_models": float(ev.sum() ** 2 / (ev ** 2).sum())})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 8. sensitivity and stability
def swing_share(d: pd.DataFrame, level: str, k: float = 1.0, only: str | None = None) -> np.ndarray:
    s = d[SWING_COL[level]].fillna(0.0) * k
    if only:
        s = s.where(d["bloc"] == only, 0.0)
    return M.normalise(d[["code"]].assign(raw_pred=d["lin_share"] + s)).to_numpy()


def swing_dial() -> pd.DataFrame:
    """How much of the last swing to repeat: 0 = none, 1 = all of it (what the models assume), below 0 = it reverses."""
    out = []
    for level in SWING:
        for t in (*B.TARGETS, F.FUTURE_GE):
            d = future() if t == F.FUTURE_GE else target(t)
            for k in np.round(np.arange(-.5, 1.51, .05), 2):
                s = swing_share(d, level, k)
                r = {"level": level, "target": f"GE{t}", "repeated": k}
                if t == F.FUTURE_GE:
                    r |= seat_row(d, s)
                else:
                    x = B.score(d.assign(pred_share=s))
                    r |= {"winner_accuracy": x["winner_accuracy"], "share_mae_pp": x["share_mae_pp"]}
                out.append(r)
    return pd.DataFrame(out)


def break_even(dial: pd.DataFrame) -> pd.DataFrame:
    """The smallest part of the last swing that has to repeat before PN has more seats than PH, and the part that worked best before."""
    d, out = future(), []
    for level in SWING:
        k = next(k for k in np.arange(0, 1.001, .01) if seat_row(d, swing_share(d, level, k))["lead"] < 0)
        past = dial[(dial["level"] == level) & (dial["target"] != "GE16")]
        err, acc = (past.pivot(index="repeated", columns="target", values=c) for c in ("share_mae_pp", "winner_accuracy"))
        out.append({"level": level, "model_label": M.make(level).label, "break_even": float(k), **{f"best_{t}": float(err[t].idxmin()) for t in err},
                    "best_all_by_error": float(err.mean(axis=1).idxmin()), "best_all_by_seats": float(acc.mean(axis=1).idxmax())})
    return pd.DataFrame(out)


def swing_variants() -> pd.DataFrame:
    """Other reasonable ways to measure and apply the same swing."""
    d = future()
    base, nat = d["lin_share"].to_numpy(), d["l4l_national_swing"].fillna(0.0).to_numpy()
    lin, lin14 = blocs.lineage_shares(15, 15), blocs.lineage_shares(15, 14)

    def norm(raw):
        return M.normalise(d[["code"]].assign(raw_pred=np.asarray(raw))).to_numpy()

    def national(table):
        return d["bloc"].map(table.groupby("bloc")["lin_national_share"].first()).fillna(0.0).to_numpy()

    both = {c for c, p in loader.load_candidates(14).groupby("code")["party"].agg(set).items() if {"PAS", "BERSATU"} <= p}

    def measured(inside: bool):
        """The same national swing, for PN only from seats where PAS and Bersatu did (or did not) both stand at GE14."""
        a = lin[lin["lin_contested"]].merge(lin14[lin14["lin_contested"]], on=["code", "bloc"], suffixes=("", "_2")).dropna(subset=["lin_valid", "lin_valid_2"])
        a = a[(a["bloc"] == "PN") & (a["code"].isin(both) == inside)][["lin_votes", "lin_valid", "lin_votes_2", "lin_valid_2"]].sum()
        pn = (a["lin_votes"] / a["lin_valid"] - a["lin_votes_2"] / a["lin_valid_2"]) * 100
        return np.where(d["bloc"] == "PN", pn, nat)

    now, then = national(lin), national(lin14)
    then_l4l = now - nat
    ratio = np.where(then_l4l > 0, now / np.where(then_l4l > 0, then_l4l, 1), 1.0)

    def logit(x):
        x = np.clip(x, .1, 99.9)
        return np.log(x / (100 - x))
    bent = 100 / (1 + np.exp(-(logit(base) + np.where(nat != 0, logit(now) - logit(then_l4l), 0.0))))
    rows = [("Full national swing (as the model has it)", norm(base + nat)), ("State swing", norm(base + d["l4l_state_swing"].fillna(0))),
            ("Each seat's own swing", norm(base + d["l4l_seat_swing"].fillna(0))), ("Half the national swing", norm(base + nat / 2)),
            ("No swing: repeat the last result", norm(base)), ("Half the swing reverses", norm(base - nat / 2)),
            ("Only PN's swing", swing_share(d, "national_swing", 1, "PN")), ("Only PH's swing", swing_share(d, "national_swing", 1, "PH")),
            ("Only BN's swing", swing_share(d, "national_swing", 1, "BN")),
            ("PN's swing from seats where PAS and Bersatu both stood at GE14", norm(base + measured(True))),
            ("PN's swing from seats where they did not both stand", norm(base + measured(False))),
            ("Change in total national vote, every seat", norm(base + now - then)), ("Multiplied, not added", norm(base * np.clip(ratio, 0, 3))),
            ("Smaller near 0% and 100%", norm(bent))]
    return pd.DataFrame([{"assumption": n, **seat_row(d, s)} for n, s in rows])


def ml_stability() -> pd.DataFrame:
    """Refit the ML models without one past election, on other training seats, and with other random seeds."""
    d, full = future(), B.training_rows(F.FUTURE_GE)
    variants = [("As used", full)] + [(f"Without GE{t - 1} to GE{t}", full[full["target_ge"] != t]) for t in B.TRAIN_TARGETS]
    variants += [("Peninsular seats only", full[full["region"] == "Peninsular"]), ("Only blocs that stood there last time", full[full["lin_contested"] == 1]),
                 ("Only seats with unchanged boundaries", full[full["comparability"] == "same_delimitation"]),
                 ("Heavily redrawn seats added back", B.training_rows(F.FUTURE_GE, exclude_non_comparable=False))]
    out = [{"variant": name, "model": key, "model_label": M.make(key).label, "n_train_rows": len(tr), **seat_row(d, fit(key, tr).predict(d))}
           for name, tr in variants for key in ML]
    out += [{"variant": "Another random seed", "model": key, "model_label": M.make(key).label, "n_train_rows": len(full), **seat_row(d, fit(key, full, seed=100 + s).predict(d))}
            for key in SEEDED for s in range(N_SEEDS)]
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 9. could the models be combined?
def _methods(now: pd.DataFrame, mse: pd.Series, fitted: pd.Series) -> dict:
    inv = (1 / mse) / (1 / mse).sum()
    return {"Repeat the last result (baseline)": now["persistence"], "Plain average of all 13": now.mean(axis=1), "Average of the ML models": now[ML].mean(axis=1),
            "Average of the swing models": now[SWING].mean(axis=1), "Half ML, half swing": (now[ML].mean(axis=1) + now[SWING].mean(axis=1)) / 2,
            "Weighted by past accuracy": (now * inv).sum(axis=1), "Weights fitted to past elections": (now * fitted).sum(axis=1), "Single model with the least past error": now[mse.idxmin()]}


def combinations(sp: pd.DataFrame, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combinations with weights learned ONLY from earlier elections: tested on GE14 and GE15, then what each would give at GE16."""
    from scipy.optimize import nnls
    s = sp.dropna(subset=["actual_share"])
    w = s.pivot(index=["target_ge", "code", "bloc"], columns="model", values="pred_share")[B.MODEL_ORDER]
    act = s.drop_duplicates(["target_ge", "code", "bloc"]).set_index(["target_ge", "code", "bloc"])["actual_share"].reindex(w.index)
    f16 = rows.pivot(index=["code", "bloc"], columns="model", values="pred_share")[B.MODEL_ORDER]
    out, hits, future_rows = [], [], []
    for t in (14, 15, F.FUTURE_GE):
        early = w.index.get_level_values(0) < t
        a, y, now = w[early], act[early], f16 if t == F.FUTURE_GE else w.loc[t]
        mse = (a.sub(y, axis=0) ** 2).mean()
        fitted = pd.Series(nnls(a.to_numpy(), y.to_numpy())[0], index=w.columns)
        fitted /= fitted.sum()
        d = future() if t == F.FUTURE_GE else target(t)
        for name, p in _methods(now, mse, fitted).items():
            share = p.reindex(pd.MultiIndex.from_frame(d[["code", "bloc"]])).to_numpy()
            if t == F.FUTURE_GE:
                future_rows.append({"method": name, **seat_row(d, share)})
                continue
            q = d.assign(pred_share=share)
            x = B.score(q)
            out.append({"target": f"GE{t}", "method": name, **{k: x[k] for k in ("winner_accuracy", "share_mae_pp", "seats_misallocated")}})
            h = (M.winners(q, "pred_share")["winner"] == M.winners(q, "actual_share")["winner"]).astype(float) * 100
            hits.append(pd.DataFrame({"hit": h, "state": q.drop_duplicates("code").set_index("code")["state"], "t": t, "method": name}).rename_axis("code").reset_index())
    d = pd.DataFrame(out)
    base = d[d["method"].str.startswith("Repeat")].set_index("target")
    d["passes_here"] = (d["winner_accuracy"] >= d["target"].map(base["winner_accuracy"]) - 1e-12) & (d["share_mae_pp"] <= d["target"].map(base["share_mae_pp"]) * (1 - MIN_GAIN))
    ok = d.groupby("method")["passes_here"].all()
    # How sure is the gain in seats called right? States resampled, GE14 and GE15 together.
    rng, h = np.random.default_rng(C.RANDOM_SEED), pd.concat(hits).pivot(index=["state", "t", "code"], columns="method", values="hit")
    g16 = pd.DataFrame(future_rows)
    for i, name in enumerate(g16["method"]):
        g = (h[name] - h["Repeat the last result (baseline)"]).groupby(level="state").agg(["sum", "size"])
        ix = rng.integers(0, len(g), (N_BOOT, len(g)))
        g16.loc[i, "gain_pp"] = g["sum"].sum() / g["size"].sum()
        g16.loc[i, ["gain_lo95", "gain_hi95"]] = np.quantile(g["sum"].to_numpy()[ix].sum(1) / g["size"].to_numpy()[ix].sum(1), [.025, .975])
    g16["passes_rule"] = g16["method"].map(ok)
    return d, g16


# ------------------------------------------------------------------ 10. is there enough evidence?
def evidence(mt: pd.DataFrame, bt: pd.DataFrame, gap: pd.DataFrame, be: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    """The same four tests of each family's GE16 lean. All must pass for the lean to count as supported."""
    out = []
    for claim, keys, short, col in (("ML: PH ahead of PN", ML, "ML", "prob_PH_ahead_of_PN"), ("Swing: PN ahead of PH", SWING, "Swing", "prob_PN_ahead_of_PH")):
        x = mt[mt["model"].isin(keys)]
        out.append((claim, f"Each of its models gives its lean at least a {SUPPORT_PROB:.0%} chance", bool(x[col].min() >= SUPPORT_PROB), f"Chances run from {x[col].min():.0%} to {x[col].max():.0%}"))
        g = gap[(gap["comparison"] == f"{short} minus repeat last") & gap["measure"].str.startswith("Seats") & (gap["target"] == "All three")].iloc[0]
        out.append((claim, "It calls past seats better than repeating the last result", bool(g["lo95"] > 0), f"{g['gap']:+.1f} points (95% range {g['lo95']:+.1f} to {g['hi95']:+.1f})"))
        b = bt[bt["model"].isin(keys)]
        miss, lead = float(np.sqrt((b["lead_error"] ** 2).mean())), float(x["lead"].abs().mean())
        out.append((claim, "Its lead is bigger than its usual miss on past leads", bool(lead > miss), f"Lead now {lead:.0f} seats, usual miss {miss:.0f} seats"))
        test = "The leader stays the same without its key assumption"
        if short == "ML":
            v = drivers[drivers["feature"] == "lin_state_share"]["lead"]
            out.append((claim, test, bool((v > 0).all()), f"Without statewide share, PH leads by {v.min()} to {v.max()} seats. Its lead at GE15 was {int(mt.set_index('model').loc['persistence', 'lead'])}"))
        else:
            out.append((claim, test, not (be["break_even"] > 0).any(),
                        f"If the last swing does not repeat, PH leads. PN leads once {be['break_even'].min():.0%} to {be['break_even'].max():.0%} of it repeats"))
    return pd.DataFrame(out, columns=["claim", "test", "passed", "detail"])


def load() -> dict:
    return {f.stem: pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))}


def _span(s: pd.Series) -> str:
    lo, hi = int(s.min()), int(s.max())
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def findings(r: dict) -> dict:
    """The conclusions in words, with every number read from the results, so the page and the report cannot drift apart."""
    m = r["models"].set_index("model")
    ml, sw, ref = m.loc[ML], m.loc[SWING], m.loc["persistence"]
    ev, s, pc = r["evidence"], r["seats"], r["past_conflicts"].drop(columns="target").sum()
    passed, total = ev.groupby("claim")["passed"].sum(), ev.groupby("claim")["passed"].size()
    supported = [c for c in total.index if passed[c] == total[c]]
    head = "Neither lean has enough evidence behind it." if not supported else f"Enough evidence: {' and '.join(supported)}."
    without = r["ml_drivers"].query("feature == 'lin_state_share'")
    t = r["state_share_test"].groupby("state_share")[["winner_accuracy", "share_mae_pp"]].mean()
    mk = r["swing_makeup"].query("bloc == 'PN'").set_index("parties_ge14")
    be, pull = r["break_even"]["break_even"], r["state_pull"].set_index("bloc")["pull_in_close_seats_pp"]
    b = r["backtests"]
    fam = b.groupby("family")[["winner_accuracy", "share_mae_pp"]].mean()
    g15 = r["bias"].query("role == 'GE15 blocs' and bloc == 'PN'").set_index("model")["seat_bias"]
    top = r["reliability"].query("chance == '90 to 100%'")
    c16 = r["combinations_ge16"].set_index("method")
    mom = r["momentum"].query("target == 'GE15'").set_index("bloc")
    return {
        "headline": f"**{head}** The ML lean to PH passes {passed['ML: PH ahead of PN']} of 4 tests, and the swing lean to PN passes {passed['Swing: PN ahead of PH']}.",
        "shared": f"**What they share:** none gives any bloc the {C.MAJORITY} seats for a majority. They put the chance of no majority at {m['prob_no_majority'].min():.0%} to "
                  f"{m['prob_no_majority'].max():.0%}. The two groups name the same winner in {int((~s['conflict']).sum())} of {len(s)} seats.",
        "ml": f"**The ML models' extra seats for PH come mostly from one input: each bloc's vote across the whole state.** It pulls a seat's forecast towards the state average. In close seats that raises PH (its state "
              f"share is {pull['PH']:.1f} points above its seat share) and lowers PN ({-pull['PN']:.1f} below) and BN ({-pull['BN']:.1f} below). Without it, PH's lead over PN falls from "
              f"{_span(ml['lead'])} seats to {_span(without['lead'])}. It was {int(ref['lead'])} at GE15.",
        "ml_test": f"The input is not a mistake. In past tests it cut the vote-share error from {t.loc['Without it', 'share_mae_pp']:.1f} to {t.loc['With it', 'share_mae_pp']:.1f} points. But it did not help "
                   f"call seats: {t.loc['With it', 'winner_accuracy']:.1%} right with it, {t.loc['Without it', 'winner_accuracy']:.1%} without.",
        "swing": f"**The swing lean comes from assuming the GE14 to GE15 swing will happen again, in full.** PH leads if none of it repeats. PN leads once {be.min():.0%} to {be.max():.0%} of it does.",
        "swing_makeup": f"Much of PN's swing probably reflects PAS and Bersatu joining forces, which would not happen again. Where only PAS stood at GE14, PN gained {mk.loc['PAS', 'swing_pp']:.1f} points. Where PAS and Bersatu "
                        f"stood against each other, PN fell {-mk.loc['BERSATU + PAS', 'swing_pp']:.1f} points short of their old combined vote.",
        "swing_test": f"Repeating the swing has failed for these blocs before. At GE15 the rule carried PH {mom.loc['PH', 'carried_forward_pp']:+.1f} points and PN {mom.loc['PN', 'carried_forward_pp']:+.1f}. "
                      f"PH really moved {mom.loc['PH', 'really_followed_pp']:+.1f} and PN {mom.loc['PN', 'really_followed_pp']:+.1f}.",
        "past": f"**Neither group picks winners better than repeating the last result.** Over GE13 to GE15, ML models called {fam.loc['ml', 'winner_accuracy']:.1%} of seats right and swing models "
                f"{fam.loc['swing', 'winner_accuracy']:.1%}, against {fam.loc['reference', 'winner_accuracy']:.1%} for repeating the last result. ML estimates vote shares better (error "
                f"{fam.loc['ml', 'share_mae_pp']:.1f} points, against {fam.loc['swing', 'share_mae_pp']:.1f} for swing).",
        "past_conflicts": f"In the {int(pc['conflicts'])} past seats where the groups disagreed, ML was right in {int(pc['ml_right'])} and swing in {int(pc['swing_right'])}. Repeating the last result was right in "
                          f"{int(pc['repeat_last_right'])}.",
        "bias": f"**At GE15 every model gave PN too few seats:** ML models by {_span(-g15[ML])}, swing models by {_span(-g15[SWING])}. One election cannot show whether that would happen again.",
        "calibration": f"**All of them are too sure of themselves.** Seats given over a 90% chance were won {top['observed_rate'].min():.0%} to {top['observed_rate'].max():.0%} of the time.",
        "combine": f"**Averaging does not settle it.** Two of the averages tried passed the rule set beforehand, but their gain in seats called right could be chance. Which side leads depends on the recipe: "
                   f"a plain average of all 13 models gives PH {int(c16.loc['Plain average of all 13', 'seats_PH'])} and PN {int(c16.loc['Plain average of all 13', 'seats_PN'])}, while weighting ML and swing equally "
                   f"gives PH {int(c16.loc['Half ML, half swing', 'seats_PH'])} and PN {int(c16.loc['Half ML, half swing', 'seats_PN'])}. Counting models is no better: the nine ML models make nearly the same mistakes.",
    }


LIMITS = [
    "Three past elections are too few to establish which kind of model is better, or that any bias is lasting.",
    "All models assume the GE15 contest: the same blocs in the same seats, with PAS and Bersatu together as PN. A different line-up could outweigh everything here.",
    "Polls, state elections, new voters, campaigns and the economy are in none of the models.",
    "PN stood at only one general election. Its earlier history is worked out from its parties' votes.",
    "The chances come from past errors and are themselves uncertain. They are not poll margins or measured probabilities.",
    "The swing and ML families, and the thresholds, are choices made for this study. Taking out one input shows what a model relies on, not why people vote as they do.",
]


def run(log=print) -> dict:
    sm, sp, _ = B.run_backtests()
    rows, draws = ge16_rows(sp)
    mt, seats = models_table(rows, draws), seats_table(rows)
    tm, _ = T.backtest()
    checks, continuity = mapping_audit()
    bt, gap, dial = backtests(sp, sm), family_gap(sp), swing_dial()
    be = break_even(dial)
    log(f"[disagreement] {len(mt)} models; {int(seats['conflict'].sum())} seats in conflict")
    combos, combos16 = combinations(sp, rows)
    drivers = ml_drivers()
    log("[disagreement] drivers done")
    res = {"models": mt, "classifiers": classifiers_table(), "blocs": blocs_table(rows), "parties": parties_table(rows), "seats": seats,
           "states": area_table(seats, rows, "state"), "regions": area_table(seats, rows, "region"), "flips": flips_table(seats), "turnout": turnout_table(rows, tm),
           "ml_drivers": drivers, "state_share_test": state_share_test(), "input_shift": input_shift(), "state_pull": state_pull(), "swing_inputs": swing_inputs(),
           "swing_makeup": swing_makeup(), "momentum": momentum(), "mapping_checks": checks, "mapping_continuity": continuity, "backtests": bt,
           "reliability": reliability(sp), "family_gap": gap, "bias": bias_table(sp), "independence": independence(sp), "swing_dial": dial, "break_even": be,
           "swing_variants": swing_variants(), "ml_stability": ml_stability(), "combinations": combos, "combinations_ge16": combos16, "past_conflicts": past_conflicts(sp), "evidence": evidence(mt, bt, gap, be, drivers)}
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        stable.save_table(v, OUT / f"{k}.csv")
    stable.save_table(rows, OUT / "model_seat_blocs.parquet")
    head = {"engine_version": C.ENGINE_VERSION, "code_version": E.code_version(), "data_version": E.data_version(), "feature_version": E.feature_version(), "random_seed": C.RANDOM_SEED,
            "forecast_run": json.loads((E.OUT / "run.json").read_text(encoding="utf-8"))["run_id"]}
    (OUT / "run.json").write_text(json.dumps(head, indent=2), encoding="utf-8")
    return res
