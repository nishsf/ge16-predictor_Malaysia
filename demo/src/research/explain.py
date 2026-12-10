"""Explainability for the trained models.

The published forecast comes from persistence (last result carried forward), which explains itself. These
explanations are for the machine-learning alternatives: what they learned, and why they differ seat by seat.
They describe how a model uses its inputs. They are not causes of how people vote.

Contributions are for a model's raw output, before shares in a seat are rescaled to 100%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import backtest as B, config as C, features as F, forecast as FC, labels, models as M
from .experiments import OUT

PLAIN = labels.VALUES["feature"]
EXPLAINED = ["ridge", "gbm", "xgb", "lgbm", "cat", "rf"]


def permutation(key: str, target_ge: int = 15, repeats: int = 10) -> pd.DataFrame:
    """Rise in vote-share error on a held-out election when one input is shuffled. Model trained only on earlier ones."""
    m = M.make(key).fit(B.training_rows(target_ge))
    t = F.transition(target_ge)
    t = t[t["has_vote_data"]].reset_index(drop=True)

    def mae(d):
        return float((m.predict(d) - t["actual_share"]).abs().mean())

    base, rng, rows = mae(t), np.random.default_rng(C.RANDOM_SEED), []
    for f in m.features:
        ds = [mae(t.assign(**{f: rng.permutation(t[f].to_numpy())})) - base for _ in range(repeats)]
        rows.append({"model": key, "held_out": f"GE{target_ge}", "feature": f, "label": PLAIN[f],
                     "mae_increase_pp": float(np.mean(ds)), "sd": float(np.std(ds)), "base_mae_pp": base})
    return pd.DataFrame(rows).sort_values("mae_increase_pp", ascending=False)


def contributions(key: str) -> pd.DataFrame:
    """Per-row contribution of every input to the GE16 raw share. Exact for ridge; TreeSHAP for trees.
    base + sum(contributions) = the model's raw prediction."""
    import shap

    m = FC.train_final(key)
    X = F.transition(F.FUTURE_GE)
    x = X[m.features].to_numpy(float)
    if hasattr(m.estimator, "steps"):
        sc, lin = m.estimator[0], m.estimator[-1]
        sv, base = sc.transform(x) * lin.coef_, float(lin.intercept_)
    else:
        ex = shap.TreeExplainer(m.estimator)
        sv, base = np.asarray(ex.shap_values(x)), float(np.ravel(ex.expected_value)[0])
    out = pd.DataFrame(sv, columns=m.features)
    raw = m.raw_predict(X)
    out.insert(0, "model", key)
    out.insert(1, "code", X["code"].to_numpy())
    out.insert(2, "bloc", X["bloc"].to_numpy())
    out["base"], out["raw_prediction"] = base, raw
    out["additivity_error"] = np.abs(base + sv.sum(axis=1) - raw)
    return out


def partial_dependence(key: str, features: list[str], grid: int = 21) -> pd.DataFrame:
    """Average raw prediction as one input is moved across its 5th-95th percentile, others held as they are."""
    m, X = FC.train_final(key), B.training_rows(F.FUTURE_GE)
    rows = []
    for f in features:
        for v in np.linspace(*X[f].quantile([.05, .95]), grid):
            rows.append({"model": key, "feature": f, "label": PLAIN[f], "value": float(v),
                         "mean_prediction": float(np.mean(m.raw_predict(X.assign(**{f: v}))))})
    return pd.DataFrame(rows)


# Removing a group of inputs should not change a trustworthy forecast much if it barely changes the test score.
FRAGILITY_SETS = {
    "As used": lambda f: f,
    "Adding national share (rejected)": lambda f: f + ["lin_national_share"],
    "Without state share": lambda f: [x for x in f if x != "lin_state_share"],
    "Without contest and turnout": lambda f: [x for x in f if x not in ("n_blocs_target", "n_blocs_source", "src_turnout",
                                                                       "bloc_candidates_target")],
}


def feature_fragility() -> pd.DataFrame:
    """Backtest score and GE16 seats under different input sets. Large seat changes with equal scores = fragile."""
    from . import winner as W
    f16, rows = F.transition(F.FUTURE_GE), []

    def seats(p):
        c = M.winners(f16.assign(p=np.asarray(p)), "p")["winner"].value_counts()
        return {f"seats_{b}": int(c.get(b, 0)) for b in ("PH", "PN", "BN", "GPS")}

    for label, pick in FRAGILITY_SETS.items():
        feats = pick(list(F.FEATURES))
        for key in ["ridge", "rf", "xgb", "lgbm"]:
            acc = []
            for t in B.TARGETS:
                m = M.make(key)
                m.features = feats
                d = F.transition(t)
                d = d[d["has_vote_data"]].copy()
                d["pred_share"] = m.fit(B.training_rows(t)).predict(d).to_numpy()
                acc.append(B.score(d)["winner_accuracy"])
            m = M.make(key)
            m.features = feats
            rows.append({"inputs": label, "kind": "vote share", "model": M.make(key).label, "score": "accuracy",
                         "value": float(np.mean(acc)), **seats(m.fit(B.training_rows(F.FUTURE_GE)).predict(f16))})
        for key in ["logit", "xgb_clf", "lgbm_clf"]:
            ll = []
            for t in B.TARGETS:
                d = F.transition(t)
                d = d[d["has_vote_data"]]
                m = W.Classifier(key, *W.CLASSIFIERS[key], features=feats).fit(B.training_rows(t))
                ll.append(W.score(d.assign(prob=m.predict(d)))["log_loss"])
            m = W.Classifier(key, *W.CLASSIFIERS[key], features=feats).fit(B.training_rows(F.FUTURE_GE))
            rows.append({"inputs": label, "kind": "winner", "model": W.CLASSIFIERS[key][0], "score": "log loss",
                         "value": float(np.mean(ll)), **seats(m.predict(f16))})
    return pd.DataFrame(rows)


def residuals(share_preds: pd.DataFrame) -> pd.DataFrame:
    p = share_preds.dropna(subset=["actual_share"])
    return p[["target_ge", "model", "code", "seat", "state", "region", "bloc", "comparability", "pred_share", "actual_share"]] \
        .assign(residual=p["actual_share"] - p["pred_share"])


def disagreement() -> pd.DataFrame:
    """How many models pick each seat's most common winner, and the range of shares they give it."""
    s = FC.seat_models()
    g = s.groupby("code")["winner"]
    top = g.agg(lambda x: x.mode().iloc[0]).rename("most_common_winner")
    out = top.to_frame()
    out["models_agreeing"] = g.agg(lambda x: int((x == x.mode().iloc[0]).sum()))
    out["models"] = g.size()
    out["winners_named"] = g.agg(lambda x: ", ".join(x.value_counts().index))
    sh = s[s["winner"] == s["code"].map(top)].groupby("code")["winner_share"]
    out["share_low"], out["share_high"] = sh.min(), sh.max()
    info = F.transition(F.FUTURE_GE).drop_duplicates("code").set_index("code")[["seat", "state"]]
    return info.join(out).reset_index().sort_values("models_agreeing")


def run(share_preds: pd.DataFrame, log=print) -> dict:
    best = EXPLAINED
    perm = pd.concat([permutation(k) for k in best], ignore_index=True)
    con = pd.concat([contributions(k) for k in best], ignore_index=True)
    log(f"[explain] contributions for {len(con):,} model-bloc-seats; largest additivity error {con['additivity_error'].max():.1e}")
    top = perm.groupby("feature")["mae_increase_pp"].mean().nlargest(5).index.tolist()
    pdp = pd.concat([partial_dependence(k, top) for k in best], ignore_index=True)
    res = {"permutation_importance": perm, "contributions_ge16": con, "partial_dependence": pdp,
           "residuals": residuals(share_preds), "model_disagreement": disagreement(), "feature_fragility": feature_fragility()}
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        v.to_parquet(OUT / f"{k}.parquet", index=False) if k in ("contributions_ge16", "residuals") else v.to_csv(OUT / f"{k}.csv", index=False)
    return res
