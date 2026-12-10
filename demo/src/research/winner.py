"""Winner prediction as classification.

The set of blocs changes at every election, so a fixed multi-class label ("BN", "PN", ...) cannot be learned
at T-1 and predicted at T. Each candidate bloc in a seat is scored instead (did it win?), and the scores are
rescaled so the blocs standing in a seat sum to 1. That gives a proper probability over the seat's real choices
without merging any parties or coalitions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import backtest as B, config as C, features as F, models as M, uncertainty as U

EPS = 1e-3


def _pipe(est):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), est)


def _logit():
    from sklearn.linear_model import LogisticRegression
    return _pipe(LogisticRegression(C=0.3, max_iter=5000))


def _rf():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=8, max_features=0.5, n_jobs=-1,
                                  random_state=C.RANDOM_SEED)


def _xgb():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, learning_rate=0.04, max_depth=3, min_child_weight=5, subsample=0.8,
                         colsample_bytree=0.8, reg_lambda=5, random_state=C.RANDOM_SEED)


def _lgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=200, learning_rate=0.04, num_leaves=8, min_child_samples=20, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=C.RANDOM_SEED,
                          verbose=-1, deterministic=True, force_row_wise=True)


def _cat():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=300, learning_rate=0.04, depth=4, l2_leaf_reg=5,
                              random_seed=C.RANDOM_SEED, verbose=False, allow_writing_files=False)


class Classifier:
    def __init__(self, key, label, factory, features=None):
        self.key, self.label, self.estimator = key, label, factory()
        self.features = list(features or F.FEATURES)

    def fit(self, train):
        self.estimator.fit(train[self.features].to_numpy(float), train["actual_won"].astype(int).to_numpy())
        self.n_train_ = len(train)
        return self

    def predict(self, df) -> np.ndarray:
        return per_seat(df, self.estimator.predict_proba(df[self.features].to_numpy(float))[:, 1])


def per_seat(df, raw) -> np.ndarray:
    p = pd.Series(np.clip(raw, 1e-6, None), index=df.index)
    return (p / p.groupby(df["code"]).transform("sum")).to_numpy()


class HoldRate:
    """Baseline: the bloc that inherits the seat wins it at the historical rate; others share the rest by size."""
    key, label = "hold_rate", "Seat-holder baseline (historical hold rate)"

    def fit(self, train):
        held = train[train["lin_won"] == 1]
        self.rate_ = float(held["actual_won"].astype(float).mean())
        self.n_train_ = len(train)
        return self

    def predict(self, df):
        own = df["lin_won"] == 1
        share = df["lin_share"].clip(lower=0.5)
        rest = share.where(~own, 0)
        rest = rest / rest.groupby(df["code"]).transform("sum").replace(0, np.nan)
        any_own = own.groupby(df["code"]).transform("any")
        p = np.where(own, self.rate_, rest.fillna(0) * np.where(any_own, 1 - self.rate_, 1.0))
        return per_seat(df, p)


CLASSIFIERS = {
    "logit": ("Logistic regression", _logit), "rf_clf": ("Random forest classifier", _rf),
    "xgb_clf": ("XGBoost classifier", _xgb), "lgbm_clf": ("LightGBM classifier", _lgbm),
    "cat_clf": ("CatBoost classifier", _cat),
}


def make(key: str):
    return HoldRate() if key == "hold_rate" else Classifier(key, *CLASSIFIERS[key])


ORDER = ["hold_rate"] + list(CLASSIFIERS)


def score(t: pd.DataFrame) -> dict:
    """t: one row per (seat, bloc) with prob and actual_won."""
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

    o = t.sort_values(["code", "prob", "bloc"], ascending=[True, False, True])
    pick = o.drop_duplicates("code").set_index("code")["bloc"]
    act = t[t["actual_won"].astype(bool)].set_index("code")["bloc"]
    pick = pick.reindex(act.index)
    pr, rc, f1, _ = precision_recall_fscore_support(act, pick, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(act, pick, average="weighted", zero_division=0)
    won = t["actual_won"].astype(float)
    p_act = t[t["actual_won"].astype(bool)].set_index("code")["prob"]
    bins = pd.cut(t["prob"], [0, .1, .3, .5, .7, .9, 1], include_lowest=True)
    rel = pd.DataFrame({"p": t["prob"], "w": won}).groupby(bins, observed=True).agg(n=("w", "size"), p=("p", "mean"),
                                                                                  w=("w", "mean"))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bal = balanced_accuracy_score(act, pick)
    return {"seats": len(act), "accuracy": float((act == pick).mean()), "balanced_accuracy": float(bal),
            "precision_macro": float(pr), "recall_macro": float(rc), "f1_macro": float(f1), "f1_weighted": float(fw),
            # Brier per seat: sum over the seat's blocs of (p - outcome)^2, averaged over seats (0 best, 2 worst)
            "brier": float(((t["prob"] - won) ** 2).groupby(t["code"]).sum().mean()),
            "log_loss": float(-np.log(p_act.clip(EPS, 1)).mean()),
            "ece": float((rel["n"] * (rel["p"] - rel["w"]).abs()).sum() / rel["n"].sum())}


def backtest(share_preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, preds = [], []
    for t in B.TARGETS:
        test0 = F.transition(t)
        test0 = test0[test0["has_vote_data"]]
        train = B.training_rows(t)
        for key in ORDER:
            m = make(key).fit(train)
            d = test0[["code", "seat", "state", "bloc", "actual_won"]].assign(prob=m.predict(test0), model=key, target_ge=t)
            rows.append({"target": f"GE{t}", "model": key, "model_label": m.label, "n_train_rows": m.n_train_, **score(d)})
            preds.append(d)
        # Persistence made probabilistic with error scales from EARLIER backtests only.
        prior = share_preds[(share_preds["model"] == "persistence") & (share_preds["target_ge"] < t)]
        now = share_preds[(share_preds["model"] == "persistence") & (share_preds["target_ge"] == t)].reset_index(drop=True)
        if len(prior):
            p, _ = U.simulate(now, "pred_share", U.error_scales(prior), n_sims=4000)
            d = now[["code", "seat", "state", "bloc", "actual_won"]].assign(prob=per_seat(now, p), model="persistence_sim",
                                                                           target_ge=t)
            rows.append({"target": f"GE{t}", "model": "persistence_sim", "model_label": "Persistence + simulated error",
                         "n_train_rows": 0, **score(d)})
            preds.append(d)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def select(metrics: pd.DataFrame) -> str:
    """On log loss: a probability model should be chosen on the quality of its probabilities."""
    from .intervals import simplest_good_enough
    return simplest_good_enough(metrics, "log_loss", ["hold_rate"])
