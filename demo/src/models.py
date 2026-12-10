"""Vote-share models: explainable baselines, linear, multilevel and tree-based regressors.

Every model predicts a raw share for each (seat, bloc) contesting at the
target election; `normalise` then clips at a small floor and rescales so the
blocs in each seat sum to 100%. The winner is the bloc with the highest share.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .features import FEATURES

FLOOR = 0.1  # percentage points: every contesting bloc keeps a minimal share


def normalise(df: pd.DataFrame, col: str = "raw_pred") -> pd.Series:
    raw = df[col].clip(lower=FLOOR)
    return raw / raw.groupby(df["code"]).transform("sum") * 100


class BaseModel:
    name = "base"
    label = "Base"
    description = ""
    needs_training = False
    needs_lag2 = False

    def fit(self, train: pd.DataFrame) -> "BaseModel":
        return self

    def raw_predict(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> pd.Series:
        tmp = df[["code"]].copy()
        tmp["raw_pred"] = self.raw_predict(df)
        return normalise(tmp)


class Persistence(BaseModel):
    name, label = "persistence", "Persistence (last result carried forward)"
    description = ("Each bloc keeps the vote share its member parties won at the previous election in the same "
                   "seat; shares of parties no longer standing are redistributed proportionally.")

    def raw_predict(self, df):
        return df["lin_share"].to_numpy(float)


class NationalSwingContinuation(BaseModel):
    name, label = "national_swing", "National swing continuation"
    description = ("Previous seat share plus the bloc lineage's national swing between the two previous elections, "
                   "measured only over seats its parties contested both times, assuming the trend continues. A bloc "
                   "with no such seat gets no swing. Needs two earlier elections.")
    needs_lag2 = True

    def raw_predict(self, df):
        swing = df["l4l_national_swing"].fillna(0.0)
        return (df["lin_share"] + swing).to_numpy(float)


class StateSwingContinuation(BaseModel):
    name, label = "state_swing", "State swing continuation"
    description = "As national swing continuation, but using the lineage's swing within the seat's state."
    needs_lag2 = True

    def raw_predict(self, df):
        swing = df["l4l_state_swing"].fillna(0.0)
        return (df["lin_share"] + swing).to_numpy(float)


class SeatSwingContinuation(BaseModel):
    name, label = "seat_swing", "Constituency swing continuation"
    description = ("As national swing continuation, but using the lineage's swing in that seat alone. Zero where the "
                   "bloc's parties did not stand both times, or where the seat's boundary changed too much to compare.")
    needs_lag2 = True

    def raw_predict(self, df):
        return (df["lin_share"] + df["l4l_seat_swing"].fillna(0.0)).to_numpy(float)


@dataclass
class _SkModel(BaseModel):
    estimator: object = None
    features: list = field(default_factory=lambda: list(FEATURES))
    needs_training = True

    def fit(self, train):
        X = train[self.features].to_numpy(float)
        y = train["actual_share"].to_numpy(float)
        self.estimator.fit(X, y)
        self.n_train_ = len(train)
        return self

    def raw_predict(self, df):
        return self.estimator.predict(df[self.features].to_numpy(float))


def make_ridge():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = _SkModel(estimator=make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))))
    m.name, m.label = "ridge", "Ridge regression (ML)"
    m.description = ("Linear model with L2 penalty on standardised lineage, seat-context and contest features, "
                     "trained only on earlier election transitions. Coefficients are inspectable.")
    return m


def make_gbm():
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = _SkModel(estimator=HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
        random_state=C.RANDOM_SEED))
    m.name, m.label = "gbm", "Gradient boosting (ML)"
    m.description = "Gradient-boosted trees on the same features as the ridge model, with conservative settings."
    return m


def _sk(name, label, description, estimator):
    m = _SkModel(estimator=estimator)
    m.name, m.label, m.description = name, label, description
    return m


# Hyperparameters below are fixed in advance and deliberately conservative: with 2-4 training transitions,
# tuning against any held-out election would be fitting to the answer. Ridge and lasso choose their penalty
# by cross-validation INSIDE the training rows only.
def make_linear():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return _sk("linear", "Linear regression (ML)", "Ordinary least squares on the same features.",
               make_pipeline(StandardScaler(), LinearRegression()))


def make_lasso():
    from sklearn.linear_model import LassoCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return _sk("lasso", "Lasso regression (ML)", "Linear model with an L1 penalty, which drops weak features.",
               make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=C.RANDOM_SEED)))


def make_rf():
    from sklearn.ensemble import RandomForestRegressor
    return _sk("rf", "Random forest (ML)", "Average of 400 randomised trees, at least 8 rows per leaf.",
               RandomForestRegressor(n_estimators=400, min_samples_leaf=8, max_features=0.5,
                                     random_state=C.RANDOM_SEED, n_jobs=-1))


def make_xgb():
    from xgboost import XGBRegressor
    return _sk("xgb", "XGBoost (ML)", "Regularised boosted trees.",
               XGBRegressor(n_estimators=300, learning_rate=0.04, max_depth=4, min_child_weight=10, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=5, random_state=C.RANDOM_SEED))


def make_lgbm():
    from lightgbm import LGBMRegressor
    return _sk("lgbm", "LightGBM (ML)", "Leaf-wise boosted trees.",
               LGBMRegressor(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=20, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=C.RANDOM_SEED,
                             verbose=-1, deterministic=True, force_row_wise=True))


def make_cat():
    from catboost import CatBoostRegressor
    return _sk("cat", "CatBoost (ML)", "Symmetric boosted trees.",
               CatBoostRegressor(iterations=400, learning_rate=0.04, depth=5, l2_leaf_reg=5,
                                 random_seed=C.RANDOM_SEED, verbose=False, allow_writing_files=False))


class Multilevel(BaseModel):
    """Seats within states: state-specific intercept and slope, partially pooled towards the national line."""
    name, label = "multilevel", "Multilevel model, seats within states (ML)"
    description = ("Linear mixed model. How strongly a bloc's past share carries over may differ by state; each state's "
                   "estimate is shrunk towards the national one in proportion to how little data it has.")
    needs_training = True
    fixed = ["lin_share_norm", "lin_state_share", "lin_contested", "lin_won", "n_blocs_target"]

    def _design(self, df):
        x = (df[self.fixed].astype(float) - self.mean_) / self.sd_
        x.insert(0, "const", 1.0)
        return x

    def fit(self, train):
        import warnings

        import statsmodels.api as sm
        raw = train[self.fixed].astype(float)
        self.mean_, self.sd_ = raw.mean(), raw.std().replace(0, 1.0)
        x = self._design(train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sm.MixedLM(train["actual_share"].astype(float), x, groups=train["state"],
                           exog_re=x[["const", "lin_share_norm"]]).fit(reml=True, method="lbfgs")
        self.beta_ = r.fe_params
        self.state_ = {k: v.to_numpy() for k, v in r.random_effects.items()}
        self.converged_, self.n_train_ = bool(r.converged), len(train)
        return self

    def raw_predict(self, df):
        x = self._design(df)
        re = np.vstack([self.state_.get(s, np.zeros(2)) for s in df["state"]])  # unseen state: national line
        return (x @ self.beta_).to_numpy() + (x[["const", "lin_share_norm"]].to_numpy() * re).sum(axis=1)


MODEL_FACTORIES = {
    "persistence": Persistence,
    "national_swing": NationalSwingContinuation,
    "state_swing": StateSwingContinuation,
    "seat_swing": SeatSwingContinuation,
    "linear": make_linear,
    "ridge": make_ridge,
    "lasso": make_lasso,
    "multilevel": Multilevel,
    "rf": make_rf,
    "gbm": make_gbm,
    "xgb": make_xgb,
    "lgbm": make_lgbm,
    "cat": make_cat,
}


def make(name: str) -> BaseModel:
    return MODEL_FACTORIES[name]()


def ridge_coefficients(model: _SkModel) -> pd.DataFrame:
    pipe = model.estimator
    ridge = pipe[-1]
    return pd.DataFrame({"feature": model.features, "coef_per_sd": ridge.coef_}).sort_values(
        "coef_per_sd", key=np.abs, ascending=False).assign(alpha=ridge.alpha_)


def winners(df: pd.DataFrame, share_col: str) -> pd.DataFrame:
    """Per seat: winning bloc, its share, runner-up and margin under `share_col`."""
    # bloc name breaks exact ties, so the result never depends on row order
    o = df.sort_values(["code", share_col, "bloc"], ascending=[True, False, True])
    pos = o.groupby("code").cumcount()
    first = o[pos == 0].set_index("code")
    second = o[pos == 1].set_index("code")
    out = pd.DataFrame({"winner": first["bloc"], "winner_share": first[share_col]})
    out["runner_up"] = second["bloc"]
    out["runner_up_share"] = second[share_col]
    out["margin"] = out["winner_share"] - out["runner_up_share"].fillna(0)
    return out
