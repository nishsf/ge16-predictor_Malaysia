"""GE16 experimental forecast.

Assumptions (all shown in the app):
  1. Contest configuration: each seat is contested by the blocs that stood
     there at GE15, with GE15 bloc composition. Parties documented as
     dissolved since (config.DISSOLVED_SINCE_GE15) are removed. GE16 nominations,
     pacts and other coalition changes are unknown and are NOT modelled.
  2. Boundaries: GE15 delimitation still in force. A Sarawak redelineation review is
     under way (2026) and could change this; its proposal is not used.
  3. No opinion polls, by-election or state-election results are used.
  4. Electorate: GE15 in-person electorate (the GE16 roll is not in the data).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import backtest as B, blocs, config as C, features as F, models as M, turnout as T, uncertainty as U


@lru_cache(maxsize=None)
def train_final(model_name: str) -> M.BaseModel:
    model = M.make(model_name)
    if model.needs_training:
        model.fit(B.training_rows(F.FUTURE_GE))
    return model


def seat_flags() -> pd.DataFrame:
    seats = blocs.seat_bloc_results(15).drop_duplicates("code")[["code", "seat", "state", "region", "winner_bloc"]]
    comp = F.comparability_table()
    low = set(comp[comp["comparability"].isin(F.NOT_COMPARABLE)]["code"])
    walk = set(F.seat_context(12).query("top_share.isna()", engine="python").index)
    lin14 = F.transition(15)[["code", "bloc", "lin_contested"]]
    w = seats.merge(lin14, left_on=["code", "winner_bloc"], right_on=["code", "bloc"], how="left")
    no_record = set(w[w["lin_contested"].fillna(0) == 0]["code"])
    rows = []
    for r in seats.itertuples():
        flags = []
        if r.code in low:
            flags.append("last boundary change: low same-code area overlap (earlier history not comparable)")
        if r.code in walk:
            flags.append("GE12 walkover: no GE12 vote data")
        if r.code in no_record:
            flags.append(f"GE15 winner ({r.winner_bloc}) has no GE14 record in this seat")
        rows.append({"code": r.code, "flags": "; ".join(flags), "n_flags": len(flags),
                     "insufficient_history": r.code in no_record or r.code in low})
    return pd.DataFrame(rows)


def forecast_ge16(model_name: str, backtest_preds: pd.DataFrame, n_sims: int = 4000):
    model = train_final(model_name)
    df = F.transition(F.FUTURE_GE).copy()
    df["pred_share"] = model.predict(df).to_numpy()

    prior = backtest_preds[backtest_preds["model"] == model_name]
    if prior.empty:  # fall back to persistence errors, stated in 'uncertainty_source'
        prior = backtest_preds[backtest_preds["model"] == "persistence"]
    scales = U.error_scales(prior)
    df["win_prob"], seat_draws = U.simulate(df, "pred_share", scales, n_sims=n_sims)

    w = M.winners(df, "pred_share")
    seats = df.drop_duplicates("code")[["code", "seat", "state", "region"]].set_index("code").join(w)
    seats["winner_prob"] = df.loc[df.groupby("code")["win_prob"].idxmax()].set_index("code")["win_prob"]
    seats["prob_of_point_winner"] = df.set_index(["code", "bloc"])["win_prob"].reindex(
        list(zip(seats.index, seats["winner"]))).to_numpy()
    ge15 = M.winners(blocs.seat_bloc_results(15).rename(columns={"share": "s"}), "s")
    seats["ge15_winner"] = ge15["winner"]
    seats["ge15_margin"] = ge15["margin"]
    seats["change_from_ge15"] = seats["winner"] != seats["ge15_winner"]
    seats["confidence"] = np.select(
        [seats["prob_of_point_winner"] >= 0.9, seats["prob_of_point_winner"] >= 0.7],
        ["likely", "lean"], "toss-up")
    seats = seats.reset_index().merge(seat_flags(), on="code", how="left")
    turnout_model = T.select_model()
    to = T.forecast_ge16(turnout_model)[["code", "pred_turnout", "electorate_inperson"]]
    seats = seats.merge(to, on="code", how="left")
    seats["model"] = model_name
    meta = {"model": model_name, "model_label": model.label, "scales": scales, "n_sims": n_sims,
            "turnout_model": turnout_model, "turnout_model_label": T.TURNOUT_MODELS[turnout_model],
            "uncertainty_source": f"backtest errors of '{prior['model'].iloc[0]}' on GE{scales['source_targets']}",
            "n_train_rows": getattr(model, "n_train_", 0)}
    return df, seats, seat_draws, meta


def projections_all_models() -> pd.DataFrame:
    """GE16 point seat projection under every model, to show model dependence."""
    df = F.transition(F.FUTURE_GE)
    rows = []
    for name in B.MODEL_ORDER:
        model = train_final(name)
        p = df.assign(pred_share=model.predict(df).to_numpy())
        for bloc, n in M.winners(p, "pred_share")["winner"].value_counts().items():
            rows.append({"model": name, "model_label": model.label, "bloc": bloc, "projected_seats": int(n)})
    return pd.DataFrame(rows)


def seat_models() -> pd.DataFrame:
    """Forecast winner and share in every seat under every model, to show where models disagree."""
    df = F.transition(F.FUTURE_GE)
    out = []
    for name in B.MODEL_ORDER:
        model = train_final(name)
        w = M.winners(df.assign(p=model.predict(df).to_numpy()), "p").reset_index()
        out.append(w.assign(model=name, model_label=model.label))
    return pd.concat(out, ignore_index=True)


def seat_projection(seats: pd.DataFrame, seat_draws: pd.DataFrame) -> pd.DataFrame:
    point = seats["winner"].value_counts()
    ge15 = seats["ge15_winner"].value_counts()
    out = pd.DataFrame({"bloc": sorted(set(point.index) | set(ge15.index) | set(seat_draws.columns))})
    out["projected_seats"] = out["bloc"].map(point).fillna(0).astype(int)
    out["ge15_seats"] = out["bloc"].map(ge15).fillna(0).astype(int)
    out["change"] = out["projected_seats"] - out["ge15_seats"]
    for q, name in [(0.1, "p10"), (0.5, "median"), (0.9, "p90")]:
        out[f"sim_{name}"] = out["bloc"].map(seat_draws.quantile(q)).fillna(0).astype(int)
    out["prob_majority_alone"] = out["bloc"].map((seat_draws >= C.MAJORITY).mean()).fillna(0)
    unprojected = C.N_SEATS - int(out["projected_seats"].sum())
    if unprojected:
        out = pd.concat([out, pd.DataFrame([{"bloc": "Unprojected", "projected_seats": unprojected}])])
    return out.sort_values("projected_seats", ascending=False).reset_index(drop=True)
