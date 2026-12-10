"""Experiment engine: backtest every model, record every run, save trained models, write GE16 predictions.

  registry   demo/models/experiments/registry.jsonl   one line per (run, task, model, held-out election); append-only
             (a rerun with the same code, data and scores keeps its run ID and adds nothing)
  models     demo/models/trained/<task>__<model>.joblib + .json   the fitted model and how it was made
  outputs    demo/outputs/research/*.csv
"""
from __future__ import annotations

import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd

from .. import backtest as B, config as C, features as F, forecast as FC, loader, models as M, provenance, stable, uncertainty as U
from . import intervals as I, turnout_ml as T, winner as W

OUT = C.OUTPUT_DIR / "research"
REGISTRY = C.MODEL_DIR / "experiments" / "registry.jsonl"
TRAINED = C.MODEL_DIR / "trained"
RUN_LABELS = ("run_id", "timestamp")  # what differs between two otherwise identical runs
TEST_DESIGN = {13: "A", 14: "B", 15: "C"}


def _hash(files) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def code_version() -> str:
    """Fingerprint of the engine source (it also covers changes not yet committed to git)."""
    return _hash((C.DEMO_DIR / "src").rglob("*.py"))


def feature_version() -> str:
    return _hash([C.DEMO_DIR / "src" / n for n in ("features.py", "blocs.py", "loader.py")])


def data_version() -> str:
    """Forecast inputs plus the headline and boundary files the research tasks also read."""
    extra = [loader._latest_raw(s, "*.parquet") for s in ("meco_headline_ballots", "meco_headline_stats")]
    borneo = C.REFERENCE_DIR / "boundary_overlap_borneo.csv"
    return _hash(provenance.input_files() + extra + ([borneo] if borneo.exists() else []))


def packages() -> dict:
    from importlib.metadata import version
    names = ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "statsmodels", "shap"]
    return {"python": platform.python_version(), **{n: version(n) for n in names}}


def run_header() -> dict:
    now = pd.Timestamp.now(tz="UTC")
    return {"run_id": now.strftime("%Y%m%dT%H%M%SZ"), "timestamp": now.isoformat(), "engine_version": C.ENGINE_VERSION,
            "code_version": code_version(), "feature_version": feature_version(), "data_version": data_version(),
            "random_seed": C.RANDOM_SEED}


# ------------------------------------------------------------------ registry
def _params(est) -> dict:
    if est is None:
        return {}
    est = est[-1] if hasattr(est, "steps") else est
    return {k: v for k, v in est.get_params().items() if isinstance(v, (int, float, str, bool))}


def experiment_records(results: dict) -> list[dict]:
    """One record per test, without the run's own details."""
    rows = []
    for task, (metrics, factory, features) in results.items():
        for r in metrics.to_dict("records"):
            t = int(r["target"][2:])
            try:
                obj = factory(r["model"])
            except KeyError:  # simulated baselines have no estimator
                obj = None
            names = {"target", "model", "model_label", "status", "trained_on", "n_train_rows", "target_ge"}
            rows.append({"task": task, "experiment": TEST_DESIGN[t], "model": r["model"],
                         "model_label": r["model_label"], "held_out": r["target"],
                         "training_elections": f"GE11 to GE{t - 1}" if r.get("n_train_rows") else "none (rule-based)",
                         "n_train_rows": r.get("n_train_rows", 0), "features": features,
                         "hyperparameters": _params(getattr(obj, "estimator", None)),
                         "metrics": {k: v for k, v in r.items() if k not in names and isinstance(v, (int, float)) and np.isfinite(v)}})
    # Through JSON, so that they compare like for like with the records on file.
    return [json.loads(json.dumps(r, default=str)) for r in rows]


def append_registry(header: dict, records: list[dict]) -> int:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({**header, **r}) + "\n")
    return len(records)


def repeated_run(head: dict, selected: dict, records: list[dict]) -> dict | None:
    """The last run's details if this one repeats it: same code, data, packages, choices and scores. Otherwise None."""
    try:
        last = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
        new = {"run_id": last["run_id"], "timestamp": last["timestamp"], **{k: v for k, v in head.items() if k not in RUN_LABELS},
               "selected": selected, "packages": packages(), "boundary_version": boundary_version()}
        if new != last:
            return None
        old = [r for r in map(json.loads, REGISTRY.read_text(encoding="utf-8").splitlines()) if r["run_id"] == last["run_id"]]
    except (OSError, ValueError, KeyError):  # no earlier run, or its files are damaged
        return None
    if not stable.same_value([{k: v for k, v in r.items() if k not in head} for r in old], records):
        return None
    return {k: last[k] for k in head}


def registry() -> pd.DataFrame:
    if not REGISTRY.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(x) for x in REGISTRY.read_text(encoding="utf-8").splitlines() if x.strip()])


# ------------------------------------------------------------------ saved models
def save_model(task: str, key: str, obj, header: dict, features: list, trained_on: str, metrics: dict) -> str:
    TRAINED.mkdir(parents=True, exist_ok=True)
    f = TRAINED / f"{task}__{key}.joblib"
    joblib.dump(obj, f, compress=3)
    meta = {**header, "model_id": f"{task}__{key}@{header['run_id']}", "task": task, "model": key,
            "model_label": getattr(obj, "label", key), "features": features, "trained_on": trained_on,
            "n_train_rows": getattr(obj, "n_train_", 0), "hyperparameters": _params(getattr(obj, "estimator", None)),
            "backtest_metrics": metrics, "file": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            "packages": packages()}
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta["model_id"]


def load_model(task: str, key: str):
    """Load a saved model, refusing a file that does not match its recorded checksum (a joblib file can run code)."""
    f = TRAINED / f"{task}__{key}.joblib"
    meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
    if hashlib.sha256(f.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"{f.name} does not match its recorded checksum; retrain it")
    return joblib.load(f), meta


def saved_models() -> pd.DataFrame:
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(TRAINED.glob("*.json"))]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the run
def _by(preds, metrics_target, col):
    p = preds.dropna(subset=["actual_share"]).copy()
    p["abs_err"] = (p["pred_share"] - p["actual_share"]).abs()
    p["err"] = p["pred_share"] - p["actual_share"]
    return p.groupby(["target_ge", "model", col]).agg(rows=("abs_err", "size"), mae_pp=("abs_err", "mean"),
                                                      bias_pp=("err", "mean")).reset_index()




def run(log=print) -> dict:
    head = run_header()
    sm, sp, _ = B.run_backtests()
    log(f"[share] {len(sm)} model-election tests")
    wm, wp = W.backtest(sp)
    log(f"[winner] {len(wm)} model-election tests")
    tm, tp = T.backtest()
    log(f"[turnout] {len(tm)} model-election tests")

    share_sel, win_sel, turn_sel = B.select_model(sm), W.select(wm), T.select(tm)
    share_mae_sel = sm.groupby("model")["share_mae_pp"].mean().idxmin()
    log(f"[select] share {share_sel} (lowest share error: {share_mae_sel}) · winner {win_sel} · turnout {turn_sel}")
    selected = {"share": share_sel, "share_lowest_error": share_mae_sel, "winner": win_sel, "turnout": turn_sel}
    records = experiment_records({"share": (sm[sm["status"] == "evaluated"], M.make, F.FEATURES), "winner": (wm, W.make, F.FEATURES),
                                  "turnout": (tm, T.TurnoutModel, T.FEATURES)})
    repeat = repeated_run(head, selected, records)
    head = repeat or head
    log(f"[experiments] {'repeats run' if repeat else 'new run'} {head['run_id']} · code {head['code_version']} · data {head['data_version']}")
    gaps = I.accuracy_vs_baseline(sp)
    cov = pd.concat([I.coverage(sp, share_sel, "pred_share", "actual_share", I.SHARE_EDGES).assign(task="vote share"),
                     I.coverage(tp, turn_sel, "pred", "actual").assign(task="turnout")], ignore_index=True)

    # ---- final models, trained on every election, saved
    full = B.training_rows(F.FUTURE_GE)
    trained_on = "GE11 to GE15 (4 transitions)"

    def summary(m, key):
        return m[m["model"] == key].drop(columns=["model", "model_label"]).to_dict("records")

    ids = {}
    for key in M.MODEL_FACTORIES:
        obj = FC.train_final(key)
        ids["share", key] = save_model("share", key, obj, head, F.FEATURES, trained_on if obj.needs_training else "none (rule-based)",
                                       summary(sm, key))
    for key in W.ORDER:
        ids["winner", key] = save_model("winner", key, W.make(key).fit(full), head, F.FEATURES, trained_on, summary(wm, key))
    ttrain = T.train_rows(F.FUTURE_GE)
    for key in T.ORDER:
        ids["turnout", key] = save_model("turnout", key, T.TurnoutModel(key).fit(ttrain), head, T.FEATURES,
                                         trained_on if key not in T.LABELS else "none (rule-based)", summary(tm, key))
    log(f"[models] {len(ids)} saved in {TRAINED}")

    pred = predict_ge16(sp, tp, share_sel, win_sel, turn_sel, head, ids)
    n = 0 if repeat else append_registry(head, records)
    log(f"[registry] {n} experiment records added" + (": same code, data and scores as the last run" if repeat else ""))

    res = {"share_metrics": sm, "winner_metrics": wm, "turnout_metrics_full_roll": tm, "accuracy_gap_to_persistence": gaps,
           "interval_coverage": cov, "share_error_by_bloc": _by(sp, sm, "bloc"), "share_error_by_state": _by(sp, sm, "state"),
           "turnout_error_by_state": tp.assign(abs_err=(tp["pred"] - tp["actual"]).abs()).groupby(
               ["target_ge", "model", "state"])["abs_err"].mean().rename("mae_pp").reset_index(),
           "winner_backtest_predictions": wp, "turnout_backtest_predictions": tp,
           "ge16_predictions_seats": pred["seats"], "ge16_predictions_blocs": pred["blocs"],
           "ge16_national": pred["national"], "ge16_state": pred["state"]}
    OUT.mkdir(parents=True, exist_ok=True)
    written = [k for k, v in res.items() if stable.save_table(v, OUT / f"{k}.csv")]
    log(f"[outputs] {len(written)} of {len(res)} tables changed" + (f": {', '.join(written)}" if written else ""))
    (OUT / "run.json").write_text(json.dumps({**head, "selected": selected, "packages": packages(),
                                              "boundary_version": boundary_version()}, indent=2), encoding="utf-8")
    return {**res, "selected": selected, "head": head}


def boundary_version() -> str:
    return ", ".join(f"{r} {C.DELIMITATION[r][15]}" for r in C.DELIMITATION)


def predict_ge16(share_preds, turn_preds, share_key, win_key, turn_key, head, ids) -> dict:
    """GE16 tables from the SAVED models, with intervals and full provenance on every row."""
    df = F.transition(F.FUTURE_GE).copy()
    share, _ = load_model("share", share_key)
    clf, _ = load_model("winner", win_key)
    tmod, _ = load_model("turnout", turn_key)
    df["pred_share"] = share.predict(df).to_numpy()
    df["classifier_prob"] = clf.predict(df)
    prior = share_preds[share_preds["model"] == share_key].dropna(subset=["actual_share"])
    iv = I.apply(df["pred_share"], I.half_widths(prior["pred_share"], prior["actual_share"], I.SHARE_EDGES))
    df = pd.concat([df.reset_index(drop=True), iv.add_prefix("share_")], axis=1)
    df["win_prob"], _ = U.simulate(df, "pred_share", U.error_scales(prior), n_sims=4000)

    td = T.transition(F.FUTURE_GE)
    tprior = turn_preds[turn_preds["model"] == turn_key]
    td["pred_turnout"] = tmod.predict(td)
    tiv = I.apply(td["pred_turnout"], I.half_widths(tprior["pred"], tprior["actual"])).add_prefix("turnout_")
    td = pd.concat([td[["code", "pred_turnout"]], tiv], axis=1)

    w = M.winners(df, "pred_share")
    seats = df.drop_duplicates("code")[["code", "seat", "state", "region"]].set_index("code").join(w)
    seats["win_prob"] = [df.loc[(df["code"] == c) & (df["bloc"] == b), "win_prob"].iloc[0] for c, b in seats["winner"].items()]
    top = df.sort_values(["code", "classifier_prob", "bloc"], ascending=[True, False, True]).drop_duplicates("code").set_index("code")
    seats["classifier_winner"], seats["classifier_prob"] = top["bloc"], top["classifier_prob"]
    s15 = loader.load_seats(15).set_index("code")
    t15 = loader.seat_total_turnout()
    t15 = t15[t15["ge"] == 15].set_index("code")
    seats = seats.join(td.set_index("code"))
    # Votes, for scale only: the GE15 roll at the forecast turnout, less the GE15 rate of unused and spoilt ballots.
    valid = t15["roll"] * seats["pred_turnout"] / 100 * (s15["total_valid_votes"] / t15["ballots"])
    seats["margin_votes_approx"] = (seats["margin"] / 100 * valid).round(-1)
    stamp = {"share_model_id": ids["share", share_key], "winner_model_id": ids["winner", win_key],
             "turnout_model_id": ids["turnout", turn_key], "engine_version": head["engine_version"],
             "code_version": head["code_version"], "feature_version": head["feature_version"],
             "data_version": head["data_version"], "boundary_version": boundary_version(),
             "training_period": "GE11 (2004) to GE15 (2022)", "predicted_at": head["timestamp"]}
    seats = seats.reset_index().assign(**stamp)

    cols = ["code", "seat", "state", "bloc", "parties", "pred_share", "share_lo80", "share_hi80", "share_lo90", "share_hi90",
            "win_prob", "classifier_prob"]
    valid_by = df["code"].map(valid)
    df["votes"] = df["pred_share"] / 100 * valid_by
    nat = (df.groupby("bloc")["votes"].sum() / df["votes"].sum() * 100).rename("vote_share_pct").reset_index()
    nat["seats"] = nat["bloc"].map(seats["winner"].value_counts()).fillna(0).astype(int)
    nat = nat.sort_values(["seats", "vote_share_pct"], ascending=False).assign(**stamp)
    sv = df.groupby(["state", "bloc"])["votes"].sum().rename("votes").reset_index()
    sv["vote_share_pct"] = sv["votes"] / sv.groupby("state")["votes"].transform("sum") * 100
    sc = seats.groupby(["state", "winner"]).size().rename("seats").reset_index().rename(columns={"winner": "bloc"})
    roll = t15["roll"]
    tw = seats.assign(b=seats["pred_turnout"] * seats["code"].map(roll), r=seats["code"].map(roll)).groupby("state")[["b", "r"]].sum()
    sv = sv.merge(sc, on=["state", "bloc"], how="left").fillna({"seats": 0}).drop(columns="votes")
    sv["state_turnout_pct"] = sv["state"].map(tw["b"] / tw["r"])
    return {"seats": seats, "blocs": df[cols].assign(share_model_id=stamp["share_model_id"], predicted_at=head["timestamp"]),
            "national": nat, "state": sv.assign(share_model_id=stamp["share_model_id"], predicted_at=head["timestamp"])}


def verify() -> pd.DataFrame:
    """Reload every saved model and check it reproduces the stored GE16 forecast exactly."""
    sel = json.loads((OUT / "run.json").read_text(encoding="utf-8"))["selected"]
    df = F.transition(F.FUTURE_GE)
    rows = []
    stored = pd.read_csv(OUT / "ge16_predictions_blocs.csv").set_index(["code", "bloc"])
    for task, key, col, data in [("share", sel["share"], "pred_share", df), ("winner", sel["winner"], "classifier_prob", df)]:
        m, meta = load_model(task, key)
        p = pd.Series(np.asarray(m.predict(data)), index=pd.MultiIndex.from_frame(data[["code", "bloc"]]))
        rows.append({"model_id": meta["model_id"], "max_difference": float((p - stored[col].reindex(p.index)).abs().max())})
    m, meta = load_model("turnout", sel["turnout"])
    td = T.transition(F.FUTURE_GE)
    st = pd.read_csv(OUT / "ge16_predictions_seats.csv").set_index("code")["pred_turnout"]
    rows.append({"model_id": meta["model_id"], "max_difference": float(np.abs(m.predict(td) - st.reindex(td["code"]).to_numpy()).max())})
    out = pd.DataFrame(rows)
    out["reproduced"] = out["max_difference"] < 1e-6
    out["data_unchanged"] = data_version() == meta["data_version"]
    out["code_unchanged"] = code_version() == meta["code_version"]
    return out
