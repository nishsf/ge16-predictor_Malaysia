"""End-to-end pipeline: validate -> features -> backtest -> calibrate -> GE16 forecast.

Run from the ge16-predictor folder:
    python -m demo.src.pipeline
Writes CSV/JSON outputs to demo/outputs and model metadata to demo/models.
Source data folders are only read.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from . import audit, backtest as B, config as C, features as F, forecast as FC, landscape, models as M, provenance, stable, turnout as T, \
    uncertainty as U, validation as V


def run(write: bool = True, n_sims: int = 4000, verbose: bool = True) -> dict:
    t0 = time.time()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    checks = V.run_checks()
    log(f"[validate] {int((checks.status == 'PASS').sum())}/{len(checks)} checks passed")

    metrics, preds, by_class = B.run_backtests()
    seat_tot = B.seat_totals(preds)
    selected = B.select_model(metrics)
    log(f"[backtest] {int((metrics.status == 'evaluated').sum())} model-election evaluations; selected: {selected}")

    calib = U.calibration_check(preds, selected, test_ge=15, n_sims=n_sims)
    calib_p = U.calibration_check(preds, "persistence", test_ge=15, n_sims=n_sims)
    log(f"[calibrate] GE15 Brier {calib.get('brier', float('nan')):.4f} (deterministic "
        f"{calib.get('brier_deterministic', float('nan')):.4f}), ECE {calib.get('ece', float('nan')):.3f}")

    t_metrics, t_preds = T.backtest()
    rows, seats, draws, meta = FC.forecast_ge16(selected, preds, n_sims=n_sims)
    proj = FC.seat_projection(seats, draws)
    proj_all = FC.projections_all_models()
    log(f"[forecast] GE16 seats: " + ", ".join(f"{r.bloc} {r.projected_seats}" for r in proj.head(6).itertuples()))

    ridge = FC.train_final("ridge")
    coefs = M.ridge_coefficients(ridge)

    res = {
        "checks": checks, "coverage": V.coverage_matrix(), "spr_crosscheck": V.spr_crosscheck(),
        "comparability": F.comparability_table(),
        "metrics": metrics, "backtest_predictions": preds, "metrics_by_comparability": by_class,
        "backtest_seat_totals": seat_tot, "selected_model": selected,
        "calibration": calib, "calibration_persistence": calib_p,
        "turnout_metrics": t_metrics, "turnout_predictions": t_preds,
        "forecast_rows": rows, "forecast_seats": seats, "forecast_projection": proj, "seat_draws": draws,
        "forecast_meta": meta, "ridge_coefficients": coefs, "projections_all_models": proj_all,
    }
    res["state_draws"] = landscape.state_draws(rows, meta["scales"], n_sims)
    res["seat_models"] = FC.seat_models()
    res["government_draws"] = landscape.government_draws(rows, meta["scales"], n_sims)
    res["state_summary"] = landscape.state_summary(res)
    res["run_meta"] = provenance.run_meta(selected, meta)
    res["audit"] = audit.run_audit(res)
    n_bad = int((res["audit"]["status"] != "PASS").sum())
    log(f"[audit] {len(res['audit']) - n_bad}/{len(res['audit'])} calculation audits passed")
    if write:
        _write(res)
        log(f"[write] outputs in {C.OUTPUT_DIR}")
    log(f"[done] {time.time() - t0:.1f}s")
    return res


def _write(res: dict) -> None:
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tables = ["state_summary", "audit", "checks", "coverage", "comparability", "metrics", "metrics_by_comparability", "backtest_seat_totals",
              "turnout_metrics", "forecast_seats", "forecast_projection", "ridge_coefficients",
              "projections_all_models"]
    for k in tables:
        stable.save_table(res[k], C.OUTPUT_DIR / f"{k}.csv")
    stable.save_table(res["backtest_predictions"], C.OUTPUT_DIR / "backtest_predictions.csv")
    fr = res["forecast_rows"][["code", "seat", "state", "region", "bloc", "parties", "lin_share", "pred_share", "win_prob"]]
    stable.save_table(fr, C.OUTPUT_DIR / "forecast_ge16_bloc_shares.csv")
    cal = {k: v for k, v in res["calibration"].items() if k != "reliability"}
    if "reliability" in res["calibration"]:
        stable.save_table(res["calibration"]["reliability"], C.OUTPUT_DIR / "calibration_reliability_ge15.csv")
    meta = {"selected_model": res["selected_model"], "forecast": res["forecast_meta"], "calibration_ge15": cal,
            "assumptions": FC.__doc__.strip(), "run": res["run_meta"],
            "dissolved_since_ge15": C.DISSOLVED_SINCE_GE15}
    _save_card(json.loads(json.dumps(meta, default=str)), C.MODEL_DIR / "model_card.json")


def _save_card(card: dict, path) -> bool:
    """Write the model card unless only its time would change. Returns whether it wrote."""
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        if stable.same_value(old, {**card, "run": {**card["run"], "generated_at": old["run"]["generated_at"]}}):
            return False
    except (OSError, ValueError, KeyError):  # none yet, or damaged
        pass
    path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return True


if __name__ == "__main__":
    run()
