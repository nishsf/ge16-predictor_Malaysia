"""Calculation audit: re-derive displayed numbers by an independent route and compare.

validation.py asks "is the input data consistent?"; this module asks "does the
dashboard show what the data and the model actually imply?"
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import blocs, config as C, loader, models as M, scenario as S, uncertainty as U


def _raw_winner_blocs(ge: int) -> pd.Series:
    """Winning bloc per seat, counted directly from the raw polling-channel ballots."""
    b = pd.read_parquet(loader._latest_raw(f"saluran_ballots_ge{ge}", f"ge{ge}_ballots.parquet"),
                        columns=["seat", "candidate_uid", "party", "party_uid", "coalition", "votes"])
    b["code"] = b["seat"].str.slice(0, 5)
    v = b.groupby(["code", "candidate_uid", "party", "coalition"], as_index=False)["votes"].sum()
    v["bloc"] = blocs.candidate_bloc(v)
    v = v[v["votes"] > 0].sort_values(["code", "votes"], ascending=[True, False])
    return v.drop_duplicates("code").set_index("code")["bloc"]


def run_audit(res: dict) -> pd.DataFrame:
    rows = []

    def check(question, how, ok, detail):
        rows.append({"status": "PASS" if ok else "FAIL", "question": question, "how_checked": how, "detail": detail})

    for ge in C.ELECTIONS:
        raw = _raw_winner_blocs(ge)
        r = blocs.seat_bloc_results(ge)
        r = r[r["has_vote_data"]]
        shown = M.winners(r, "share")["winner"]
        diff = [c for c in shown.index if raw.get(c) != shown[c]]
        check(f"Are the GE{ge} seat winners genuine results?", "Recount of raw polling-channel ballots per candidate",
              not diff, f"{len(shown) - len(diff)} of {len(shown)} polled seats agree" + (f"; differ: {diff}" if diff else ""))

    rows_f, seats, proj = res["forecast_rows"], res["forecast_seats"], res["forecast_projection"]
    sums = rows_f.groupby("code")["pred_share"].sum()
    check("Do forecast vote shares add to 100% in every seat?", "Sum of bloc shares per seat",
          len(sums) == C.N_SEATS and np.allclose(sums, 100), f"{len(sums)} seats, {sums.min():.3f}–{sums.max():.3f}%")

    w = M.winners(rows_f, "pred_share")["winner"]
    shown = seats.set_index("code")["winner"]
    tot = w.value_counts()
    shown_tot = proj.set_index("bloc")["projected_seats"]
    ok = (w.reindex(shown.index) == shown).all() and all(shown_tot.get(b, 0) == n for b, n in tot.items())
    check("Do the national seat totals come from constituency forecasts?", "Recount of the highest share in each seat",
          bool(ok) and int(shown_tot.sum()) == C.N_SEATS, f"{int(shown_tot.sum())} seats; " +
          ", ".join(f"{b} {n}" for b, n in tot.items()))

    fresh = M.make(res["selected_model"])
    if not fresh.needs_training:
        again = fresh.predict(rows_f).to_numpy()
        check("Is the forecast reproducible?", "Second independent model run on the same inputs",
              np.allclose(again, rows_f["pred_share"]), f"maximum difference {np.abs(again - rows_f['pred_share']).max():.1e} pp")
    p1, _ = U.simulate(rows_f, "pred_share", res["forecast_meta"]["scales"], n_sims=250)
    p2, _ = U.simulate(rows_f, "pred_share", res["forecast_meta"]["scales"], n_sims=250)
    check("Are the simulated probabilities reproducible?", "Two runs with the fixed seed", np.array_equal(p1, p2),
          f"seed {C.RANDOM_SEED}")

    gone = set(rows_f["bloc"]) & set(C.DISSOLVED_SINCE_GE15)
    check("Are dissolved parties left out of the GE16 contest?", "Documented list in config", not gone,
          "removed: " + ", ".join(C.DISSOLVED_SINCE_GE15))

    b = rows_f[["code", "seat", "state", "bloc", "pred_share"]].assign(base_turnout=75.0, base_valid_votes=10000.0)
    z = S.apply_scenario(b, "pred_share")
    check("Does an empty scenario equal its baseline?", "Scenario with no assumptions",
          np.allclose(z["scn_share"], z["pred_share"]), f"{z['code'].nunique()} seats")
    big = tot.index[0]
    x = S.apply_scenario(b, "pred_share", national_swing={big: 5.0})
    g = (x["scn_share"] - x["pred_share"])[(x["bloc"] == big) & (x["pred_share"] <= 95)]
    # a seat with no other bloc cannot absorb a swing; none is expected
    check("Does a +5 pp swing move a bloc by exactly 5 pp?", f"{big} +5 in every seat it contests",
          np.allclose(g, 5), f"{len(g)} seats, {g.min():.2f} to {g.max():.2f} pp")
    ss, _ = S.scenario_seats(x, "pred_share")
    re = M.winners(x, "scn_share")["winner"]
    check("Does the scenario recalculate each constituency?", "Winners recounted from scenario seat shares",
          (re.reindex(ss["code"]).to_numpy() == ss["scn_winner"].to_numpy()).all() and len(ss) == C.N_SEATS,
          f"{int(ss['flipped'].sum())} seats change hands at {big} +5 pp")
    return pd.DataFrame(rows)
