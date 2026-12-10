"""Scenario simulator: user assumptions applied on top of a baseline.

Scenarios are hypotheticals, kept apart from the model forecast: the baseline
table is never modified; a new table is returned. Every scenario is recalculated
seat by seat; national totals are only ever a count of seat winners.

Swing: a bloc's share changes by exactly the requested number of percentage
points (national + state-specific + seat-specific), in every seat where it stands. The blocs that
were not swung absorb the change in proportion to their size, so a seat always
sums to 100%. A share cannot leave 0-100%; if the requested swings together
exceed 100% in a seat (or every bloc there is swung), that seat is rescaled to
100% and the bloc gets less than requested.

Turnout: in-person turnout changes by `turnout_delta_pp`, limited to 0-100%.
Postal votes do not change (they have no turnout rate in the data). A uniform
change alone does not alter shares. If a voter mix is given, the extra (or lost)
votes are split across blocs in those proportions, which can change winners.
Blocs not standing in a seat get no share of the mix there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M


def _apply_swing(share: pd.Series, delta: pd.Series, code: pd.Series) -> pd.Series:
    """Give swung blocs exactly share+delta; scale the other blocs to fill the rest of each seat."""
    total = share.groupby(code).transform("sum").replace(0, np.nan)
    share = (share / total * 100).fillna(0.0)
    moved = delta != 0
    if not moved.any():
        return share
    new = (share + delta).clip(0, 100).where(moved, 0.0)
    fixed = new.groupby(code).transform("sum")
    rest = share.where(~moved, 0.0)
    rest_sum = rest.groupby(code).transform("sum")
    scale = ((100 - fixed).clip(lower=0) / rest_sum.replace(0, np.nan)).fillna(0.0)
    out = new + rest * scale
    # Seats whose swings overshoot 100%, or where every bloc is swung, are rescaled.
    seat_sum = out.groupby(code).transform("sum")
    out = (out / seat_sum.replace(0, np.nan) * 100)
    return out.fillna(share)  # every bloc swung to zero: impossible request, keep the baseline


def apply_scenario(base: pd.DataFrame, share_col: str, national_swing: dict | None = None,
                   state_swing: dict | None = None, turnout_delta_pp: float = 0.0,
                   turnout_mix: dict | None = None, base_turnout_col: str = "base_turnout",
                   valid_votes_col: str = "base_valid_votes",
                   inperson_votes_col: str = "base_inperson_votes",
                   seat_swing: dict | None = None) -> pd.DataFrame:
    """base: one row per (code, bloc) with share_col, state, base_turnout, base_valid_votes and
    optionally base_inperson_votes (valid votes cast in person; defaults to all valid votes)."""
    d = base.copy()
    delta = pd.Series(0.0, index=d.index)
    for bloc, pp in (national_swing or {}).items():
        delta += np.where(d["bloc"] == bloc, pp, 0.0)
    for (state, bloc), pp in (state_swing or {}).items():
        delta += np.where((d["bloc"] == bloc) & (d["state"] == state), pp, 0.0)
    for (code, bloc), pp in (seat_swing or {}).items():
        delta += np.where((d["bloc"] == bloc) & (d["code"] == code), pp, 0.0)
    d["scn_share"] = _apply_swing(d[share_col].astype(float), delta, d["code"])

    t0 = d[base_turnout_col].astype(float)
    t1 = (t0 + turnout_delta_pp).clip(0, 100)
    d["scn_turnout"] = t1
    votes = d["scn_share"] / 100 * d[valid_votes_col]
    inperson = d[inperson_votes_col] if inperson_votes_col in d else d[valid_votes_col]
    # Seats without a valid base turnout are left unchanged.
    extra = (inperson * (t1 / t0.where(t0 > 0) - 1)).fillna(0.0)
    if turnout_mix and (extra != 0).any():
        w = d["bloc"].map(turnout_mix).fillna(0.0).astype(float)
        wsum = w.groupby(d["code"]).transform("sum")
        w = (w / wsum.where(wsum > 0)).fillna(d["scn_share"] / 100)  # no mixed bloc here: proportional
    else:
        w = d["scn_share"] / 100
    target_total = d[valid_votes_col] + extra
    votes = (votes + extra * w).clip(lower=0)
    got = votes.groupby(d["code"]).transform("sum").replace(0, np.nan)
    d["scn_votes"] = (votes / got * target_total).fillna(0.0)
    d["scn_share"] = (votes / got * 100).fillna(0.0)
    return d


def sensitivity(base: pd.DataFrame, share_col: str, blocs: list, swings=range(-10, 11)) -> pd.DataFrame:
    """Seats won by each bloc as it alone gains or loses support everywhere, the others absorbing it."""
    d = base[["code", "seat", "state", "bloc", share_col]].assign(base_turnout=np.nan, base_valid_votes=1.0)
    rows = []
    for b in blocs:
        for pp in swings:
            w = M.winners(apply_scenario(d, share_col, national_swing={b: float(pp)} if pp else None), "scn_share")["winner"]
            rows.append({"bloc": b, "swing_pp": pp, "seats": int((w == b).sum())})
    return pd.DataFrame(rows)


def scenario_seats(d: pd.DataFrame, base_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    wb = M.winners(d, base_col).add_prefix("base_")
    ws = M.winners(d, "scn_share").add_prefix("scn_")
    seats = d.drop_duplicates("code")[["code", "seat", "state"]].set_index("code").join(wb).join(ws).reset_index()
    seats["flipped"] = seats["base_winner"] != seats["scn_winner"]
    b = seats["base_winner"].value_counts()
    s = seats["scn_winner"].value_counts()
    allb = b.index.union(s.index)
    totals = pd.DataFrame({"bloc": allb, "baseline_seats": b.reindex(allb, fill_value=0).to_numpy(),
                           "scenario_seats": s.reindex(allb, fill_value=0).to_numpy()})
    totals["change"] = totals["scenario_seats"] - totals["baseline_seats"]
    return seats, totals.sort_values("scenario_seats", ascending=False).reset_index(drop=True)
