"""Plain names for the column names and codes used in the data.

The data keeps its own names, so downloads and code still match. Only what the reader sees is changed, through
ui.table() and ui.chart(). Data Explorer is the exception: it shows the real column names on purpose.
"""
from __future__ import annotations

LABELS = {
    # places and contests
    "code": "Code", "seat": "Seat", "state": "State", "region": "Region", "bloc": "Bloc", "parties": "Parties", "party": "Party",
    "seats": "Seats", "election": "Election", "ge": "General election", "target": "Tested on", "held_out": "Tested on",
    "transition": "Between", "source_ge": "From GE", "target_ge": "To GE", "date": "Date", "kawasan": "Seat (Election Commission)",
    "winner": "Winner", "winner_bloc": "Winner", "ge15_winner": "GE15 winner", "ge15_margin": "GE15 margin (pp)",
    "runner_up": "Runner-up", "margin": "Margin (pp)", "margin_pp": "Margin (pp)", "margin_pct": "Margin (pp)",
    "majority": "Majority (votes)", "roll": "Registered voters", "ballots": "Ballots issued", "source": "Source",
    "dm_name": "Polling district", "valid_votes": "Valid votes", "votes": "Votes", "value": "Value", "series": "Series",
    # shares and forecasts
    "share": "Share (%)", "share_pct": "Vote share (%)", "vote_share_pct": "Vote share (%)", "pred_share": "Forecast share (%)",
    "actual_share": "Actual share (%)", "share_lo80": "80% range, low (%)", "share_hi80": "80% range, high (%)",
    "residual": "Actual minus forecast (pp)", "confidence": "Confidence", "chance": "Chance", "win_prob": "Chance of winning",
    "lin_share": "Parties' last share (%)", "share_low": "Lowest share (%)", "share_high": "Highest share (%)",
    "difference": "Difference (pp)", "status": "Status", "minority_winners": "Won with under half the vote",
    "close_seats": "Close seats", "median_margin_pp": "Median margin (pp)",
    # swing
    "swing_pp": "Swing (pp)", "swing": "Swing (pp)", "mean_swing_pp": "Average swing (pp)", "median_swing_pp": "Median swing (pp)",
    "mean_share_t": "Average share now (%)", "mean_lineage_share_t_1": "Average share last time (%)", "lineage_share_T-1": "Share last time (%)",
    "share_T": "Share now (%)", "lin_contested": "Stood last time (1 = yes)", "comparability": "Boundaries",
    # scenario
    "base_winner": "Baseline winner", "base_margin": "Baseline margin (pp)", "scn_winner": "Scenario winner",
    "scn_margin": "Scenario margin (pp)", "flipped_from": "Taken from",
    "winner_with_state_election": "With state election", "margin_with_state_election": "Margin with it (pp)",
    # turnout
    "turnout": "Turnout (%)", "turnout_total": "Turnout (%)", "pred_turnout": "Forecast turnout (%)", "ge15_turnout": "GE15 turnout (%)",
    "turnout_lo80": "80% range, low (%)", "turnout_hi80": "80% range, high (%)", "change_pp": "Change (pp)",
    "electorate_inperson": "Registered voters", "excluded_seats": "Seats left out", "postal_ballots_issued": "Postal ballots issued",
    "postal_streams": "Postal channels", "postal_zero_voters_total": "Postal channels with no voter count", "young_adults": "Aged 20 to 29 (%)",
    # models and tests
    "model": "Model", "model_label": "Model", "task": "Forecast of", "experiment": "Test", "trained_on": "Learned from",
    "training_elections": "Learned from", "n_train_rows": "Training rows", "features_from": "Inputs from", "ML training data": "ML learned from",
    "evaluable": "Can be tested", "winner_accuracy": "Seats called correctly", "accuracy": "Seats called correctly",
    "seats_misallocated": "Seats given to wrong bloc", "share_mae_pp": "Average share error (pp)", "share_rmse_pp": "Share error, RMSE (pp)",
    "share_mae_major_pp": "Share error, main blocs (pp)", "margin_mae_pp": "Average margin error (pp)", "mae_pp": "Average error (pp)",
    "rmse_pp": "RMSE (pp)", "bias_pp": "Bias (pp)", "balanced_accuracy": "Balanced accuracy", "precision_macro": "Precision",
    "recall_macro": "Recall", "f1_macro": "F1", "brier": "Brier score", "log_loss": "Log loss", "ece": "Calibration error",
    "gap_pp": "Difference (pp)", "win_prob_bin": "Forecast chance", "n": "Count", "mean_prob": "Average forecast chance",
    "observed_rate": "Won in fact", "feature": "Input", "coef_per_sd": "Effect (pp per 1 SD)", "alpha": "Penalty",
    "mean_prediction": "Average forecast share (%)", "mae_increase_pp": "Rise in error (pp)", "sd": "Spread", "pp": "Effect (pp)", "v": "Effect (pp)",
    "most_common_winner": "Most models say", "models_agreeing": "Models agreeing", "models": "Models", "winners_named": "Winners named",
    "model_id": "Model ID", "run_id": "Run ID", "timestamp": "Time (UTC)", "metrics": "Results", "data_version": "Data version",
    "code_version": "Code version", "sha256": "Checksum (SHA-256)",
    # model disagreement
    "family": "Kind of model", "ml_winner": "ML says", "swing_winner": "Swing says", "ml_agreeing": "ML models agreeing (of 9)",
    "swing_agreeing": "Swing models agreeing (of 3)", "published_winner": "Forecast", "disagreement": "Disagreement (0 to 100)", "conflict": "Conflict",
    "strong_conflict": "Strong conflict", "strong_conflicts": "Strong conflicts", "conflicts": "Seats in conflict", "ge15_seats": "GE15 seats",
    "reference": "Repeat GE15", "ml_low": "ML, lowest", "ml_mid": "ML, middle", "ml_high": "ML, highest", "swing_low": "Swing, lowest", "swing_mid": "Swing, middle",
    "swing_high": "Swing, highest", "swing_minus_ml": "Swing minus ML", "lead": "PH lead over PN (seats)", "held_by": "Held now by",
    "median_ge15_margin": "Typical GE15 margin (pp)", "conflict_pct": "Seats in conflict (%)", "claim": "Claim", "test": "Test", "passed": "Passed",
    "result": "Result", "assumption": "Assumption", "method": "Method",
    **{f"{f}_{b}": f"{n}: {b} seats" for f, n in (("ml", "ML"), ("swing", "Swing")) for b in ("PH", "PN", "BN")},
    **{f"{f}_share_{b}": f"{n}: {b} (%)" for f, n in (("ml", "ML"), ("swing", "Swing")) for b in ("PH", "PN", "BN")},
    **{f"{f}_prob_{b}": f"{n}: {b} chance" for f, n in (("ml", "ML"), ("swing", "Swing")) for b in ("PH", "PN", "BN")},
    **{f"gap_share_{b}": f"{b} share, swing minus ML (pp)" for b in ("PH", "PN", "BN")},
    **{f"seats_{b}": f"{b} seats" for b in ("PH", "PN", "BN", "GPS")}, **{f"vote_{b}": f"{b} vote (%)" for b in ("PH", "PN", "BN")},
    "seats_other": "Other seats", "agreed": "Seats where they agreed", "agreed_right": "Right there", "ml_right": "ML right", "swing_right": "Swing right",
    "neither_right": "Neither right", "repeat_last_right": "Repeating last result right", "predicted_lead": "Forecast lead (seats)", "actual_lead": "Real lead (seats)",
    "lead_error": "Missed by (seats)", "right_order": "Right order", "carried_forward_pp": "Swing carried forward (pp)", "really_followed_pp": "What really happened (pp)",
    "same_direction": "Same direction", "seat_correlation": "Match, seat by seat", "seats_given": "Seats forecast", "seats_won": "Seats won", "seat_bias": "Too many (+) or few (-)",
    "chance_of_right_order": "Chance given to the real order",
    # socioeconomic statistics
    "label": "Condition", "variable": "Variable", "outcome": "Result code", "outcome_label": "Result", "spec": "Spec", "spec_label": "Controls",
    "coef_pp_per_sd": "Effect (pp per 1 SD)", "lo95": "95% low", "hi95": "95% high", "p": "p-value", "p_cluster": "p-value",
    "p_robust": "p-value (robust)", "p_adjusted": "p-value (adjusted)", "vif": "Overlap (VIF)", "max_vif": "Worst overlap (VIF)",
    "spearman": "Rank correlation", "spearman_lo95": "95% low", "spearman_hi95": "95% high", "pearson": "Linear correlation",
    "odds_ratio_per_sd": "Odds ratio (per 1 SD)", "pseudo_r2": "Pseudo R²", "converged": "Fitted OK", "wins": "Seats won", "r2": "R²",
    "r2_adj": "R² (adjusted)", "breusch_pagan_p": "Uneven errors (p)", "jarque_bera_p": "Non-normal errors (p)",
    "residual_moran_i": "Leftover pattern (Moran's I)", "residual_moran_p": "Leftover pattern (p)", "state_clusters": "States",
    "reference_years": "Years available", "definition": "Meaning", "unit": "Unit", "dimension": "Topic", "level": "Level",
    "limitations": "Limits", "geographic_method": "How matched to seats", "column": "Column in source file", "missing_pct": "Missing (%)",
    "quality": "Quality", "publication_date": "Published", "file_last_modified": "File last changed", "wanted": "Wanted",
    "why_missing": "Why missing", "consequence": "Consequence",
    # data quality
    "anomaly": "Issue", "handling": "How it is handled", "check": "Check", "observed": "Found", "expected": "Expected", "detail": "Detail",
    "question": "Question", "how_checked": "How it was checked", "seats_with_vote_data": "Seats with votes", "candidate_records": "Candidates",
    "saluran_stat_rows": "Polling channels", "seats_with_valid_turnout": "Seats with turnout", "peninsular_boundary": "Peninsular boundaries",
    "sabah_boundary": "Sabah boundaries", "sarawak_boundary": "Sarawak boundaries", "min_same_code_area_overlap_pct": "Land in common (%)",
    "old_area_km2": "Old area (km²)", "new_area_km2": "New area (km²)", "old_not_new_km2": "Lost (km²)", "new_not_old_km2": "Gained (km²)",
    "symmetric_difference_km2": "Total difference (km²)", "old_seats": "Seats before", "new_seats": "Seats after",
    "spr_rows": "Rows from Election Commission", "winner_votes_match": "Winner's votes match", "majority_match": "Majority matches",
    "spr_party": "Party (Election Commission)", "spr_votes": "Votes (Election Commission)", "leading_votes": "Votes (this project)",
    "spr_majority": "Majority (Election Commission)", "source_id": "Source ID", "source_url": "Web page", "publisher": "Publisher",
    "licence": "Licence", "url": "Link", "downloaded_at": "Downloaded", "bytes": "Size (bytes)", "validation_status": "Checked",
}

# Codes inside tables, by column.
VALUES = {
    "family": {"ml": "Machine learning", "swing": "Swing", "reference": "Repeat last result"},
    "comparability": {
        "same_delimitation": "Unchanged", "assumed_same_delimitation": "Assumed unchanged",
        "redelineated_high_area_overlap": "Redrawn, over 90% of land kept", "redelineated_moderate_area_overlap": "Redrawn, 75 to 90% of land kept",
        "redelineated_low_area_overlap": "Redrawn, under 75% of land kept", "redelineated_unaudited": "Redrawn, not checked",
        "redelineated_no_overlap_record": "Redrawn, no record"},
    "feature": {
        "lin_share": "Bloc's past share here", "lin_share_norm": "Past share, rescaled to the blocs standing",
        "lin_contested": "Bloc's parties stood here last time", "lin_won": "Bloc's parties hold the seat",
        "lin_state_share": "Past share across the state", "lin_gap_to_top": "Gap to last winner", "src_margin": "Last winning margin",
        "src_turnout": "Last turnout", "n_blocs_target": "Blocs standing now", "n_blocs_source": "Blocs standing last time",
        "bloc_candidates_target": "Candidates from this bloc", "src_missing": "No vote last time (walkover)",
        "region_sabah": "Seat in Sabah", "region_sarawak": "Seat in Sarawak", "boundary_changed": "Boundary changed"},
    "task": {"share": "Vote share", "winner": "Chance of winning", "turnout": "Turnout"},
    "validation_status": {"passed": "Passed", "warning": "Passed with notes", "failed": "Failed"},
}

HELP = {
    "disagreement": "0 = both kinds of model give every bloc the same chance. 100 = nothing in common.",
    "strong_conflict": "At least 7 of 9 ML models name one bloc, and all 3 swing models name another.",
    "seat_correlation": "1 = each seat's last swing repeated exactly. 0 = no link. Below 0 = it tended to reverse.",
    "log_loss": "Rewards being sure when right and punishes being sure when wrong. Lower is better.",
    "brier": "Average squared error of the chances. Lower is better.", "ece": "Gap between forecast chances and how often they came true.",
    "bias_pp": "Above 0 = forecast too high.", "vif": "Above about 5, conditions overlap too much to separate.",
    "max_vif": "Above about 5, conditions overlap too much to separate.", "coef_pp_per_sd": "Change for a typical (1 standard deviation) difference.",
    "coef_per_sd": "Change in forecast share for a typical (1 standard deviation) difference.",
    "comparability": "Land is a warning sign only. Votes are never moved by area.",
}


def is_raw(name: str) -> bool:
    """Does this look like a code name rather than words for a reader?"""
    s = str(name)
    return "_" in s or (s[:1].islower() and s.isascii() and " " not in s and s not in ("p-value",))


def label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    if is_raw(name):
        s = str(name).replace("_", " ").strip()
        return s[:1].upper() + s[1:]
    return str(name)
