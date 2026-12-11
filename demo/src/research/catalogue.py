"""Source registry and feature dictionary, generated from the collector's own records so they cannot drift.

    python -m demo.src.research.run catalogue     # writes docs/data_dictionary/*.csv
"""
from __future__ import annotations

import pandas as pd
import yaml

from .. import config as C
from . import socio_data as D

DOCS = C.PROJECT_DIR / "docs" / "data_dictionary"

OFFICIAL_DOMAINS = ("dosm.gov.my", "data.gov.my", "spr.gov.my")


def source_registry() -> pd.DataFrame:
    cfg = yaml.safe_load((C.PROJECT_DIR / "config.yaml").read_text(encoding="utf-8"))
    man, rows = D.manifest(), []
    for s in cfg["sources"]:
        m = man.get(s["id"], {})
        url = s.get("page_url") or ""
        level = next((k for k in ("parlimen", "dun", "dm", "district", "state") if k in s["id"]), "see file")
        if s["id"].startswith("saluran"):
            level = "polling channel"
        rows.append({
            "dataset_id": s["id"], "title": s["name"], "source_organisation": s.get("publisher"), "source_url": url,
            # From the web address only. ElectionData.MY is an independent research project, not a government body.
            "source_type": "government" if any(d in url for d in OFFICIAL_DOMAINS) else "independent research or other",
            "category": s["category"], "geographic_level": level, "licence": s.get("licence"),
            "status": "collected" if m else "not collected", "downloaded_at": (m.get("downloaded_at") or "")[:10],
            "file_format": m.get("file_format"), "rows": m.get("row_count"),
            "variables": ", ".join(m.get("column_names") or []), "validation": m.get("validation_status"),
            "known_warnings": "; ".join((m.get("validation_report") or {}).get("warnings") or [])[:300],
            "sha256": m.get("sha256"), "raw_path": m.get("raw_path"), "notes": s.get("notes", "")})
    return pd.DataFrame(rows)


# name -> (definition, source, when known, missing values)
_E, _P = "Election results at T-1", "Nomination day of T"
FEATURE_DICTIONARY = pd.DataFrame([
    ("lin_share", "Vote share won in this seat at T-1 by the parties that form the bloc at T", _E, "State share if the seat had no poll; 0 if its parties did not stand"),
    ("lin_share_norm", "lin_share rescaled so the blocs standing at T sum to 100", _E, "Equal split if every bloc had 0"),
    ("lin_contested", "1 if any of the bloc's parties stood here at T-1", _E, "none"),
    ("lin_won", "1 if one of the bloc's parties won here at T-1", _E, "none"),
    ("lin_state_share", "The bloc's parties' share of the state's votes at T-1", _E, "0"),
    ("lin_gap_to_top", "lin_share minus the T-1 winner's share", _E, "0"),
    ("src_margin", "Winning margin at T-1, pp", _E, "Median of the election, flagged by src_missing"),
    ("src_turnout", "Turnout at T-1 (in person; full roll for GE11, where that is all that is recorded)", _E, "Median, flagged by src_missing"),
    ("n_blocs_target", "Blocs standing at T", _P, "none"),
    ("n_blocs_source", "Blocs standing at T-1", _E, "Median"),
    ("bloc_candidates_target", "Candidates the bloc fields in the seat at T", _P, "none"),
    ("src_missing", "1 if the seat had no poll at T-1", _E, "none"),
    ("region_sabah", "1 if in Sabah", "Geography", "none"),
    ("region_sarawak", "1 if in Sarawak", "Geography", "none"),
    ("boundary_changed", "1 if the seat was redrawn between T-1 and T", "Boundary files", "none"),
    ("l4l_national_swing / l4l_state_swing / l4l_seat_swing", "Change in the bloc's parties' share, T-2 to T-1, over seats contested both times (swing models only)", "Election results at T-1 and T-2", "0"),
    ("log_src_roll", "Log of registered voters at T-1 (turnout models only)", _E, "Median"),
], columns=["feature", "definition", "known_from", "missing_values"])

REJECTED_FEATURES = pd.DataFrame([
    ("lin_national_share", "The bloc's share of all votes at T-1. Takes only a handful of values per election, so models memorise blocs with it. Adding it changes one classifier's GE16 forecast for BN from 26 seats to about 90 without changing its test score."),
    ("Income, poverty, employment, density", "Seat-level data starts in 2019, so no model using them can be tested on an earlier election. Within GE15 they barely improve a forecast that knows the GE14 result."),
    ("Candidate incumbency", "Candidate IDs were checked and the input tested: too small a gain, see research/incumbency.py. GE16 candidates are also unknown until nomination day."),
    ("Candidate ethnicity, sex, age", "In the source files, deliberately not loaded. Personal traits are not used to predict votes."),
    ("Polls, by-elections, state elections", "Shown for context. No backtest supports a way of weighting them."),
], columns=["feature", "why_not_used"])


def run() -> dict:
    DOCS.mkdir(parents=True, exist_ok=True)
    out = {"source_registry": source_registry(), "feature_dictionary": FEATURE_DICTIONARY, "rejected_features": REJECTED_FEATURES,
           "socioeconomic_dictionary": D.dictionary(), "socioeconomic_gaps": D.GAPS, "socioeconomic_timing": D.temporal_table()}
    for k, v in out.items():
        v.to_csv(DOCS / f"{k}.csv", index=False, encoding="utf-8")
    return out
