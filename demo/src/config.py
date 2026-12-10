"""Paths, election metadata and documented modelling assumptions.

Every path is resolved relative to this file, so the engine works whatever the
current working directory is. Nothing here writes to the project's data folder.
"""
from __future__ import annotations

from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = DEMO_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

HIST_DIR = DATA_DIR / "processed" / "historical"
RAW_DIR = DATA_DIR / "raw"
XVAL_DIR = DATA_DIR / "interim" / "historical_cross_validation"
BOUNDARY_AUDIT_DIR = DATA_DIR / "processed" / "boundary_crosswalk"
SPR_RESULTS_FILE = DATA_DIR / "manual_inbox" / "spr_results_official" / "keputusan-pru-(parlimen).csv"

OUTPUT_DIR = DEMO_DIR / "outputs"
MODEL_DIR = DEMO_DIR / "models"
REFERENCE_DIR = DEMO_DIR / "reference"
REPORT_DIR = DEMO_DIR / "reports"
LOG_DIR = DEMO_DIR / "logs"

ELECTIONS = [12, 13, 14, 15]
# GE11 (2004) is training history only: never a forecast target, and Sarawak is left out because its
# 2005 redelineation renumbered the seats. Peninsular and Sabah seats are identical at GE11 and GE12.
HISTORY_ELECTIONS = [11]
LAG_ELECTIONS = HISTORY_ELECTIONS + ELECTIONS
HISTORY_EXCLUDED_REGIONS = {11: ["Sarawak"]}
ELECTION_DATES = {11: "2004-03-21", 12: "2008-03-08", 13: "2013-05-05", 14: "2018-05-09", 15: "2022-11-19"}
SPR_YEAR_TO_GE = {2008: 12, 2013: 13, 2018: 14, 2022: 15}
N_SEATS = 222
MAJORITY = 112

# Region is used for boundary vintages: W.P. Labuan (P.166) is held in the
# Peninsular boundary files and is part of the audited Peninsular 2003->2018 set.
REGION_OF_STATE = {"Sabah": "Sabah", "Sarawak": "Sarawak"}  # default: Peninsular


def region_of(state: str) -> str:
    return REGION_OF_STATE.get(state, "Peninsular")


# Boundary vintage in force at each election, by region. Inferred from the
# boundary files held in data/raw; legal effective dates are NOT verified
# (see the boundary audit).
DELIMITATION = {
    "Peninsular": {11: "2003", 12: "2003", 13: "2003", 14: "2018", 15: "2018"},
    "Sabah": {11: "2003", 12: "2003", 13: "2003", 14: "2003", 15: "2019"},
    "Sarawak": {11: "1996", 12: "2005", 13: "2005", 14: "2015", 15: "2015"},
}

BOUNDARY_FILES = {
    ("Peninsular", "2003"): "boundary_peninsular_2003_parlimen",
    ("Peninsular", "2018"): "boundary_peninsular_2018_parlimen",
    ("Sabah", "2003"): "boundary_sabah_2003_parlimen",
    ("Sabah", "2019"): "boundary_sabah_2019_parlimen",
    ("Sarawak", "2005"): "boundary_sarawak_2005_parlimen",
    ("Sarawak", "2015"): "boundary_sarawak_2015_parlimen",
}

# Only the Peninsular 2003 -> 2018 change has been audited. Thresholds apply to
# the *minimum* of (share of old area kept, share of new area inherited) for the
# same P-code. This is a screening flag only: land area is never used to move votes.
OVERLAP_HIGH = 90.0
OVERLAP_MODERATE = 75.0

# Published results of the existing Peninsular audit (quoted, not recomputed here).
BOUNDARY_AUDIT_FACTS = {
    "old_not_new_km2": 508.011588,
    "new_not_old_km2": 7.620961,
    "cross_state_overlap": "none detected",
    "national_union_reconciliation": "successful",
    "provenance_and_legal_dates": "unverified",
    "sabah_sarawak_audit": "same-code area overlap computed; provenance and dates unverified",
}

# Documented changes to the contest since GE15 that the forecast applies.
# Add a bloc only with a public source. Dissolved blocs are removed from the GE16 contest.
DISSOLVED_SINCE_GE15 = {
    "PSB": {"what": "Parti Sarawak Bersatu dissolved (effective 19 March 2024); members joined PDP (GPS)",
            "source": "https://www.nst.com.my/amp/news/politics/2024/04/1035211/"
                      "wong-announces-psbs-dissolution-appointed-pdp-senior-vice-president",
            "checked_on": "2026-12-10"},
}

ENGINE_VERSION = "0.8.0"

# Changes that matter but are disputed or unsettled: shown to the user, NOT applied to the forecast.
UNSETTLED_CHANGES = [
    {"bloc": "PN", "what": "PAS ended cooperation with BERSATU in June 2026 and says BERSATU has left PN. BERSATU "
                           "disputes this. It stood outside PN in the Melaka state election of November 2026.",
     "source": "https://www.thestar.com.my/news/nation/2026/08/08/"
               "bersatu-to-file-formal-complaint-over-claim-it-has-left-perikatan",
     "checked_on": "2026-12-10"},
]

# Blocs in the federal government formed in November 2022, offered as a preset in the
# government-formation tool. A fact about the last parliament, not a forecast.
GOVERNMENT_2022 = ["PH", "BN", "GPS", "GRS", "WARISAN", "KDM", "PBM"]

# Bloc colours: categorical slots from a CVD-validated palette, assigned by
# conventional association. Lineage-related blocs share a hue family.
BLOC_COLOURS = {
    "BN": "#257de0",
    "PH": "#ec4647",
    "PR": "#ec4647",
    "PN": "#00b894",
    "GS": "#008a17",
    "GPS": "#f47230",
    "GRS": "#6a4ce2",
    "WARISAN": "#ee7fac",
    "IND": "#8c8c8c",
    "PN: PAS and others": "#008a17",
    "PN: BERSATU": "#00b894",
}

# Parties drawn as trend lines (a party keeps its identity, unlike a coalition).
PARTY_COLOURS = {"UMNO": "#257de0", "DAP": "#ec4647", "PAS": "#008a17", "PKR": "#f47230", "BERSATU": "#00b894",
                 "MCA": "#6a4ce2", "AMANAH": "#ee7fac", "PBB": "#8c8c8c"}
OTHER_COLOUR = "#b5b5b5"
UNPROJECTED_COLOUR = "#e0e0e0"


def bloc_colour(bloc: str) -> str:
    return BLOC_COLOURS.get(bloc, OTHER_COLOUR)


RANDOM_SEED = 16
