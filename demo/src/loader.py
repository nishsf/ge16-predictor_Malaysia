"""Historical data loader (read-only).

Loads the validated processed tables for GE12-GE15 and the raw saluran
statistics, adds standard identifiers, and never modifies the source files.
Original columns are preserved; added columns are listed in STANDARD_COLUMNS.
"""
from __future__ import annotations

from functools import lru_cache, wraps

import pandas as pd

from . import config as C

def cached_frame(fn):
    """Cache a DataFrame-returning function but hand each caller its own copy-on-write view.

    A bare lru_cache returns the SAME frame to every caller, so one caller adding
    or changing a column would silently corrupt every later calculation.
    """
    cached = lru_cache(maxsize=None)(fn)

    @wraps(fn)
    def wrapper(*args, **kwargs):
        return cached(*args, **kwargs).copy()

    wrapper.cache_clear = cached.cache_clear
    return wrapper


STANDARD_COLUMNS = ["ge", "code", "seat_name", "region"]


def _standardise(df: pd.DataFrame, ge: int) -> pd.DataFrame:
    df = df.copy()
    df["ge"] = ge
    df["code"] = df["seat"].str.slice(0, 5)  # "P.140 Segamat" -> "P.140"
    df["seat_name"] = df["seat"].str.slice(6)
    df["region"] = df["state"].map(C.region_of)
    return df


def _latest_raw(source_id: str, pattern: str):
    files = sorted((C.RAW_DIR / source_id).glob(f"*/{pattern}"))
    if not files:
        raise FileNotFoundError(f"No raw file for {source_id} ({pattern}) under {C.RAW_DIR}")
    return files[-1]  # folders are UTC timestamps, so the last one is the newest accepted copy


def _history_tables(ge: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Candidate and seat tables of a training-only election, built from the headline file."""
    b = load_headline_ballots()
    if b.empty:
        raise FileNotFoundError(f"GE{ge} needs data/raw/meco_headline_ballots (run data_collector.py)")
    c = _standardise(b[b["election"] == f"GE-{ge}"], ge)
    c = c[~c["region"].isin(C.HISTORY_EXCLUDED_REGIONS.get(ge, []))]
    c = c.rename(columns={"votes": "total_votes", "rank": "candidate_rank", "name_on_ballot": "candidate_name"})
    c["zero_vote_record"] = c["total_votes"] == 0
    s = c.groupby(["ge", "state", "region", "code", "seat", "seat_name"], as_index=False).agg(
        total_valid_votes=("total_votes", "sum"), candidate_count=("candidate_uid", "size"))
    s["has_vote_data"] = s["total_valid_votes"] > 0
    return c.reset_index(drop=True), s


@cached_frame
def load_candidates(ge: int) -> pd.DataFrame:
    if ge in C.HISTORY_ELECTIONS:
        return _history_tables(ge)[0]
    path = C.HIST_DIR / f"ge{ge}" / f"ge{ge}_parliament_candidates.csv"
    df = _standardise(pd.read_csv(path), ge)
    df["zero_vote_record"] = df["total_votes"] == 0  # preserved, flagged, never dropped
    return df


@cached_frame
def load_seats(ge: int) -> pd.DataFrame:
    if ge in C.HISTORY_ELECTIONS:
        return _history_tables(ge)[1]
    path = C.HIST_DIR / f"ge{ge}" / f"ge{ge}_parliament_seats.csv"
    df = _standardise(pd.read_csv(path), ge)
    # A seat with no counted votes (walkover at nomination) has no vote-share information.
    df["has_vote_data"] = df["total_valid_votes"] > 0
    return df


@cached_frame
def load_saluran_stats(ge: int) -> pd.DataFrame:
    path = _latest_raw(f"saluran_stats_ge{ge}", f"ge{ge}_stats.parquet")
    df = pd.read_parquet(path)
    df["date"] = df["date"].astype(str)
    df = _standardise(df, ge)
    # Postal streams ("Undi Pos", dm .../UP) carry voters_total = 0: they have no
    # registered-voter denominator and are not turnout observations.
    df["is_postal"] = df["dm"].str.contains("/UP", regex=False) | (df["pm"] == "Undi Pos")
    df["is_early"] = df["dm"].str.contains("Undi Awal", regex=False)
    return df


def all_candidates() -> pd.DataFrame:
    return pd.concat([load_candidates(g) for g in C.ELECTIONS], ignore_index=True)


def all_seats() -> pd.DataFrame:
    return pd.concat([load_seats(g) for g in C.ELECTIONS], ignore_index=True)


@cached_frame
def seat_turnout() -> pd.DataFrame:
    """Seat-level turnout from saluran statistics.

    Definition (valid across GE12-GE15): in-person turnout =
    ballots issued / registered voters, summed over ordinary and early-voting
    streams only. Postal streams are reported separately because they have no
    denominator. Seats with no votes cast (walkovers) get turnout = NaN.
    """
    rows = []
    for g in C.ELECTIONS:
        st = load_saluran_stats(g)
        key = ["ge", "state", "code", "seat", "region"]
        inperson = st[~st["is_postal"]].groupby(key)[["ballots_issued", "voters_total", "votes_valid", "votes_rejected"]].sum()
        postal = st[st["is_postal"]].groupby(key).agg(
            postal_ballots_issued=("ballots_issued", "sum"),
            postal_votes_valid=("votes_valid", "sum"),
            postal_streams=("ballots_issued", "size"),
            postal_zero_voters_total=("voters_total", lambda s: int((s == 0).sum())),
        )
        df = inperson.join(postal, how="left").reset_index()
        df = df.rename(columns={"voters_total": "electorate_inperson", "ballots_issued": "ballots_inperson",
                                "votes_valid": "valid_inperson", "votes_rejected": "rejected_inperson"})
        valid = (df["electorate_inperson"] > 0) & (df["ballots_inperson"] > 0)
        df["turnout_inperson"] = (df["ballots_inperson"] / df["electorate_inperson"]).where(valid) * 100
        df["turnout_valid"] = valid
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


@cached_frame
def load_spr_winners() -> pd.DataFrame:
    """SPR open-data winner table (manual download, provenance in SOURCES.csv)."""
    if not C.SPR_RESULTS_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(C.SPR_RESULTS_FILE)
    df = df.rename(columns={"TAHUN": "year", "KAWASAN": "kawasan", "NEGERI": "negeri", "CALON MENANG": "winner",
                            "PARTI": "spr_party", "UNDI": "spr_votes", "MAJORITI": "spr_majority"})
    df["ge"] = df["year"].map(C.SPR_YEAR_TO_GE)
    df["code"] = df["kawasan"].str.slice(0, 5)
    return df.dropna(subset=["ge"]).astype({"ge": int})


@cached_frame
def load_cross_validation_summary() -> pd.DataFrame:
    path = C.XVAL_DIR / "historical_cross_validation_summary.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@cached_frame
def load_boundary_overlap() -> pd.DataFrame:
    return pd.read_csv(C.BOUNDARY_AUDIT_DIR / "peninsular_2003_to_2018_overlap.csv")


@cached_frame
def load_boundary_audit_table(name: str) -> pd.DataFrame:
    path = C.BOUNDARY_AUDIT_DIR / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_boundaries(region: str, vintage: str):
    """GeoDataFrame for one region and boundary vintage (raw file, read-only)."""
    import geopandas as gpd

    src = C.BOUNDARY_FILES[(region, vintage)]
    path = _latest_raw(src, "*.parquet")
    gdf = gpd.read_parquet(path).to_crs(4326)
    gdf["code"] = gdf["code_parlimen"]
    return gdf


# ----------------------------------------------------------------------------- headline files (federal + state)
@cached_frame
def load_headline_ballots() -> pd.DataFrame:
    """Every candidate in every federal, state and by-election (ElectionData.MY). Empty if not collected.
    Personal attributes in the file (sex, ethnicity, age) are deliberately not loaded."""
    try:
        path = _latest_raw("meco_headline_ballots", "*.parquet")
    except FileNotFoundError:
        return pd.DataFrame()
    df = pd.read_parquet(path, columns=["date", "election", "state", "seat", "candidate_uid", "name_on_ballot",
                                        "party_on_ballot", "party_uid", "party", "coalition", "votes", "rank", "result"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@cached_frame
def load_headline_stats() -> pd.DataFrame:
    """Seat summary (roll, ballots, rejected votes) for the same elections. Empty if not collected."""
    try:
        df = pd.read_parquet(_latest_raw("meco_headline_stats", "*.parquet"))
    except FileNotFoundError:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    return df


@cached_frame
def seat_total_turnout() -> pd.DataFrame:
    """Turnout on ALL ballots (ordinary, early and postal) over the seat's full electoral roll.

    Valid although postal streams have voters_total = 0 in the channel files: postal
    voters are counted in the roll of the seat's ordinary streams, so the seat roll is
    complete. (The postal streams themselves are still never used as observations.)
    """
    s = load_headline_stats()
    if s.empty:
        return s
    s = s[s["election"].isin([f"GE-{g}" for g in C.LAG_ELECTIONS])].copy()
    s["ge"] = s["election"].str.slice(3).astype(int)
    s["code"] = s["seat"].str.slice(0, 5)
    ok = (s["ballots_issued"] > 0) & (s["voters_total"] > 0) & (s["votes_valid"] > 0)
    s["roll"] = s["voters_total"].where(ok)
    s["ballots"] = s["ballots_issued"].where(ok)
    s["turnout_total"] = s["ballots"] / s["roll"] * 100
    return s[["ge", "state", "code", "seat", "roll", "ballots", "turnout_total", "votes_rejected", "votes_valid"]]


def load_area_boundaries(level: str, region: str, vintage: str):
    """DUN or polling-district boundaries ('dun' / 'dm'). None if that vintage has not been collected."""
    import geopandas as gpd

    try:
        path = _latest_raw(f"boundary_{region.lower()}_{vintage}_{level}", "*.parquet")
    except FileNotFoundError:
        return None
    gdf = gpd.read_parquet(path).to_crs(4326)
    gdf["code"] = gdf["code_parlimen"]
    return gdf
