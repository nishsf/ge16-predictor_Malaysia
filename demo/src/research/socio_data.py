"""Socioeconomic data layer: what each variable is, where it comes from, and when it may be used.

Rules enforced here:
  * Values stay at the geography DOSM published. Nothing is pushed down from state or district to a seat.
  * Every value keeps its reference year. The reference year is not the publication year.
  * For an election, only reference years strictly BEFORE the election year may feed a prediction.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import config as C, loader

EQUAL_AREA = "EPSG:6933"
OFFICIAL = "Published by DOSM for parliamentary seats (exact geographic match)"


def _v(name, label, unit, source_id, column, definition, dimension, limits, level="parliament", method=OFFICIAL):
    return dict(variable=name, label=label, unit=unit, source_id=source_id, column=column, definition=definition,
                dimension=dimension, limitations=limits, level=level, geographic_method=method)


_HIES = "Survey estimate (HIES). No margin of error is published at seat level; small seats are noisier."
_LFS = "Survey estimate (Labour Force Survey), annual. No margin of error is published at seat level."
_POP = "Includes people under voting age and, unless stated, non-citizens."
CATALOGUE = pd.DataFrame([
    _v("income_median", "Median household income", "RM/month, nominal", "dosm_hh_income_parlimen", "income_median",
       "Middle value of gross monthly household income", "Income", _HIES + " Not adjusted for inflation."),
    _v("income_mean", "Mean household income", "RM/month, nominal", "dosm_hh_income_parlimen", "income_mean",
       "Average gross monthly household income", "Income", _HIES + " Not adjusted for inflation."),
    _v("poverty", "Absolute poverty", "% of households", "dosm_hh_poverty_parlimen", "poverty_absolute",
       "Households with income below the Poverty Line Income", "Income", _HIES),
    _v("gini", "Income inequality (Gini)", "0 to 1", "dosm_hh_inequality_parlimen", "gini",
       "Gini coefficient of gross household income", "Income", _HIES),
    _v("expenditure", "Mean household spending", "RM/month, nominal", "dosm_hh_expenditure_parlimen", "expenditure",
       "Average monthly household consumption expenditure", "Living conditions", _HIES),
    _v("unemployment", "Unemployment rate", "% of labour force", "dosm_lfs_parlimen", "u_rate",
       "Unemployed as a share of the labour force", "Employment", _LFS),
    _v("participation", "Labour force participation", "% of working age", "dosm_lfs_parlimen", "p_rate",
       "Labour force as a share of people of working age", "Employment", _LFS),
    _v("population", "Population", "thousand people", "dosm_population_parlimen", "population",
       "Estimated resident population", "Population", _POP),
    _v("noncitizen", "Non-citizen share", "% of population", "dosm_population_parlimen", "population",
       "Non-citizens as a share of residents", "Population", _POP + " Non-citizens cannot vote."),
    _v("density", "Population density", "people per km2", "dosm_population_parlimen", "population",
       "Population divided by the seat's land area", "Urbanisation",
       "Derived here: area measured from the project's boundary files, whose provenance is unverified. Averages a "
       "town and its surrounding countryside together. Not an official urban/rural classification.",
       method="Derived: official seat population over mapped seat area"),
    _v("young_adults", "Adults aged 20 to 29", "% of people aged 20+", "dosm_population_state", "population",
       "People aged 20-29 as a share of those aged 20 and over", "Population",
       "State level only. Includes non-citizens. Later revisions of the estimates are used.", "state",
       "Published by DOSM for states; not assigned to seats"),
    _v("older_adults", "Adults aged 60+", "% of people aged 20+", "dosm_population_state", "population",
       "People aged 60 and over as a share of those aged 20 and over", "Population",
       "State level only. Includes non-citizens. Later revisions of the estimates are used.", "state",
       "Published by DOSM for states; not assigned to seats"),
    _v("school_completion", "Upper-secondary completion", "%", "moe_completion_district", "completion",
       "Pupils completing upper secondary school", "Education",
       "District level only, and measures current pupils, not the education of voters.", "district",
       "Published for districts; not assigned to seats"),
])
SEAT_VARS = CATALOGUE.loc[CATALOGUE["level"] == "parliament", "variable"].tolist()
LABEL = CATALOGUE.set_index("variable")["label"].to_dict()
UNIT = CATALOGUE.set_index("variable")["unit"].to_dict()

# Wanted by the research plan and not available in a usable form.
GAPS = pd.DataFrame([
    ("Ethnic composition", "parliament",
     "DOSM's seat file gives citizen / non-citizen only. Ethnicity exists by district and state.",
     "A major omitted confounder: income, density and ethnicity are strongly related in Malaysia."),
    ("Age of residents", "parliament", "Seat file has no age detail. District and state files do.",
     "Cannot test age effects at seat level."),
    ("Educational attainment", "parliament", "Not in any source the collector lists.",
     "Education of voters is not measured."),
    ("Occupation and industry", "parliament", "Not in the seat files collected.", "Not measured."),
    ("Official urban/rural class", "parliament",
     "GHSL Degree of Urbanisation is listed as a manual source and has not been downloaded.",
     "Density is used as a stand-in."),
    ("Housing and tenure", "parliament", "Census tables are not in the collector.", "Not measured."),
    ("Anything at seat level before 2019", "parliament", "DOSM states earlier HIES samples were too small for seats.",
     "Only GE15 has a pre-election measurement, so a socioeconomic model cannot be tested on an earlier election."),
], columns=["wanted", "level", "why_missing", "consequence"])


def _read(source_id: str) -> pd.DataFrame:
    d = pd.read_parquet(loader._latest_raw(source_id, "*.parquet"))
    d["year"] = pd.to_datetime(d["date"]).dt.year
    if "parlimen" in d:
        d["code"] = d["parlimen"].str.slice(0, 5)
    return d


@loader.cached_frame
def seat_area() -> pd.DataFrame:
    parts = []
    for region in ["Peninsular", "Sabah", "Sarawak"]:
        g = loader.load_boundaries(region, C.DELIMITATION[region][15]).to_crs(EQUAL_AREA)
        parts.append(pd.DataFrame({"code": g["code"], "area_km2": g.geometry.area / 1e6}))
    return pd.concat(parts).groupby("code", as_index=False)["area_km2"].sum()


@loader.cached_frame
def long_table() -> pd.DataFrame:
    """Tidy table: code, variable, year, value. Seat level only."""
    out = []
    seat_rows = CATALOGUE[(CATALOGUE["level"] == "parliament") & (CATALOGUE["source_id"] != "dosm_population_parlimen")]
    for r in seat_rows.itertuples():
        d = _read(r.source_id)
        out.append(d[["code", "year"]].assign(variable=r.variable, value=pd.to_numeric(d[r.column], errors="coerce")))
    p = _read("dosm_population_parlimen")
    # The publisher puts the citizen / non-citizen label in 'ethnicity' for some years and in 'age' for others.
    p = p[p["sex"] == "both"]
    p = p.assign(group=p["ethnicity"].where(p["ethnicity"] != "overall", p["age"]))
    w = p.pivot(index=["code", "year"], columns="group", values="population").reset_index()  # fails on duplicates
    area = seat_area().set_index("code")["area_km2"]
    derived = {"population": w["overall"], "noncitizen": w["noncitizen"] / w["overall"] * 100,
               "density": w["overall"] * 1000 / w["code"].map(area)}
    for name, val in derived.items():
        out.append(w[["code", "year"]].assign(variable=name, value=val.to_numpy(float)))
    d = pd.concat(out, ignore_index=True)
    s = loader.load_seats(15).set_index("code")
    return d.assign(state=d["code"].map(s["state"]), seat=d["code"].map(s["seat"]), region=d["code"].map(s["region"]))


def years(variable: str) -> list[int]:
    d = long_table()
    return sorted(int(y) for y in d.loc[d["variable"] == variable, "year"].unique())


def year_for(variable: str, election_year: int, strict: bool = True) -> int | None:
    """Latest reference year usable for an election: strictly before the election year (prediction), or up to
    and including it (description only)."""
    ok = [y for y in years(variable) if (y < election_year if strict else y <= election_year)]
    return max(ok) if ok else None


def panel(election_year: int = 2022, strict: bool = True) -> tuple[pd.DataFrame, dict]:
    """One row per seat with each variable at its latest usable year, and the year used for each."""
    d, used = long_table(), {}
    base = loader.load_seats(15)[["code", "seat", "state", "region"]].set_index("code")
    for v in SEAT_VARS:
        y = year_for(v, election_year, strict)
        if y is None:
            continue
        used[v] = y
        base[v] = d[(d["variable"] == v) & (d["year"] == y)].set_index("code")["value"]
    return base.reset_index(), used


def temporal_table() -> pd.DataFrame:
    """Which reference year each variable could use at each election, and the gap."""
    rows = []
    for ge in C.ELECTIONS + [16]:
        yr = int(C.ELECTION_DATES[ge][:4]) if ge in C.ELECTION_DATES else None
        for v in SEAT_VARS:
            y = year_for(v, yr) if yr else max(years(v))
            rows.append({"election": f"GE{ge}", "variable": v, "label": LABEL[v], "reference_year": y,
                         "gap_years": yr - y if y and yr else None,
                         "status": "usable" if y else "no pre-election data"})
    return pd.DataFrame(rows).astype({"reference_year": "Int64", "gap_years": "Int64"})


@loader.cached_frame
def state_age() -> pd.DataFrame:
    d = _read("dosm_population_state")
    d = d[(d["sex"] == "both") & (d["ethnicity"] == "overall")]
    w = d.pivot_table(index=["state", "year"], columns="age", values="population", aggfunc="first")
    bands = [f"{a}-{a + 4}" for a in range(20, 70, 5)]
    # The open-ended top group changed over the decades: 70+, later 80+, later 85+.
    top = w["70+"] if "70+" in w else pd.Series(np.nan, index=w.index)
    t80 = w["70-74"] + w["75-79"] + w["80+"]
    t85 = w["70-74"] + w["75-79"] + w["80-84"] + w["85+"]
    top = top.fillna(t85).fillna(t80)
    adult = w[bands].sum(axis=1, min_count=len(bands)) + top
    young = w["20-24"] + w["25-29"]
    old = w["60-64"] + w["65-69"] + top
    return pd.DataFrame({"young_adults": young / adult * 100, "older_adults": old / adult * 100}).dropna().reset_index()


def manifest() -> dict:
    """Latest accepted download record per source."""
    out, f = {}, C.RAW_DIR / "_manifest.jsonl"
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        if line.strip():
            m = json.loads(line)
            if m.get("raw_path"):
                out[m["source_id"]] = m
    return out


def dictionary() -> pd.DataFrame:
    """Full data dictionary with file dates and missingness."""
    man, d, lt = manifest(), CATALOGUE.copy(), long_table()

    def get(key):
        return d["source_id"].map(lambda s: man.get(s, {}).get(key))
    d["publisher"], d["source_url"] = get("publisher"), get("page_url")
    d["file_last_modified"], d["downloaded_at"] = get("last_modified"), get("downloaded_at").str.slice(0, 10)
    d["publication_date"] = "not stated in the source file"
    d["reference_years"] = d["variable"].map(
        lambda v: ", ".join(map(str, years(v))) if v in SEAT_VARS else "see source file")
    d["missing_pct"] = d["variable"].map(lt.groupby("variable")["value"].apply(lambda s: s.isna().mean() * 100))
    d["quality"] = np.where(d["level"] != "parliament", "context only",
                            np.where(d["variable"] == "density", "derived", "official estimate"))
    return d
