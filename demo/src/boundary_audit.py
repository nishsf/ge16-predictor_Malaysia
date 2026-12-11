"""Same-code area-overlap audit for the Sabah and Sarawak redelineations.

Extends the existing Peninsular 2003->2018 audit with the same method, so every seat in the project
gets a comparability class from evidence. Overlap is a SCREENING measure of how much of a seat's land
stayed in the seat with the same P-code. It is never used to move votes: land area is not where voters are.

    python -m demo.src.boundary_audit     # writes demo/reference/boundary_overlap_borneo.csv
"""
from __future__ import annotations

import pandas as pd

from . import config as C, loader

OUT = C.REFERENCE_DIR / "boundary_overlap_borneo.csv"
CHANGES = [("Sabah", "2003", "2019"), ("Sarawak", "2005", "2015")]
EQUAL_AREA = "EPSG:6933"


def overlap(region: str, old: str, new: str, keep_geom_type: bool = True) -> pd.DataFrame:
    import geopandas as gpd

    def load(v):
        g = loader.load_boundaries(region, v)[["code", "parlimen", "geometry"]].to_crs(EQUAL_AREA)
        g["geometry"] = g.geometry.make_valid()
        return g.dissolve("code", as_index=False) if g["code"].duplicated().any() else g

    a, b = load(old), load(new)
    area_a, area_b = (g.set_index("code").geometry.area / 1e6 for g in (a, b))
    x = gpd.overlay(a.rename(columns={"code": "old_code", "parlimen": "old_name"}),
                    b.rename(columns={"code": "new_code", "parlimen": "new_name"}), how="intersection",
                    keep_geom_type=keep_geom_type)
    x["overlap_km2"] = x.geometry.area / 1e6
    x["old_area_km2"], x["new_area_km2"] = x["old_code"].map(area_a), x["new_code"].map(area_b)
    x["pct_of_old_area"] = x["overlap_km2"] / x["old_area_km2"] * 100
    x["pct_of_new_area"] = x["overlap_km2"] / x["new_area_km2"] * 100
    x.insert(0, "region", region)
    x.insert(1, "change", f"{old}->{new}")
    return pd.DataFrame(x.drop(columns="geometry"))


def run() -> pd.DataFrame:
    d = pd.concat([overlap(*c) for c in CHANGES], ignore_index=True)
    d = d[d["overlap_km2"] > 0.01].drop(columns=["old_area_km2", "new_area_km2"]).sort_values(["region", "old_code", "new_code"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(OUT, index=False)
    return d


if __name__ == "__main__":
    t = run()
    s = t[t["old_code"] == t["new_code"]].copy()
    s["min_overlap_pct"] = s[["pct_of_old_area", "pct_of_new_area"]].min(axis=1)
    print(s[["region", "old_code", "old_name", "new_name", "min_overlap_pct"]].sort_values("min_overlap_pct").to_string(index=False))
