"""Shared Streamlit helpers: cached engine results, colours, map, charts."""
from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from . import blocs, config as C, features as F, labels as L, loader, pipeline

MAIN_BLOCS = ["PH", "PN", "BN", "GPS", "GRS", "WARISAN"]


@st.cache_resource(show_spinner="Running data pipeline, backtests and GE16 forecast on the historical data…")
def _results() -> dict:
    return pipeline.run(write=False, n_sims=4000, verbose=False)


def results() -> dict:
    """Pipeline results. Frames are copy-on-write, so a page cannot alter what other sessions see."""
    return {k: v.copy() if isinstance(v, pd.DataFrame) else v for k, v in _results().items()}


def provenance_footer():
    """Where every number on the page comes from. Shown under each page."""
    m = results()["run_meta"]
    st.divider()
    st.caption(f"Engine {m['engine_version']} · vote model: {m['model_label']} · calculated {m['generated_at'][:16]} UTC "
               f"· input data fingerprint `{m['data_fingerprint']}` · level: parliamentary constituency · results data "
               f"to GE15 (Nov 2022) · experimental forecast, not a prediction of the outcome.")


@st.cache_data(show_spinner=False)
def seat_bloc(ge: int) -> pd.DataFrame:
    return blocs.seat_bloc_results(ge)


@st.cache_data(show_spinner=False)
def lineage(target_ge: int, source_ge: int) -> pd.DataFrame:
    return blocs.lineage_shares(target_ge, source_ge)


@st.cache_data(show_spinner=False)
def history_panel() -> pd.DataFrame:
    return F.historical_seat_panel()


@st.cache_data(show_spinner=False)
def swing_table() -> pd.DataFrame:
    return F.bloc_swing_table()


def hex_to_rgb(h: str, alpha: int = 200) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def colour_scale(blocs_present) -> alt.Scale:
    dom = sorted(set(blocs_present), key=lambda b: (MAIN_BLOCS + ["PR", "GS", "IND"]).index(b)
                 if b in MAIN_BLOCS + ["PR", "GS", "IND"] else 99)
    return alt.Scale(domain=dom, range=[C.bloc_colour(b) for b in dom])


def fold_minor(series: pd.Series, weight: pd.Series, keep: int = 7) -> pd.Series:
    """Fold all but the `keep` blocs with the largest total `weight` (seats, votes) into 'Others'."""
    top = weight.groupby(series).sum().nlargest(keep).index
    return series.where(series.isin(top), "Others")


def page_header(title: str, caption: str | None = None):
    st.title(title)
    if caption:
        st.caption(caption)


def experimental_notice():
    st.info(
        "**Experimental forecast.** The GE16 forecast assumes each seat is contested by the same blocs, with the "
        "same composition, as at GE15 (except parties since dissolved), on GE15 boundaries. It uses historical results only: no polls, by-elections "
        "or state elections. Pacts or coalition changes before GE16 are not modelled. Treat it as a "
        "baseline for comparison, not a prediction of the outcome.", icon="⚠️")


# ----------------------------------------------------------------------------- map
@st.cache_data(show_spinner="Loading constituency boundaries…")
def boundaries_geojson(ge: int, tolerance: float = 0.004) -> dict:
    """GeoJSON of the boundary vintage in force at election `ge` (GE16 -> GE15 vintage)."""
    import geopandas as gpd

    g = 15 if ge >= 16 else ge
    parts = []
    for region in ["Peninsular", "Sabah", "Sarawak"]:
        vintage = C.DELIMITATION[region][g]
        gdf = loader.load_boundaries(region, vintage)[["code", "parlimen", "state", "geometry"]]
        gdf["vintage"] = f"{region} {vintage}"
        parts.append(gdf)
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
    gdf["geometry"] = gdf.geometry.simplify(tolerance, preserve_topology=True)
    return json.loads(gdf.to_json())


def choropleth(ge: int, values: pd.DataFrame, colour_col: str = "colour", tooltip_cols: tuple = (),
               state: str | None = None, height: int = 520):
    """values: DataFrame indexed by code with a hex colour column and tooltip columns."""
    import pydeck as pdk

    gj = boundaries_geojson(ge)  # st.cache_data already returns a private copy
    lats, lons = [], []
    for f in gj["features"]:
        code = f["properties"]["code"]
        row = values.loc[code] if code in values.index else None
        f["properties"]["fill"] = hex_to_rgb(row[colour_col] if row is not None else C.UNPROJECTED_COLOUR)
        for c in tooltip_cols:
            v = row[c] if row is not None and c in row.index else "n/a"
            f["properties"][c] = (f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v))
        if state and f["properties"]["state"] == state:
            geom = f["geometry"]
            coords = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            for poly in coords:
                arr = np.asarray(poly[0])
                lons.extend(arr[:, 0]); lats.extend(arr[:, 1])
    if state and lats:
        lat, lon = (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2
        span = max(max(lats) - min(lats), max(lons) - min(lons))
        zoom = float(np.clip(8.5 - np.log2(max(span, 0.05) * 4), 5, 11))
    else:
        lat, lon, zoom = 4.2, 109.0, 4.6
    if state:
        gj["features"] = [f for f in gj["features"] if f["properties"]["state"] == state]
    layer = pdk.Layer("GeoJsonLayer", gj, pickable=True, stroked=True, filled=True, get_fill_color="properties.fill",
                      get_line_color=[255, 255, 255, 220], line_width_min_pixels=0.6, auto_highlight=True)
    tip = "<b>{parlimen}</b><br/>" + "<br/>".join(f"{L.label(c)}: {{{c}}}" for c in tooltip_cols) + \
          "<br/><span style='opacity:.7'>boundaries: {vintage}</span>"
    deck = pdk.Deck(layers=[layer], initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    tooltip={"html": tip}, map_style=None)
    st.pydeck_chart(deck, height=height)


@st.cache_data(show_spinner="Loading local boundaries…", max_entries=40)
def local_geojson(level: str, region: str, vintage: str, state: str, code: str | None = None) -> dict | None:
    """DUN or polling-district shapes for one state (or one parliamentary seat)."""
    gdf = loader.load_area_boundaries(level, region, vintage)
    if gdf is None:
        return None
    gdf = gdf[gdf["state"] == state]
    if code:
        gdf = gdf[gdf["code"] == code]
    if gdf.empty:
        return None
    key = {"dun": "code_dun", "dm": "code_dm"}[level]
    gdf = gdf.dissolve(by=key, as_index=False)  # some areas are stored in several pieces
    gdf["geometry"] = gdf.geometry.simplify(0.0005 if code else 0.002, preserve_topology=True)
    gdf["key"] = gdf[key]
    gdf["name"] = gdf[level]
    return json.loads(gdf[["key", "name", "geometry"]].to_json())


def local_map(gj: dict, values: pd.DataFrame, tooltip: dict, height: int = 460):
    """values: indexed by area key, with a 'colour' column. tooltip: {column: label}."""
    import pydeck as pdk

    lons, lats = [], []
    for f in gj["features"]:
        p = f["properties"]
        row = values.loc[p["key"]] if p["key"] in values.index else None
        p["fill"] = hex_to_rgb(row["colour"] if row is not None else C.UNPROJECTED_COLOUR)
        for c in tooltip:
            v = row[c] if row is not None else "no data"
            p[c] = f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v)
        geom = f["geometry"]
        for poly in (geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]):
            arr = np.asarray(poly[0])
            lons.extend(arr[:, 0]); lats.extend(arr[:, 1])
    span = max(max(lats) - min(lats), max(lons) - min(lons), 0.02)
    view = pdk.ViewState(latitude=(min(lats) + max(lats)) / 2, longitude=(min(lons) + max(lons)) / 2,
                         zoom=float(np.clip(8.1 - np.log2(span), 5, 13)))
    layer = pdk.Layer("GeoJsonLayer", gj, pickable=True, stroked=True, filled=True, get_fill_color="properties.fill",
                      get_line_color=[255, 255, 255, 220], line_width_min_pixels=0.6, auto_highlight=True)
    tip = "<b>{name}</b><br/>" + "<br/>".join(f"{label}: {{{c}}}" for c, label in tooltip.items())
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip={"html": tip}, map_style=None), height=height)


def legend(blocs_present):
    items = " ".join(
        f"<span style='display:inline-flex;align-items:center;margin-right:14px'>"
        f"<span style='width:12px;height:12px;border-radius:3px;background:{C.bloc_colour(b)};margin-right:5px'></span>{b}</span>"
        for b in blocs_present)
    st.markdown(f"<div style='font-size:0.85rem'>{items}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- charts
def seat_bar(df: pd.DataFrame, x: str, y: str, colour: str, column: str | None = None, title: str = ""):
    base = alt.Chart(df)
    enc = dict(x=alt.X(f"{x}:Q", title="Seats"), y=alt.Y(f"{y}:N", sort="-x", title=None),
               color=alt.Color(f"{colour}:N", scale=colour_scale(df[colour]), legend=alt.Legend(title="Bloc")),
               tooltip=list(df.columns))
    ch = base.mark_bar(cornerRadiusEnd=4, height=14).encode(**enc)
    text = base.mark_text(align="left", dx=4, color="#555").encode(x=f"{x}:Q", y=alt.Y(f"{y}:N", sort="-x"),
                                                                  text=f"{x}:Q")
    out = ch + text
    if column:
        out = out.facet(column=alt.Column(f"{column}:N", title=None))
    return out.properties(title=title) if title else out


def unsettled_notice():
    """Coalition changes since GE15 that are public but disputed, with sources."""
    for u in C.UNSETTLED_CHANGES:
        c = blocs.candidates_with_bloc(15)
        won = c[(c["candidate_rank"] == 1) & (c["bloc"] == u["bloc"])]["party"].value_counts()
        st.warning(f"**{u['bloc']} may not contest GE16 as one bloc.** {u['what']} {u['bloc']}'s {won.sum()} GE15 seats "
                   f"were won by {' and '.join(f'{p} ({n})' for p, n in won.items())}. The forecast keeps "
                   f"{u['bloc']} as it stood at GE15. [Source]({u['source']})", icon="⚠️")


def party_lines(df: pd.DataFrame, y: str, title: str, height: int = 300):
    """One line per party across GE12-GE15."""
    d = df[df["party"].isin(C.PARTY_COLOURS)].assign(election=lambda x: "GE" + x["ge"].astype(str))
    present = [p for p in C.PARTY_COLOURS if p in set(d["party"])]
    scale = alt.Scale(domain=present, range=[C.PARTY_COLOURS[p] for p in present])
    return alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("election:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{y}:Q", title=title),
        color=alt.Color("party:N", scale=scale, title="Party"),
        tooltip=["party", "election", alt.Tooltip("share_pct:Q", title="Vote share %", format=".1f"),
                 alt.Tooltip("votes:Q", format=","), "seats", "candidates"]).properties(height=height)


def stacked(df: pd.DataFrame, x: str, title: str, height: int = 190, y: str = "election", keep: int = 8):
    """Stacked bars of seats or votes by bloc, smaller blocs folded into Others."""
    d = df.copy()
    order = [str(v) for v in d[y].drop_duplicates()]
    d["bloc"] = fold_minor(d["bloc"], d[x], keep=keep)
    d = d.groupby([y, "bloc"], as_index=False)[x].sum()
    d = d[d[x] > 0]
    return alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(f"{x}:Q", title=title, stack="zero"),
        y=alt.Y(f"{y}:N", title=None, sort=order, axis=alt.Axis(labelLimit=240)),
        color=alt.Color("bloc:N", scale=colour_scale(d["bloc"]), title="Bloc"),
        order=alt.Order(f"{x}:Q", sort="descending"),
        tooltip=[y, "bloc", alt.Tooltip(f"{x}:Q", format=",.1f")]).properties(height=height)


def rule_majority():
    return alt.Chart(pd.DataFrame({"x": [C.MAJORITY]})).mark_rule(strokeDash=[4, 3], color="#666").encode(x="x:Q")


# ----------------------------------------------------------------------------- research results (written offline)
BLUE, GREY = "#257de0", "#8c8c8c"


def research_dir():
    return C.OUTPUT_DIR / "research"


@st.cache_data(show_spinner=False)
def _research_file(path: str, modified: float) -> pd.DataFrame:  # `modified` makes a new run replace the cached copy
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def research(name: str) -> pd.DataFrame:
    """A table written by the research pipeline. Stops the page with instructions if it has not been run."""
    for ext in ("csv", "parquet"):
        f = research_dir() / f"{name}.{ext}"
        if f.exists():
            return _research_file(str(f), f.stat().st_mtime)
    st.warning("This page needs the research results, which have not been produced yet. Run "
               "`python -m demo.src.research.run` from the ge16-predictor folder, then reload.", icon="⏳")
    st.stop()


def research_run() -> dict:
    f = research_dir() / "run.json"
    if not f.exists():
        research("run")  # shows the instructions and stops
    return json.loads(f.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, ttl=300)
def _versions() -> tuple[str, str]:
    from .research import experiments as E
    return E.data_version(), E.code_version()


def research_notice() -> dict:
    """One line saying which run the page shows, and a warning if the data or the code has changed since."""
    r = research_run()
    data, code = _versions()
    st.caption(f"Research run {r['run_id']} · data `{r['data_version']}` · code `{r['code_version']}`")
    if data != r["data_version"]:
        st.warning("The input data has changed since this run. Results below may be out of date: rerun the research pipeline.")
    elif code != r["code_version"]:
        st.caption("The program code has changed since this run. Rerun the research pipeline to refresh these results.")
    return r


def download(df: pd.DataFrame, name: str, label: str = "Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"), f"{name}.csv", "text/csv", key=f"dl_{name}")


def shade(values: pd.Series, low: str = "#dbe9fb", high: str = "#0b3a75") -> pd.Series:
    """Single-hue light-to-dark hex colour by rank, so a few extreme seats do not wash out the rest."""
    a, b = (np.array(hex_to_rgb(h)[:3]) for h in (low, high))
    q = values.rank(pct=True)
    return q.map(lambda x: C.UNPROJECTED_COLOUR if pd.isna(x) else "#%02x%02x%02x" % tuple(int(v) for v in a + (b - a) * x))


def labels_for(codes) -> dict:
    s = loader.load_seats(15).set_index("code")["seat"]
    return {c: s.get(c, c) for c in codes}


# ----------------------------------------------------------------------------- readable tables and charts
def table_on(place, data, column_config: dict | None = None, **kw):
    """st.dataframe with plain column names. The data keeps its own names; only the headers shown are changed."""
    d = pd.DataFrame(data).copy()
    for col, names in L.VALUES.items():
        if col in d:
            d[col] = d[col].map(lambda x: names.get(x, x))
        if d.index.name == col:
            d.index = d.index.map(lambda x: names.get(x, x)).rename(col)
    cfg = dict(column_config or {})
    for col in d.columns:
        text, tip = L.label(col), L.HELP.get(col)
        old = cfg.get(col)
        if old is None and (text != str(col) or tip):
            cfg[col] = st.column_config.Column(text, help=tip)
        elif isinstance(old, dict) and old.get("label") is None:
            cfg[col] = {**old, "label": text, "help": old.get("help") or tip}
    if d.index.name and not kw.get("hide_index"):
        d.index = d.index.rename(L.label(d.index.name))
    d.columns.name = None
    return place.dataframe(d, column_config=cfg or None, **kw)


def table(data, **kw):
    return table_on(st, data, **kw)


def _tooltip(t):
    """An Altair tooltip with a plain title, unless it already has one."""
    undefined = alt.Undefined
    if isinstance(t, str):
        t = alt.Tooltip(t)
    if not isinstance(t, alt.Tooltip) or t["title"] is not undefined:
        return t
    short = t["shorthand"]
    if short is undefined or "(" in str(short):
        return t
    out = t.copy()
    out["title"] = L.label(str(short).rsplit(":", 1)[0])
    return out


def _name_tooltips(ch):
    for part in ("layer", "hconcat", "vconcat", "concat"):
        for x in getattr(ch, part, None) if isinstance(getattr(ch, part, None), list) else []:
            _name_tooltips(x)
    if isinstance(getattr(ch, "spec", None), alt.TopLevelMixin):
        _name_tooltips(ch.spec)
    enc = getattr(ch, "encoding", None)
    if enc is not None and enc is not alt.Undefined:
        tip = enc["tooltip"] if "tooltip" in enc._kwds else alt.Undefined
        if tip is not alt.Undefined:
            enc["tooltip"] = [_tooltip(t) for t in tip] if isinstance(tip, list) else _tooltip(tip)


def chart_on(place, ch, **kw):
    """st.altair_chart with plain names in the pop-up shown on hover."""
    ch = ch.copy(deep=True)
    _name_tooltips(ch)
    return place.altair_chart(ch, **kw)


def chart(ch, **kw):
    return chart_on(st, ch, **kw)
