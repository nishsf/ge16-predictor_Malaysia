"""Boundary sources: each must resolve to exactly one GeoParquet URL (config.yaml 0.2.1).

The expected file names come from tests/fixtures/boundary_catalogue_links.json, read from every
electiondata.my catalogue page on 2026-12-08. Offline. Run: python -m pytest -q tests/test_boundary_links.py
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data_collector as dc  # noqa: E402

CFG = dc.load_config(ROOT / "config.yaml")
FIX = json.loads((ROOT / "tests" / "fixtures" / "boundary_catalogue_links.json").read_text())
EXPECTED = FIX["sources"]
FORMATS = FIX["formats_listed_on_every_page"]
BOUNDARY = {s["id"]: s for s in CFG["sources"] if s["category"] == "boundaries" and s["method"] == "resolve_page"}
OLD_PATTERN = r"https://lake\.electiondata\.my/maps/[^\"'\s<>\\]+\.parquet"   # 0.2.0 pattern
LAKE = "https://lake.electiondata.my/maps"


def _links(sid):
    e = EXPECTED[sid]
    return [f"{LAKE}/{e['folder']}/{e['stem']}.{fmt}" for fmt in FORMATS]


def _neighbours(sid):
    """Links a page might also carry: the other boundary datasets of the catalogue."""
    return [u for other in EXPECTED if other != sid for u in _links(other)]


def _pages(sid):
    """The same download list written the ways a Next.js page can carry it."""
    links = _links(sid)
    href = "".join(f'<a href="{u}" download>{u.rsplit(".", 1)[1]}</a>' for u in links)
    entity_json = "<div data-x='{" + ",".join(f"&quot;{u.rsplit('.', 1)[1]}&quot;:&quot;{u}&quot;" for u in links) + "}'></div>"
    rsc = 'self.__next_f.push([1,"' + ",".join(f'\\"{u}\\"' for u in links) + '"])'
    slashes = 'self.__next_f.push([1,"' + ",".join(u.replace("/", "\\u002F") for u in links) + '"])'
    commas = "<p>" + ",".join(links) + "</p>"
    nbr = "".join(f'<a href="{u}">x</a>' for u in _neighbours(sid))
    return {"href": href, "href+entity_json": href + entity_json, "rsc_escaped": rsc, "u002F": slashes,
            "comma_list": commas, "all+neighbour_pages": href + entity_json + rsc + commas + nbr}


def _resolve(sid, html):
    r = BOUNDARY[sid]["resolve"]
    return dc.choose_link(dc.extract_links(html, r["link_pattern"]), r["match_tokens"])


def test_fixture_covers_every_boundary_resolve_source():
    assert len(BOUNDARY) == 40
    assert set(BOUNDARY) == set(EXPECTED)
    for sid, s in BOUNDARY.items():
        assert s["page_url"] == EXPECTED[sid]["page_url"]


@pytest.mark.parametrize("sid", sorted(EXPECTED))
def test_each_boundary_source_resolves_to_its_one_geoparquet(sid):
    want = EXPECTED[sid]["parquet_url"]
    for name, html in _pages(sid).items():
        chosen, why = _resolve(sid, html)
        assert chosen == want, f"{sid} [{name}]: {why}"
        assert chosen.endswith(".parquet") and dc.link_filename(chosen) == EXPECTED[sid]["stem"] + ".parquet"


def test_old_pattern_reproduces_the_reported_ambiguity():
    """0.2.0 pattern: an entity-encoded JSON blob next to the href list yields a second 'link'
    that starts at the .geojson URL and runs on to the .parquet one."""
    sid = "boundary_sarawak_2015_dm"
    html = _pages(sid)["href+entity_json"]
    links = dc.extract_links(html, OLD_PATTERN)
    chosen, why = dc.choose_link(links, ["sarawak", "2015", "dm"])
    assert chosen is None and why.startswith("ambiguous")
    assert any(".geojson" in u for u in links)
    # and with the 0.2.1 pattern only the clean GeoParquet URL is extracted
    new = dc.extract_links(html, BOUNDARY[sid]["resolve"]["link_pattern"])
    assert new == [EXPECTED[sid]["parquet_url"]]


@pytest.mark.parametrize("sid", sorted(EXPECTED))
def test_non_parquet_formats_never_match(sid):
    links = [u for u in _links(sid) if not u.endswith(".parquet")]
    html = "".join(f'<a href="{u}">x</a>' for u in links)
    chosen, why = _resolve(sid, html)
    assert chosen is None and "no download link" in why


def test_ambiguity_is_still_rejected():
    sid = "boundary_sarawak_2015_dm"
    base = f"{LAKE}/subdivisions/sarawak_2015_dm"
    for extra in ("_lookup", "_v2", "_p1"):
        html = f'<a href="{base}.parquet">a</a><a href="{base}{extra}.parquet">b</a>'
        chosen, why = _resolve(sid, html)
        assert chosen is None and why.startswith("ambiguous: 2 links"), extra


def test_p1_sources_do_not_pick_an_unsuffixed_or_other_partition_file():
    sid = "boundary_sarawak_2026_dm"
    assert "p1" in BOUNDARY[sid]["resolve"]["match_tokens"]
    only_final = f'<a href="{LAKE}/subdivisions/sarawak_2026_dm.parquet">x</a>'
    assert _resolve(sid, only_final)[0] is None                      # not silently swapped for a final map
    p2 = f'<a href="{LAKE}/subdivisions/sarawak_2026_dm_p2.parquet">x</a>'
    assert _resolve(sid, p2)[0] is None                              # nor for a later display
    both = (f'<a href="{LAKE}/subdivisions/sarawak_2026_dm_p1.parquet">x</a>'
            f'<a href="{LAKE}/subdivisions/sarawak_2026_dm_p1_lookup.parquet">y</a>')
    assert _resolve(sid, both)[0] is None                            # still ambiguous


def test_wrong_folder_or_host_is_not_accepted():
    sid = "boundary_peninsular_1958_dun"
    wrong = ['<a href="https://lake.electiondata.my/maps/subdivisions/peninsular_1958_dun.parquet">x</a>',
             '<a href="https://evil.example/maps/delimitations/peninsular_1958_dun.parquet">x</a>',
             '<a href="https://lake.electiondata.my/maps/delimitations/peninsular_1958_dun.parquet.sha256">x</a>']
    for html in wrong:
        assert _resolve(sid, html)[0] is None, html


def test_dun_and_parlimen_of_same_year_do_not_collide():
    html = "".join(f'<a href="{u}">x</a>' for u in _links("boundary_sabah_2019_parlimen") + _links("boundary_sabah_2019_dun")
                   + _links("boundary_sabah_2019_dm"))
    for sid in ("boundary_sabah_2019_parlimen", "boundary_sabah_2019_dun", "boundary_sabah_2019_dm"):
        assert _resolve(sid, html)[0] == EXPECTED[sid]["parquet_url"]
