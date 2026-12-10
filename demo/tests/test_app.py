"""Headless smoke tests of every Streamlit page (streamlit.testing.AppTest)."""
from __future__ import annotations

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest

DEMO = Path(__file__).resolve().parents[1]
PAGES = sorted((DEMO / "views").glob("*.py"))
TIMEOUT = 240


def _run(path: Path):
    at = AppTest.from_file(str(path), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_entry_point_runs():
    at = _run(DEMO / "app.py")
    assert any("MALAYSIA GE16 PREDICTOR" in t.value for t in at.title)


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_runs(page):
    _run(page)


def test_constituency_selection_changes_seat():
    at = _run(DEMO / "views" / "3_constituency_explorer.py")
    at.selectbox[0].set_value("Sabah").run()
    assert not at.exception
    at.selectbox[1].set_value("P.170 Tuaran").run()
    assert not at.exception
    assert at.selectbox[1].value == "P.170 Tuaran"


def test_scenario_swing_moves_seats():
    at = _run(DEMO / "views" / "6_scenario.py")
    at.slider(key="sw_PH").set_value(10.0).run()
    assert not at.exception
    flipped = [m for m in at.metric if m.label == "Seats changing hands vs baseline"][0]
    assert int(flipped.value) > 0


from demo.src import loader  # noqa: E402

STATES = sorted(loader.load_seats(15)["state"].unique())


@pytest.mark.parametrize("state", STATES)
def test_state_page_every_state(state):
    at = _run(DEMO / "views" / "2_state_analysis.py")
    at.selectbox[0].set_value(state).run()
    assert not at.exception, [e.value for e in at.exception]


def test_government_tool_split_and_empty():
    at = _run(DEMO / "views" / "1_national_overview.py")
    at.toggle[0].set_value(False).run()
    assert not at.exception
    at.multiselect[0].set_value([]).run()
    assert not at.exception


@pytest.mark.parametrize("state", [s for s in STATES if not s.startswith("W.P.")])
def test_dun_page_every_state(state):
    at = _run(DEMO / "views" / "9_dun_explorer.py")
    at.selectbox[0].set_value(state).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("state,seat,ge", [("Sabah", None, "GE15"), ("Sabah", "P.182 Pensiangan", "GE12"), ("Johor", None, "GE13"),
                                           ("W.P. Putrajaya", None, "GE14"), ("Sarawak", None, "GE15")])
def test_polling_page(state, seat, ge):
    at = _run(DEMO / "views" / "10_polling_districts.py")
    at.selectbox[0].set_value(state).run()
    if seat:
        at.selectbox[1].set_value(seat).run()
    at.selectbox[2].set_value(ge).run()
    assert not at.exception, [e.value for e in at.exception]


def test_constituency_link_opens_that_seat():
    at = AppTest.from_file(str(DEMO / "views" / "3_constituency_explorer.py"), default_timeout=TIMEOUT)
    at.query_params["seat"] = "P.192"
    at.run()
    assert not at.exception and at.selectbox[1].value == "P.192 Mas Gading"


def test_constituency_what_if_can_flip_a_seat():
    at = _run(DEMO / "views" / "3_constituency_explorer.py")
    at.slider[1].set_value(20.0).run()
    assert not at.exception
    assert [m for m in at.metric if m.label == "Winner"]


@pytest.mark.parametrize("state", ["W.P. Labuan", "Sabah", "Sarawak"])
def test_constituency_other_regions(state):
    at = _run(DEMO / "views" / "3_constituency_explorer.py")
    at.selectbox[0].set_value(state).run()
    assert not at.exception, [e.value for e in at.exception]


def test_no_folder_called_pages():
    """Streamlit auto-serves a folder named 'pages', so shared links would skip the app's menu and footer."""
    assert not (DEMO / "pages").exists()


@pytest.mark.parametrize("page", [p.name for p in PAGES])
def test_every_page_shows_its_source_footer(page):
    at = AppTest.from_file(str(DEMO / "app.py"), default_timeout=TIMEOUT).run()
    at.switch_page(f"views/{page}").run()
    assert not at.exception
    assert any("input data fingerprint" in c.value for c in at.caption)


# ------------------------------------------------------------------ plain names
import json  # noqa: E402

from demo.src import labels  # noqa: E402

REAL_NAMES_ON_PURPOSE = {"16_data_explorer"}


def _headers(at):
    for d in at.dataframe:
        cfg = json.loads(d.proto.columns or "{}")
        for c in d.value.columns:
            yield (cfg.get(str(c)) or {}).get("label") or str(c)
        if d.value.index.name and not (cfg.get("_index") or {}).get("hidden"):
            yield str(d.value.index.name)


def _tooltip_titles(node):
    """Title of every hover entry in a Vega-Lite chart (the field name if it has no title)."""
    if isinstance(node, dict):
        tip = node.get("tooltip")
        for t in tip if isinstance(tip, list) else [tip] if isinstance(tip, dict) else []:
            if isinstance(t, dict) and "field" in t:
                yield t.get("title") or t["field"]
        for k, v in node.items():
            if k != "datasets":
                yield from _tooltip_titles(v)
    elif isinstance(node, list):
        for v in node:
            yield from _tooltip_titles(v)


def _charts(at):
    for kind in ("arrow_vega_lite_chart", "vega_lite_chart"):
        for c in at.get(kind):
            yield json.loads(c.proto.spec)


@pytest.mark.parametrize("page", [p for p in PAGES if p.stem not in REAL_NAMES_ON_PURPOSE], ids=lambda p: p.stem)
def test_no_code_names_reach_the_reader(page):
    at = _run(page)
    assert not {h for h in _headers(at) if labels.is_raw(h)}
    assert not {t for c in _charts(at) for t in _tooltip_titles(c) if labels.is_raw(t)}


def test_the_chart_check_actually_sees_charts():
    at = _run(DEMO / "views" / "13_ml_centre.py")
    assert len([t for c in _charts(at) for t in _tooltip_titles(c)]) > 10


def test_tables_rename_headers_without_changing_the_data():
    import pandas as pd
    from demo.src import ui

    class Place:
        def dataframe(self, d, **kw):
            self.d, self.kw = d, kw

    p, d = Place(), pd.DataFrame({"pred_share": [1.5], "Already plain": [2], "comparability": ["same_delimitation"]})
    ui.table_on(p, d, column_config={"pred_share": ui.st.column_config.NumberColumn(format="%.1f")})
    assert list(p.d.columns) == list(d.columns) and d["comparability"][0] == "same_delimitation"
    cfg = p.kw["column_config"]
    assert cfg["pred_share"]["label"] == "Forecast share (%)" and cfg["pred_share"]["type_config"]["format"] == "%.1f"
    assert "Already plain" not in cfg and p.d["comparability"][0] == "Unchanged"


def test_model_inputs_have_one_plain_name():
    from demo.src import features
    from demo.src.research import explain
    assert set(features.FEATURES) <= set(labels.VALUES["feature"]) and labels.VALUES["feature"] == explain.PLAIN
