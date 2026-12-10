"""Tests for the 0.2.0 patch (review findings 1-7). Offline. Run: python -m pytest -q"""
import datetime as dt
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_collector as dc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLOCK = ["voter_roll", "voter-roll", "/voter_rolls/"]


def _collector(tmp_path, sources=None, **settings):
    cfg = {"settings": {"blocked_url_patterns": BLOCK, "min_seconds_between_requests_per_host": 0, **settings},
           "sources": sources or [{"id": "spr_results_official"}, {"id": "spr_voter_statistics"}]}
    return dc.Collector(cfg, tmp_path, "run-test")


def _write_sources(tmp_path, *lines, header=",".join(dc.SOURCES_CSV_COLUMNS)):
    (tmp_path / "manual_inbox").mkdir(parents=True, exist_ok=True)
    (tmp_path / "manual_inbox" / "SOURCES.csv").write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")


def _drop(tmp_path, sid, name, text="state,voters\nPerlis,100\n"):
    inbox = tmp_path / "manual_inbox" / sid
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / name).write_text(text)
    return inbox / name


def _manifest(tmp_path):
    p = tmp_path / "raw" / "_manifest.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


# ---------------------------------------------------------------- 1. manual provenance

def test_manual_provenance_recorded_in_manifest_and_meta_json(tmp_path):
    c = _collector(tmp_path)
    _write_sources(tmp_path, "spr_results_official,pru15.xlsx,https://opendata.spr.gov.my/katalog?bahagian=pru,"
                             "2026-12-05,PRU15 results; downloaded in Chrome")
    _drop(tmp_path, "spr_results_official", "pru15.xlsx", "x")
    r = c.register_manual({"id": "spr_results_official", "method": "manual", "validate": {"format": "auto"}})
    assert r[0].status == "registered"
    e = _manifest(tmp_path)[0]
    assert e["original_source_url"] == "https://opendata.spr.gov.my/katalog?bahagian=pru"
    assert e["url"] == e["original_source_url"]
    assert e["source_downloaded_on"] == "2026-12-05"
    assert e["provenance_notes"] == "PRU15 results; downloaded in Chrome"
    assert e["provenance_status"] == "valid" and len(e["sources_csv_sha256"]) == 64
    meta = json.loads((tmp_path / (e["raw_path"] + ".meta.json")).read_text())
    assert meta["original_source_url"] == e["original_source_url"]
    assert meta["source_downloaded_on"] == "2026-12-05"
    assert meta["provenance_notes"].startswith("PRU15")


def test_manual_file_without_sources_line_is_not_registered(tmp_path):
    c = _collector(tmp_path)
    _drop(tmp_path, "spr_results_official", "orphan.xlsx", "x")
    r = c.register_manual({"id": "spr_results_official", "method": "manual"})
    assert r[0].status == "failed" and "no line for spr_results_official,orphan.xlsx" in r[0].message
    assert _manifest(tmp_path) == []
    assert not (tmp_path / "raw" / "spr_results_official").exists()


@pytest.mark.parametrize("line,expect", [
    ("spr_results_official,a.xlsx,,2026-12-01,n", "page_or_file_url is empty"),
    ("spr_results_official,a.xlsx,ftp://x.my/a,2026-12-01,n", "is not an http(s) URL"),
    ("spr_results_official,a.xlsx,https://x.my/a,01/12/2026,n", "not a YYYY-MM-DD date"),
    ("spr_results_official,a.xlsx,https://x.my/a,2026-02-30,n", "downloaded_on_YYYY-MM-DD"),
    ("spr_results_official,a.xlsx,https://x.my/a,2999-01-01,n", "in the future"),
    ("spr_results_official,a.xlsx,https://lake.electiondata.my/voter_rolls/ge15.parquet,2026-12-01,n",
     "privacy block pattern"),
    ("spr_results_official,sub/a.xlsx,https://x.my/a,2026-12-01,n", "bare file name"),
])
def test_sources_csv_row_validation(tmp_path, line, expect):
    _write_sources(tmp_path, line)
    rows, errs = dc.read_sources_csv(tmp_path / "manual_inbox" / "SOURCES.csv", {"spr_results_official"},
                                     lambda u: any(p in u.lower() for p in BLOCK))
    assert errs == []
    (row,) = rows.values()
    assert any(expect in e for e in row.errors), row.errors


def test_sources_csv_bad_header_and_conflicting_duplicates(tmp_path):
    _write_sources(tmp_path, "a,b,c", header="id,file,url")
    rows, errs = dc.read_sources_csv(tmp_path / "manual_inbox" / "SOURCES.csv")
    assert rows == {} and "missing columns" in errs[0]
    _write_sources(tmp_path, "s,a.csv,https://x.my/1,2026-12-01,n", "s,a.csv,https://x.my/2,2026-12-01,n",
                   "s,b.csv,https://x.my/1,2026-12-01,n", "s,b.csv,https://x.my/1,2026-12-01,n")
    rows, errs = dc.read_sources_csv(tmp_path / "manual_inbox" / "SOURCES.csv", {"t"})
    assert any("conflicting duplicate" in e for e in rows[("s", "a.csv")].errors)
    assert rows[("s", "b.csv")].errors == []          # identical duplicate lines are harmless
    assert any("not in config.yaml" in w for w in rows[("s", "b.csv")].warnings)


def test_sources_csv_with_excel_bom_is_read(tmp_path):
    p = tmp_path / "SOURCES.csv"
    p.write_bytes(("﻿" + ",".join(dc.SOURCES_CSV_COLUMNS) + "\ns,a.csv,https://x.my/a,2026-12-01,\n")
                  .encode("utf-8"))
    rows, errs = dc.read_sources_csv(p)
    assert errs == [] and rows[("s", "a.csv")].errors == []


def test_invalid_provenance_row_blocks_registration(tmp_path):
    c = _collector(tmp_path)
    _write_sources(tmp_path, "spr_results_official,a.xlsx,https://x.my/a,yesterday,n")
    _drop(tmp_path, "spr_results_official", "a.xlsx", "x")
    r = c.register_manual({"id": "spr_results_official", "method": "manual"})
    assert r[0].status == "failed" and "line 2" in r[0].message


def test_provenance_backfilled_for_files_registered_by_0_1_0(tmp_path):
    c = _collector(tmp_path, require_manual_provenance=False)
    _drop(tmp_path, "spr_results_official", "old.xlsx", "x")
    assert c.register_manual({"id": "spr_results_official", "method": "manual"})[0].status == "registered"
    first = _manifest(tmp_path)[0]
    assert first["original_source_url"] is None
    _write_sources(tmp_path, "spr_results_official,old.xlsx,https://opendata.spr.gov.my/katalog,2026-11-30,old")
    c2 = _collector(tmp_path)
    r = c2.register_manual({"id": "spr_results_official", "method": "manual"})
    assert r[0].status == "unchanged" and "provenance added" in r[0].message
    ev = _manifest(tmp_path)[-1]
    assert ev["event"] == "provenance_added" and ev["source_downloaded_on"] == "2026-11-30"
    side = tmp_path / (first["raw_path"] + ".provenance.json")
    assert json.loads(side.read_text())["original_source_url"] == "https://opendata.spr.gov.my/katalog"
    # running again adds nothing more
    c3 = _collector(tmp_path)
    assert c3.register_manual({"id": "spr_results_official", "method": "manual"})[0].message == "already registered"
    assert len(_manifest(tmp_path)) == 2


# ---------------------------------------------------------------- 2. candidate age missing values

def _meco(rows):
    cols = ["election", "state", "seat", "date", "candidate_uid", "votes", "votes_perc", "result", "age"]
    return pd.DataFrame(rows, columns=cols)


def test_candidate_age_missing_counts_real_nan():
    df = _meco([("GE-15", "Perlis", "P.001", "2022-11-19", "A", 60, 60.0, "won", float("nan")),
                ("GE-15", "Perlis", "P.001", "2022-11-19", "B", 30, 30.0, "lost", 41.0),
                ("GE-15", "Perlis", "P.001", "2022-11-19", "C", 10, 10.0, "lost_deposit", float("nan")),
                ("GE-15", "Perlis", "P.002", "2022-11-19", "D", 70, 70.0, "won", 55.0),
                ("GE-15", "Perlis", "P.002", "2022-11-19", "E", 30, 30.0, "lost", None)])
    assert int(df["age"].isna().sum()) == 3
    rep = {"errors": [], "warnings": [], "checks": [], "as_of": "2026-12-08"}
    dc.check_meco_ballots(df, rep)
    assert rep["candidate_age_nan_share"] == 0.6
    assert rep["candidate_age_missing_share"] == 0.6
    assert rep["candidate_age_negative_code_share"] == 0.0
    # the 0.1.0 formula, (age < 0).mean(), would have reported 0.0 here
    assert float((df["age"] < 0).mean()) == 0.0


def test_candidate_age_missing_counts_nan_and_meco_minus_one_once():
    df = pd.DataFrame({"age": pd.array([40, -1, None, 33, -1], dtype="Int64")})
    m = dc.candidate_age_missing(df)
    assert m == {"candidate_age_missing_share": 0.6, "candidate_age_nan_share": 0.2,
                 "candidate_age_negative_code_share": 0.4}


# ---------------------------------------------------------------- 4. privacy: redirects

class FakeSession:
    """Stands in for requests.Session: maps URL -> (status, headers, body)."""

    def __init__(self, routes):
        self.routes, self.requested, self.headers = routes, [], {}

    def get(self, url, timeout=None, stream=False, allow_redirects=True):
        assert allow_redirects is False, "collector must follow redirects itself"
        self.requested.append(url)
        status, headers, body = self.routes[url]
        r = requests.Response()
        r.status_code, r.url, r.raw = status, url, io.BytesIO(body)
        r.headers.update(headers)
        return r


def _http(routes):
    h = dc.Http({"min_seconds_between_requests_per_host": 0})
    h.s = FakeSession(routes)
    return h


def test_redirect_to_voter_roll_is_blocked_before_request(tmp_path):
    bad = "https://lake.electiondata.my/voter_rolls/ge15_2022.parquet"
    h = _http({"https://short.link/x": (302, {"Location": bad}, b"")})
    with pytest.raises(dc.BlockedURLError) as ei:
        h.download("https://short.link/x", tmp_path / "f.part", blocked=lambda u: "/voter_rolls/" in u.lower())
    assert ei.value.url == bad and ei.value.chain == ["https://short.link/x"]
    assert bad not in h.s.requested                         # never even requested
    assert not (tmp_path / "f.part").exists()


def test_multi_hop_relative_redirect_is_checked_each_hop(tmp_path):
    routes = {"https://a.my/start": (301, {"Location": "/mid"}, b""),
              "https://a.my/mid": (307, {"Location": "https://b.my/data/voter-roll.csv"}, b"")}
    h = _http(routes)
    with pytest.raises(dc.BlockedURLError):
        h.download("https://a.my/start", tmp_path / "f.part", blocked=lambda u: "voter-roll" in u.lower())
    assert h.s.requested == ["https://a.my/start", "https://a.my/mid"]


def test_clean_redirect_downloads_and_records_final_url(tmp_path):
    routes = {"https://a.my/f": (302, {"Location": "https://cdn.a.my/f.parquet"}, b""),
              "https://cdn.a.my/f.parquet": (200, {"Content-Type": "application/octet-stream"}, b"PAR1data")}
    meta = _http(routes).download("https://a.my/f", tmp_path / "f.part", blocked=lambda u: "voter_roll" in u)
    assert meta["final_url"] == "https://cdn.a.my/f.parquet"
    assert meta["redirect_chain"] == ["https://a.my/f"]
    assert (tmp_path / "f.part").read_bytes() == b"PAR1data"


def test_fetch_logs_blocked_redirect_and_keeps_no_file(tmp_path):
    c = _collector(tmp_path)
    c.http.s = FakeSession({"https://a.my/ok.parquet": (302, {"Location": "https://a.my/voter_roll.parquet"}, b"")})
    r = c.fetch({"id": "x"}, "https://a.my/ok.parquet", None)
    assert r.status == "skipped" and "privacy" in r.message
    ev = _manifest(tmp_path)[-1]
    assert ev["event"] == "blocked" and ev["blocked_url"] == "https://a.my/voter_roll.parquet"
    assert not (tmp_path / "raw" / "x").exists() or not any((tmp_path / "raw" / "x").rglob("*.*"))


def test_redirect_loop_is_bounded(tmp_path):
    h = _http({"https://a.my/1": (302, {"Location": "https://a.my/1"}, b"")})
    h.max_redirects = 3
    with pytest.raises(requests.TooManyRedirects):
        h.download("https://a.my/1", tmp_path / "f.part")


# ---------------------------------------------------------------- 4. privacy: small cells

def _cells():
    rows = [("all", "all", "all", 1000)]
    rows += [("18-20", "all", "all", 4), ("21-29", "all", "all", 300), ("30-39", "all", "all", 296),
             ("40+", "all", "all", 400)]
    rows += [("all", "M", "all", 503), ("all", "F", "all", 497)]
    rows += [("all", "all", "Malay", 700), ("all", "all", "Chinese", 293), ("all", "all", "Indian", 7)]
    df = pd.DataFrame(rows, columns=["age_band", "sex", "ethnicity", "voters"])
    df["election_id"], df["geo_level"], df["geo_key"] = 1, "dm", "P.001/N.01/001/01/01"
    return df


def test_suppressed_cells_lose_their_true_count():
    out = dc.suppress_small_cells(_cells())
    sup = out[out["suppressed"]]
    assert sup["voters"].isna().all()
    assert set(sup["age_band"]) | set(sup["ethnicity"]) >= {"18-20", "Indian"}
    assert 4 not in out["voters"].dropna().tolist() and 7 not in out["voters"].dropna().tolist()
    assert dc.electorate_violations(out) == []


def test_secondary_suppression_prevents_recovery_by_subtraction():
    out = dc.suppress_small_cells(_cells())
    ages = out[(out["sex"] == "all") & (out["ethnicity"] == "all") & (out["age_band"] != "all")]
    assert ages["suppressed"].sum() == 2                      # 18-20 (4) and next smallest (296)
    eth = out[(out["age_band"] == "all") & (out["sex"] == "all") & (out["ethnicity"] != "all")]
    assert eth["suppressed"].sum() == 2                       # Indian (7) and Chinese (293)
    sexes = out[(out["sex"] != "all")]
    assert sexes["suppressed"].sum() == 0


def test_small_total_row_is_allowed_and_violations_are_detected():
    df = pd.DataFrame({"age_band": ["all"], "sex": ["all"], "ethnicity": ["all"], "voters": [6]})
    out = dc.suppress_small_cells(df)
    assert not out["suppressed"].any() and out["voters"].iloc[0] == 6
    bad = pd.DataFrame({"age_band": ["18-20", "21-29", "30-39"], "sex": ["all"] * 3, "ethnicity": ["all"] * 3,
                        "voters": [4, None, 3], "suppressed": [True, False, False]})
    errs = dc.electorate_violations(bad)
    assert any("still carry a voter count" in e for e in errs)
    assert any("have no voter count" in e for e in errs)
    assert any("fewer than 10" in e for e in errs)


# ---------------------------------------------------------------- 5. link resolver

LAKE = "https://lake.electiondata.my/results_saluran/"


def test_single_link_must_still_match_tokens():
    chosen, why = dc.choose_link([LAKE + "ge14_ballots.parquet"], ["ge14", "stats"])
    assert chosen is None and "only link on the page does not contain" in why
    chosen, _ = dc.choose_link([LAKE + "ge14_stats.parquet"], ["ge14", "stats"])
    assert chosen == LAKE + "ge14_stats.parquet"


def test_ambiguous_links_are_refused():
    links = [LAKE + "ge14_stats.parquet", LAKE + "ge14_stats_lookup.parquet"]
    chosen, why = dc.choose_link(links, ["ge14", "stats"])
    assert chosen is None and why.startswith("ambiguous: 2 links")


def test_tokens_match_whole_tokens_in_file_name_only():
    # 'ge1' must not match ge15; folder names must not satisfy a token
    assert dc.choose_link([LAKE + "ge15_stats.parquet"], ["ge1", "stats"])[0] is None
    hs = "https://lake.electiondata.my/results_headline/headline_ballots.parquet"
    assert dc.choose_link([hs], ["results", "ballots"])[0] is None
    assert dc.choose_link([hs], ["headline", "ballots"])[0] == hs
    # state election files: 'se13' for Perlis must not pick Kedah
    links = [LAKE + "kdh_se13_stats.parquet", LAKE + "pls_se13_stats.parquet", LAKE + "pls_se13_ballots.parquet"]
    assert dc.choose_link(links, ["pls", "se13", "stats"])[0] == LAKE + "pls_se13_stats.parquet"
    assert dc.choose_link(links, ["se13", "stats"])[0] is None


def test_no_tokens_only_accepts_single_link_and_config_requires_tokens(tmp_path):
    assert dc.choose_link(["https://x/a.parquet"], [])[0] == "https://x/a.parquet"
    assert dc.choose_link(["https://x/a.parquet", "https://x/b.parquet"], [])[0] is None
    cfg = tmp_path / "c.yaml"
    cfg.write_text("sources:\n- id: s\n  name: s\n  publisher: p\n  category: elections\n  audit_status: V3\n"
                   "  method: resolve_page\n  page_url: https://x/p\n  resolve:\n    link_pattern: x\n")
    with pytest.raises(SystemExit, match="match_token"):
        dc.load_config(cfg)


def test_target_urls_rejects_wrong_single_link(tmp_path):
    c = _collector(tmp_path)
    page = "https://electiondata.my/data-catalogue/saluran-stats-ge14"
    html = f'<a href="{LAKE}ge14_ballots.parquet">x</a>'.encode()
    c.http.s = FakeSession({page: (200, {"Content-Type": "text/html"}, html)})
    src = {"id": "saluran_stats_ge14", "method": "resolve_page", "page_url": page,
           "resolve": {"link_pattern": r"https://lake\.electiondata\.my/results_saluran/[^\"'\s<>\\]+\.parquet",
                       "match_tokens": ["ge14", "stats"]}}
    urls, _, note = c.target_urls(src)
    assert urls == [] and "does not contain" in note


# ---------------------------------------------------------------- 6. completed vs pending vs nomination

def _sarawak_like():
    return _meco([
        # GE-15 completed
        ("GE-15", "Perlis", "P.001", "2022-11-19", "A", 60, 60.0, "won", 40),
        ("GE-15", "Perlis", "P.001", "2022-11-19", "B", 40, 40.0, "lost", -1),
        # Sarawak SE-13: uncontested at nomination, polling 12 Dec 2026
        ("SE-13", "Sarawak", "N.01", "2026-12-12", "C", 0, float("nan"), "won_uncontested", 50),
        # Sarawak SE-13: pending, votes are placeholder zeros
        ("SE-13", "Sarawak", "N.02", "2026-12-12", "D", 0, float("nan"), "pending", 45),
        ("SE-13", "Sarawak", "N.02", "2026-12-12", "E", 0, float("nan"), "pending", 39),
        # an old uncontested win is a completed result
        ("GE-14", "Sarawak", "P.200", "2018-05-09", "F", 0, float("nan"), "won_uncontested", 60),
    ])


def test_classify_and_split_records_as_of():
    df = _sarawak_like()
    st = dc.classify_meco_records(df, "2026-12-08")
    assert st.tolist() == ["completed", "completed", "nomination_stage", "pending", "pending", "completed"]
    parts = dc.split_meco_results(df, "2026-12-08")
    assert len(parts["completed"]) == 3 and len(parts["nomination_stage"]) == 1 and len(parts["pending"]) == 2
    assert (parts["nomination_stage"]["record_status"] == "nomination_stage").all()
    assert (parts["completed"]["as_of_date"] == dt.date(2026, 12, 8)).all()


def test_final_result_dated_after_as_of_is_an_error():
    df = _sarawak_like()
    df.loc[3, "result"], df.loc[4, "result"] = "won", "lost"     # results 'known' before polling day
    with pytest.raises(ValueError, match="dated after"):
        dc.split_meco_results(df, "2026-12-08")
    rep = {"errors": [], "warnings": [], "checks": [], "as_of": "2026-12-08"}
    dc.check_meco_ballots(df, rep)
    assert any("dated after as-of date" in e for e in rep["errors"])


def test_check_reports_status_counts_and_stale_pending():
    rep = {"errors": [], "warnings": [], "checks": [], "as_of": "2026-12-08"}
    dc.check_meco_ballots(_sarawak_like(), rep)
    assert rep["record_status_contests"]["pending"] == 1
    assert rep["record_status_contests"]["nomination_stage"] == 1
    assert not rep["errors"]
    rep2 = {"errors": [], "warnings": [], "checks": [], "as_of": "2026-12-20"}
    dc.check_meco_ballots(_sarawak_like(), rep2)
    assert any("may be stale" in w for w in rep2["warnings"])


def test_training_records_exclude_future_pending_and_nomination():
    df = _sarawak_like()
    tr = dc.training_records(df, "2026-12-01")
    assert set(tr["candidate_uid"]) == {"A", "B", "F"}
    tr15 = dc.training_records(df, "2022-11-19")            # cutoff = GE15 polling day: GE15 excluded
    assert set(tr15["candidate_uid"]) == {"F"}
    tr_after = dc.training_records(df, "2026-12-31")        # pending rows never enter, even after polling day
    assert "D" not in set(tr_after["candidate_uid"]) and "E" not in set(tr_after["candidate_uid"])


def test_assert_no_leakage_and_nomination_records():
    df = _sarawak_like()
    with pytest.raises(ValueError, match="leakage"):
        dc.assert_no_leakage(df, "2026-12-01")
    nom = dc.nomination_records(df, "2026-12-10", {("SE-13", "Sarawak"): "2026-11-26"})
    assert nom["candidate_uid"].tolist() == ["C"] and (nom["record_status"] == "nomination_stage").all()
    assert dc.nomination_records(df, "2026-12-10", {}).empty                       # unknown date: excluded
    assert dc.nomination_records(df, "2026-11-20", {("SE-13", "Sarawak"): "2026-11-26"}).empty


def test_validate_file_passes_as_of_to_checks(tmp_path):
    p = tmp_path / "m.parquet"
    _sarawak_like().to_parquet(p)
    _, rep = dc.validate_file(p, {"format": "parquet", "checks": ["meco_ballots"]}, as_of="2026-12-08")
    assert rep["as_of"] == "2026-12-08" and rep["record_status_rows"]["pending"] == 2


# ---------------------------------------------------------------- 7. config audit statuses

def test_config_audit_rules_and_new_categories():
    cfg = dc.load_config(ROOT / "config.yaml")
    src = cfg["sources"]
    assert all(s["audit_status"] in dc.AUDIT_STATUSES for s in src)
    assert all(s["method"] == "manual" for s in src if s["audit_status"] == "U")
    assert all(s["audit_status"] in ("V1", "V2") for s in src if s["method"] == "http")
    cats = {s["category"] for s in src}
    assert {"economic", "employment", "education", "infrastructure", "urbanisation", "opinion"} <= cats
    new = [s for s in src if s.get("added_in") == "0.2.0"]
    assert new and all(s.get("audit_checked_on") and s.get("audit_evidence") for s in new)


def test_config_rejects_http_for_unverified(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("sources:\n- id: s\n  name: s\n  publisher: p\n  category: economic\n  audit_status: V3\n"
                   "  method: http\n  urls: [https://x/a.parquet]\n")
    with pytest.raises(SystemExit, match="only allowed for V1/V2"):
        dc.load_config(cfg)
