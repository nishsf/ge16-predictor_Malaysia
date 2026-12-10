"""Offline tests for data_collector.py. Run: python -m pytest -q"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_collector as dc  # noqa: E402


def test_extract_links_handles_escaped_json():
    html = ('<a href="https://lake.electiondata.my/results_saluran/ge14_ballots.parquet">P</a>'
            '{"u":"https:\\/\\/lake.electiondata.my\\/results_saluran\\/ge14_stats.parquet"}'
            '<a href="https://lake.electiondata.my/results_saluran/ge14_ballots.csv">C</a>')
    links = dc.extract_links(html, r"https://lake\.electiondata\.my/results_saluran/[^\"'\s<>\\]+\.parquet")
    assert links == ["https://lake.electiondata.my/results_saluran/ge14_ballots.parquet",
                     "https://lake.electiondata.my/results_saluran/ge14_stats.parquet"]


def test_choose_link_requires_all_tokens_and_never_guesses():
    links = ["https://x/results_saluran/ge14_ballots.parquet", "https://x/results_saluran/ge14_stats.parquet"]
    assert dc.choose_link(links, ["ge14", "stats"])[0].endswith("ge14_stats.parquet")
    assert dc.choose_link(links, ["ge13", "stats"])[0] is None
    assert dc.choose_link([], ["anything"])[0] is None


def test_html_error_page_fails_validation(tmp_path):
    p = tmp_path / "x.parquet"
    p.write_text("<!DOCTYPE html><html>Access denied</html>")
    status, rep = dc.validate_file(p, {"format": "parquet"})
    assert status == "failed" and "HTML" in rep["errors"][0]


def test_parquet_required_columns_and_min_rows(tmp_path):
    p = tmp_path / "t.parquet"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_parquet(p)
    status, rep = dc.validate_file(p, {"format": "parquet", "required_columns": ["a", "c"], "min_rows": 5})
    assert status == "failed"
    assert any("missing required columns" in e for e in rep["errors"])
    assert any("only 2 rows" in e for e in rep["errors"])


def _meco(rows):
    cols = ["election", "state", "seat", "date", "candidate_uid", "votes", "votes_perc", "result", "age"]
    return pd.DataFrame(rows, columns=cols)


def test_meco_check_flags_contest_without_winner():
    df = _meco([("GE-15", "Perlis", "P.001", "2022-11-19", "A", 60, 60.0, "lost", 40),
                ("GE-15", "Perlis", "P.001", "2022-11-19", "B", 40, 40.0, "lost", 50)])
    rep = {"errors": [], "warnings": [], "checks": []}
    dc.check_meco_ballots(df, rep)
    assert any("no winner" in e for e in rep["errors"])


def test_compare_saluran_to_headline():
    head = pd.DataFrame({"election": ["GE-15"] * 2, "state": ["Perlis"] * 2, "seat": ["P.001"] * 2,
                         "candidate_uid": ["A", "B"], "votes": [100, 50]})
    sal = pd.DataFrame({"election": ["GE-15"] * 4, "state": ["Perlis"] * 4, "seat": ["P.001"] * 4,
                        "candidate_uid": ["A", "A", "B", "B"], "votes": [60, 40, 20, 29]})
    r = dc.compare_saluran_to_headline(sal, head)
    assert r["exact_matches"] == 1 and r["mismatches"] == 1 and r["max_abs_difference"] == 1


def test_blocked_voter_roll_urls(tmp_path):
    cfg = {"settings": {"blocked_url_patterns": ["voter_roll", "/voter_rolls/"]}, "sources": []}
    c = dc.Collector(cfg, tmp_path, "run")
    assert c.is_blocked("https://lake.electiondata.my/voter_rolls/ge15_2022.parquet")
    assert not c.is_blocked("https://lake.electiondata.my/results_saluran/ge15_ballots.parquet")


def test_manual_registration_is_copy_only_and_idempotent(tmp_path):
    cfg = {"settings": {}, "sources": []}
    c = dc.Collector(cfg, tmp_path, "run")
    src = {"id": "spr_voter_statistics", "method": "manual", "validate": {"format": "auto"}}
    inbox = tmp_path / "manual_inbox" / "spr_voter_statistics"
    inbox.mkdir(parents=True)
    # 0.2.0: a manual file is registered only with a valid SOURCES.csv line
    with open(tmp_path / "manual_inbox" / "SOURCES.csv", "a", encoding="utf-8") as fh:
        fh.write("spr_voter_statistics,stats.csv,https://opendata.spr.gov.my/katalog,2026-12-01,test\n")
    f = inbox / "stats.csv"
    f.write_text("state,voters\nPerlis,100\n")
    r1 = c.register_manual(src)
    assert r1[0].status == "registered" and f.exists()
    r2 = c.register_manual(src)
    assert r2[0].status == "unchanged"
    lines = (tmp_path / "raw" / "_manifest.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["row_count"] == 1


def test_config_is_valid():
    cfg = dc.load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    assert all(not s.get("urls") or all(u.startswith("https://") for u in s["urls"]) for s in cfg["sources"])
    assert not any("voter" in u for s in cfg["sources"] for u in s.get("urls", []))
