"""Database tests for sql/schema.sql 0.2.0 (constraints, triggers, leakage-safe views).

Skipped unless GE16_TEST_DSN points at a SCRATCH database where sql/schema.sql has been loaded:
    createdb ge16_test
    psql -d ge16_test -v ON_ERROR_STOP=1 -f sql/schema.sql
    GE16_TEST_DSN="host=localhost dbname=ge16_test user=postgres password=..." python -m pytest -q tests/test_schema_db.py
Each test runs in a transaction that is rolled back (except the register_in_db test, which cleans up).
"""
import datetime as dt
import os
import sys
import uuid
from pathlib import Path

import pytest

DSN = os.environ.get("GE16_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set GE16_TEST_DSN to a scratch database with sql/schema.sql loaded")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_collector as dc  # noqa: E402

if DSN:
    import psycopg
    from psycopg import errors


@pytest.fixture
def cur():
    con = psycopg.connect(DSN)
    try:
        with con.cursor() as c:
            yield c
    finally:
        con.rollback()
        con.close()


def fails(cur, sql, params=None, exc=None):
    """Assert the statement is rejected; keep the outer transaction usable via a savepoint."""
    cur.execute("SAVEPOINT t")
    with pytest.raises(exc or (errors.CheckViolation, errors.ForeignKeyViolation, errors.ExclusionViolation,
                               errors.NotNullViolation, errors.RaiseException)):
        cur.execute(sql, params)
    cur.execute("ROLLBACK TO SAVEPOINT t")


def one(cur, sql, params=None):
    cur.execute(sql, params)
    return cur.fetchone()[0]


def bv(cur, code, region, level, eff_from=None, eff_to=None, status="gazetted", parent=None):
    return one(cur, """INSERT INTO geo.boundary_version (version_code, region, level, exercise_year, status,
                       effective_from, effective_to, parent_boundary_version_id)
                       VALUES (%s,%s,%s,2018,%s,%s,%s,%s) RETURNING boundary_version_id""",
               (code, region, level, status, eff_from, eff_to, parent))


@pytest.fixture
def geo(cur):
    """Peninsular 2018 parlimen > dun > dm, plus an older 2003 dm version and a Sabah version."""
    g = {}
    g["bv_p"] = bv(cur, "t_pen_2018_parlimen", "peninsular", "parlimen", "2018-05-09")
    g["bv_d"] = bv(cur, "t_pen_2018_dun", "peninsular", "dun", "2018-05-09", parent=g["bv_p"])
    g["bv_m"] = bv(cur, "t_pen_2018_dm", "peninsular", "dm", "2018-05-09", parent=g["bv_d"])
    g["bv_m_old"] = bv(cur, "t_pen_2003_dm", "peninsular", "dm", "2004-03-21", "2018-05-08", status="superseded")
    g["bv_p_old"] = bv(cur, "t_pen_2003_parlimen", "peninsular", "parlimen", "2004-03-21", "2018-05-08",
                       status="superseded")
    g["p1"] = one(cur, "INSERT INTO geo.parlimen (boundary_version_id,state_code,code,name) VALUES (%s,'09','P.001','Padang Besar') RETURNING parlimen_id", (g["bv_p"],))
    g["p_old"] = one(cur, "INSERT INTO geo.parlimen (boundary_version_id,state_code,code,name) VALUES (%s,'09','P.001','Padang Besar') RETURNING parlimen_id", (g["bv_p_old"],))
    g["d1"] = one(cur, "INSERT INTO geo.dun (boundary_version_id,parlimen_id,state_code,code,name) VALUES (%s,%s,'09','N.01','Titi Tinggi') RETURNING dun_id", (g["bv_d"], g["p1"]))
    g["m1"] = one(cur, "INSERT INTO geo.polling_district (boundary_version_id,state_code,parlimen_id,dun_id,code_dm,name) VALUES (%s,'09',%s,%s,'001/01/01','Kuala Perlis') RETURNING dm_id", (g["bv_m"], g["p1"], g["d1"]))
    g["m_old"] = one(cur, "INSERT INTO geo.polling_district (boundary_version_id,state_code,code_dm,name) VALUES (%s,'09','001/01/01','Kuala Perlis') RETURNING dm_id", (g["bv_m_old"],))
    return g


# ---------------------------------------------------------------- 3. geographic integrity

def test_region_is_filled_from_state(cur, geo):
    assert one(cur, "SELECT region FROM geo.parlimen WHERE parlimen_id=%s", (geo["p1"],)) == "peninsular"


def test_unit_must_sit_in_version_of_its_level_and_region(cur, geo):
    # a DUN inside a parlimen-level version
    fails(cur, "INSERT INTO geo.dun (boundary_version_id,state_code,code,name) VALUES (%s,'09','N.99','x')", (geo["bv_p"],))
    # a Sabah seat inside a Peninsular version
    fails(cur, "INSERT INTO geo.parlimen (boundary_version_id,state_code,code,name) VALUES (%s,'12','P.170','x')", (geo["bv_p"],))
    # region given explicitly but contradicting the state
    fails(cur, "INSERT INTO geo.parlimen (boundary_version_id,state_code,region,code,name) VALUES (%s,'12','peninsular','P.171','x')", (geo["bv_p"],))


def test_dun_parent_seat_must_be_in_parent_version(cur, geo):
    fails(cur, "INSERT INTO geo.dun (boundary_version_id,parlimen_id,state_code,code,name) VALUES (%s,%s,'09','N.02','x')",
          (geo["bv_d"], geo["p_old"]))
    p_kedah = one(cur, "INSERT INTO geo.parlimen (boundary_version_id,state_code,code,name) VALUES (%s,'02','P.004','Langkawi') RETURNING parlimen_id", (geo["bv_p"],))
    fails(cur, "INSERT INTO geo.dun (boundary_version_id,parlimen_id,state_code,code,name) VALUES (%s,%s,'09','N.03','x')",
          (geo["bv_d"], p_kedah))


def test_dm_links_must_agree_with_versions_and_each_other(cur, geo):
    fails(cur, "INSERT INTO geo.polling_district (boundary_version_id,state_code,dun_id,code_dm,name) VALUES (%s,'09',%s,'001/01/02','x')",
          (geo["bv_m_old"], geo["d1"]))              # old DM version has no parent: refused
    fails(cur, "INSERT INTO geo.polling_district (boundary_version_id,state_code,parlimen_id,dun_id,code_dm,name) VALUES (%s,'09',%s,%s,'001/01/03','x')",
          (geo["bv_m"], geo["p_old"], geo["d1"]))    # parliament seat from another version


def test_parent_version_must_be_one_level_up_same_region(cur, geo):
    sab = bv(cur, "t_sabah_2019_parlimen", "sabah", "parlimen", "2020-09-26")
    fails(cur, "INSERT INTO geo.boundary_version (version_code,region,level,exercise_year,status,parent_boundary_version_id) VALUES ('t_x','peninsular','dun',2018,'gazetted',%s)", (sab,))
    fails(cur, "INSERT INTO geo.boundary_version (version_code,region,level,exercise_year,status,parent_boundary_version_id) VALUES ('t_y','peninsular','parlimen',2018,'gazetted',%s)", (geo["bv_p"],))


def test_boundary_versions_cannot_overlap_and_proposed_cannot_be_in_force(cur, geo):
    fails(cur, "INSERT INTO geo.boundary_version (version_code,region,level,exercise_year,status,effective_from) VALUES ('t_overlap','peninsular','parlimen',2018,'gazetted','2022-01-01')")
    fails(cur, "INSERT INTO geo.boundary_version (version_code,region,level,exercise_year,status,effective_from) VALUES ('t_prop','sarawak','parlimen',2026,'proposed','2027-01-01')")
    bv(cur, "t_swk_2026_parlimen_p1", "sarawak", "parlimen", status="proposed")      # no dates: allowed


def _election(cur, code="GE-15", date="2022-11-19", status="completed", state=None):
    return one(cur, "INSERT INTO elec.election (election_code,election_type,state_code,polling_date,status,status_as_of) VALUES (%s,%s,%s,%s,%s,'2026-12-08') RETURNING election_id",
               (code, code[:2] if code[:2] in ("GE", "SE") else "BY", state, date, status))


def test_contest_needs_version_in_force_on_polling_day(cur, geo):
    e15 = _election(cur)
    e12 = _election(cur, "GE-12", "2008-03-08")
    one(cur, "INSERT INTO elec.contest (election_id,level,parlimen_id,seat_code,seat_name,state_code,polling_date,status) VALUES (%s,'parlimen',%s,'P.001','x','09','2022-11-19','final') RETURNING contest_id", (e15, geo["p1"]))
    fails(cur, "INSERT INTO elec.contest (election_id,level,parlimen_id,seat_code,seat_name,state_code,polling_date,status) VALUES (%s,'parlimen',%s,'P.001','x','09','2008-03-08','final')", (e12, geo["p1"]))
    fails(cur, "INSERT INTO elec.contest (election_id,level,parlimen_id,seat_code,seat_name,state_code,polling_date,status) VALUES (%s,'parlimen',%s,'P.001','x','02','2022-11-19','void')", (e15, geo["p1"]))
    prop = bv(cur, "t_prop2", "peninsular", "parlimen", status="proposed")
    pp = one(cur, "INSERT INTO geo.parlimen (boundary_version_id,state_code,code,name) VALUES (%s,'09','P.001','x') RETURNING parlimen_id", (prop,))
    fails(cur, "INSERT INTO elec.contest (election_id,level,parlimen_id,seat_code,seat_name,state_code,polling_date,status) VALUES (%s,'parlimen',%s,'P.001','x','09','2022-11-19','final')", (e15, pp))


def test_channel_row_dm_must_be_in_force(cur, geo):
    e15 = _election(cur)
    c = one(cur, "INSERT INTO elec.contest (election_id,level,parlimen_id,seat_code,seat_name,state_code,polling_date,status) VALUES (%s,'parlimen',%s,'P.001','x','09','2022-11-19','final') RETURNING contest_id", (e15, geo["p1"]))
    f = one(cur, "INSERT INTO meta.data_source (source_id,name,publisher,category,access_method) VALUES ('t_src','t','t','elections','http') RETURNING source_id")
    fid = one(cur, "INSERT INTO meta.source_file (source_id,acquisition,downloaded_at,bytes,sha256,raw_path,validation_status) VALUES (%s,'download',now(),1,repeat('c',64),'x','passed') RETURNING file_id", (f,))
    fails(cur, "INSERT INTO elec.channel_stats (contest_id,vote_type,dm_code,dm_id,pm_name,saluran_no,source_file_id) VALUES (%s,'ordinary','001/01/01',%s,'SK',1,%s)", (c, geo["m_old"], fid))
    cur.execute("INSERT INTO elec.channel_stats (contest_id,vote_type,dm_code,dm_id,pm_name,saluran_no,source_file_id) VALUES (%s,'ordinary','001/01/01',%s,'SK',1,%s)", (c, geo["m1"], fid))


def test_crosswalk_is_never_silently_assigned(cur, geo):
    # same version on both sides
    m2 = one(cur, "INSERT INTO geo.polling_district (boundary_version_id,state_code,parlimen_id,dun_id,code_dm,name) VALUES (%s,'09',%s,%s,'001/01/02','y') RETURNING dm_id", (geo["bv_m"], geo["p1"], geo["d1"]))
    fails(cur, "INSERT INTO geo.dm_crosswalk (from_dm_id,to_dm_id,weight,match_method,confidence) VALUES (%s,%s,1,'code_exact','high')", (geo["m1"], m2))
    # fuzzy link without evidence
    fails(cur, "INSERT INTO geo.dm_crosswalk (from_dm_id,to_dm_id,weight,match_method,confidence) VALUES (%s,%s,1,'name_fuzzy','medium')", (geo["m_old"], geo["m1"]))
    # accepted without a reviewer
    fails(cur, "INSERT INTO geo.dm_crosswalk (from_dm_id,to_dm_id,weight,match_method,confidence,review_status) VALUES (%s,%s,1,'code_exact','high','accepted')", (geo["m_old"], geo["m1"]))
    # a proper link starts as proposed and is not used until accepted
    cur.execute("INSERT INTO geo.dm_crosswalk (from_dm_id,to_dm_id,weight,match_method,confidence,evidence) VALUES (%s,%s,0.6,'name_fuzzy','medium','score 0.93')", (geo["m_old"], geo["m1"]))
    assert one(cur, "SELECT count(*) FROM geo.v_dm_crosswalk_accepted WHERE from_dm_id=%s", (geo["m_old"],)) == 0
    assert one(cur, "SELECT from_boundary_version_id FROM geo.dm_crosswalk WHERE from_dm_id=%s", (geo["m_old"],)) == geo["bv_m_old"]
    cur.execute("UPDATE geo.dm_crosswalk SET review_status='accepted', reviewed_by='Danish', reviewed_at=now() WHERE from_dm_id=%s", (geo["m_old"],))
    assert one(cur, "SELECT count(*) FROM geo.v_dm_crosswalk_accepted WHERE from_dm_id=%s", (geo["m_old"],)) == 1
    issues = one(cur, "SELECT count(*) FROM geo.v_boundary_integrity_issues WHERE issue='dm_crosswalk_weights_not_1'")
    assert issues == 1                                  # 0.6 does not add up to 1
    # cross-state link refused
    other = one(cur, "INSERT INTO geo.polling_district (boundary_version_id,state_code,code_dm,name) VALUES (%s,'02','004/01/01','z') RETURNING dm_id", (geo["bv_m_old"],))
    fails(cur, "INSERT INTO geo.dm_crosswalk (from_dm_id,to_dm_id,weight,match_method,confidence) VALUES (%s,%s,1,'code_exact','high')", (other, geo["m1"]))


def test_constituency_statistics_need_matching_boundary_version(cur, geo):
    cur.execute("INSERT INTO meta.data_source (source_id,name,publisher,category,access_method) VALUES ('t_dosm','t','t','socioeconomic','http')")
    fid = one(cur, "INSERT INTO meta.source_file (source_id,acquisition,downloaded_at,bytes,sha256,raw_path,validation_status) VALUES ('t_dosm','download',now(),1,repeat('d',64),'x','passed') RETURNING file_id")
    cur.execute("INSERT INTO stat.indicator VALUES ('t_inc','t','socioeconomic','RM',true,NULL,NULL)")
    base = "INSERT INTO stat.observation (indicator_code,geo_level,geo_key,boundary_version_id,ref_date,ref_period,value,source_file_id) VALUES ('t_inc','parlimen','P.001',%s,'2022-01-01','year',1,%s)"
    fails(cur, base, (None, fid))
    fails(cur, base, (geo["bv_d"], fid))
    cur.execute(base, (geo["bv_p"], fid))


# ---------------------------------------------------------------- 4. privacy

def test_electorate_suppression_rules(cur):
    e = _election(cur)
    ins = "INSERT INTO elec.electorate_aggregate (election_id,geo_level,geo_key,age_band,sex,ethnicity,voters,suppressed) VALUES (%s,'dm','k',%s,'all','all',%s,%s)"
    fails(cur, ins, (e, "18-20", 4, True))          # suppressed but still holding the true count
    fails(cur, ins, (e, "18-20", 4, False))         # small and published
    fails(cur, ins, (e, "21-29", None, False))      # published without a count
    cur.execute(ins, (e, "18-20", None, True))
    cur.execute(ins, (e, "21-29", 10, False))
    cur.execute(ins, (e, "all", 6, False))          # small total row is the permitted exception
    fails(cur, "INSERT INTO elec.electorate_aggregate (election_id,geo_level,geo_key,age_band,sex,ethnicity,voters,suppressed,ethnicity_modelled_share) VALUES (%s,'dm','k','30-39','all','all',NULL,true,0.5)", (e,))


def test_python_suppression_output_is_accepted_by_database(cur):
    import pandas as pd
    e = _election(cur)
    df = pd.DataFrame({"age_band": ["all", "18-20", "21-29", "30-39"], "sex": "all", "ethnicity": "all",
                       "voters": [700, 3, 350, 347]})
    out = dc.suppress_small_cells(df)
    for r in out.itertuples():
        cur.execute("INSERT INTO elec.electorate_aggregate (election_id,geo_level,geo_key,age_band,sex,ethnicity,voters,suppressed) VALUES (%s,'dm','k',%s,%s,%s,%s,%s)",
                    (e, r.age_band, r.sex, r.ethnicity, None if pd.isna(r.voters) else int(r.voters), bool(r.suppressed)))
    assert one(cur, "SELECT count(*) FROM elec.electorate_aggregate WHERE election_id=%s AND suppressed", (e,)) == 2


def test_source_file_provenance_and_voter_roll_block(cur):
    cur.execute("INSERT INTO meta.data_source (source_id,name,publisher,category,access_method,audit_status) VALUES ('t_man','t','t','elections','manual','V3')")
    ins = """INSERT INTO meta.source_file (source_id,acquisition,url,final_url,downloaded_at,bytes,sha256,raw_path,
             validation_status,original_source_url,source_downloaded_on) VALUES ('t_man',%s,%s,%s,now(),1,%s,'x','passed',%s,%s)"""
    fails(cur, ins, ("manual", None, None, "e" * 64, None, None))
    fails(cur, ins, ("manual", None, None, "e" * 64, "opendata.spr.gov.my", "2026-12-01"))
    fails(cur, ins, ("manual", None, None, "e" * 64, "https://opendata.spr.gov.my", "2999-01-01"))
    fails(cur, ins, ("download", "https://a.my/f", "https://lake.electiondata.my/voter_rolls/ge15.parquet", "f" * 64, None, None))
    cur.execute(ins, ("manual", "https://opendata.spr.gov.my/katalog", None, "e" * 64, "https://opendata.spr.gov.my/katalog", "2026-12-01"))
    fails(cur, "INSERT INTO meta.data_source (source_id,name,publisher,category,access_method,audit_status) VALUES ('t_bad','t','t','elections','manual','V2/V3')")


# ---------------------------------------------------------------- 6. status and leakage

def test_contest_status_rules(cur):
    e = _election(cur, "SE-13", "2026-12-12", "scheduled", "13")
    fails(cur, "UPDATE elec.election SET status='nomination_closed' WHERE election_id=%s", (e,))  # no nomination date
    cur.execute("UPDATE elec.election SET status='nomination_closed', nomination_date='2026-11-26' WHERE election_id=%s", (e,))
    ins = "INSERT INTO elec.contest (election_id,level,seat_code,seat_name,state_code,polling_date,status,status_as_of,uncontested,votes_valid) VALUES (%s,'dun',%s,'x','13','2026-12-12',%s,'2026-12-08',%s,%s) RETURNING contest_id"
    fails(cur, ins, (e, "N.01", "final", False, None))                 # final before polling day
    fails(cur, ins, (e, "N.02", "pending", False, 0))                  # pending with a result figure
    fails(cur, ins, (e, "N.03", "nomination_stage", False, None))      # nomination stage must be uncontested
    nom = one(cur, ins, (e, "N.04", "nomination_stage", True, None))
    pend = one(cur, ins, (e, "N.05", "pending", False, None))
    cur.execute("INSERT INTO elec.candidate (candidate_uid,full_name) VALUES ('T1','a'),('T2','b')")
    cand = "INSERT INTO elec.candidacy (contest_id,candidate_uid,ballot_order,name_on_ballot,votes,rank,result) VALUES (%s,%s,1,'n',%s,%s,%s)"
    fails(cur, cand, (pend, "T1", 0, 1, "pending"))                    # MECo placeholder zero must be NULL
    fails(cur, cand, (pend, "T1", None, None, "won"))
    cur.execute(cand, (pend, "T1", None, None, "pending"))
    fails(cur, cand, (nom, "T2", None, None, "won"))
    cur.execute(cand, (nom, "T2", None, None, "won_uncontested"))
    fails(cur, "INSERT INTO elec.election (election_code,election_type,polling_date,status,status_as_of) VALUES ('GE-16','GE','2027-06-01','completed','2026-12-08')")
    assert one(cur, "SELECT count(*) FROM elec.v_nomination_stage WHERE contest_id=%s", (nom,)) == 1


def test_results_available_as_of_excludes_future_and_pending(cur, geo):
    e15 = _election(cur)
    e13 = _election(cur, "SE-13", "2026-12-12", "scheduled", "13")
    c15 = one(cur, "INSERT INTO elec.contest (election_id,level,parlimen_id,seat_code,seat_name,state_code,polling_date,status) VALUES (%s,'parlimen',%s,'P.001','x','09','2022-11-19','final') RETURNING contest_id", (e15, geo["p1"]))
    cpend = one(cur, "INSERT INTO elec.contest (election_id,level,seat_code,seat_name,state_code,polling_date,status,status_as_of) VALUES (%s,'dun','N.05','x','13','2026-12-12','pending','2026-12-08') RETURNING contest_id", (e13,))
    cur.execute("INSERT INTO elec.candidate (candidate_uid,full_name) VALUES ('R1','a'),('R2','b')")
    cur.execute("INSERT INTO elec.candidacy (contest_id,candidate_uid,ballot_order,name_on_ballot,votes,rank,result) VALUES (%s,'R1',1,'a',100,1,'won'),(%s,'R2',1,'b',NULL,NULL,'pending')", (c15, cpend))
    n = "SELECT count(*) FROM elec.results_available_as_of(%s) WHERE full_name IN ('a','b')"
    assert one(cur, n, (dt.date(2022, 11, 19),)) == 0      # polling day itself is not 'before' the cutoff
    assert one(cur, n, (dt.date(2022, 11, 20),)) == 1
    assert one(cur, n, (dt.date(2027, 1, 1),)) == 1        # pending never counts
    assert one(cur, "SELECT count(*) FROM elec.v_completed_results WHERE full_name='b'") == 0


# ---------------------------------------------------------------- 1. provenance through register_in_db

def test_register_in_db_stores_manual_provenance(tmp_path):
    sid = "t_manual_" + uuid.uuid4().hex[:8]
    cfg = {"settings": {"blocked_url_patterns": ["voter_roll"]},
           "sources": [{"id": sid, "name": "test", "publisher": "t", "category": "elections", "method": "manual",
                        "priority": "P3", "audit_status": "V3"}]}
    col = dc.Collector(cfg, tmp_path, str(uuid.uuid4()))
    (tmp_path / "manual_inbox" / "SOURCES.csv").write_text(
        ",".join(dc.SOURCES_CSV_COLUMNS) + f"\n{sid},a.csv,https://opendata.spr.gov.my/katalog,2026-12-02,db test\n")
    (tmp_path / "manual_inbox" / sid).mkdir(parents=True)
    (tmp_path / "manual_inbox" / sid / "a.csv").write_text(f"x\n{uuid.uuid4()}\n")
    assert col.register_manual({"id": sid, "method": "manual"})[0].status == "registered"
    run = {"run_id": col.run_id, "started_at": dc.utcnow(), "finished_at": dc.utcnow(), "host": "test",
           "status": "success", "args": {}, "log_path": "x"}
    try:
        dc.register_in_db(DSN, cfg, run, col.manifest)
        with psycopg.connect(DSN) as con, con.cursor() as c:
            c.execute("SELECT url, original_source_url, source_downloaded_on, provenance_notes, acquisition FROM meta.source_file WHERE source_id=%s", (sid,))
            assert c.fetchone() == ("https://opendata.spr.gov.my/katalog", "https://opendata.spr.gov.my/katalog",
                                    dt.date(2026, 12, 2), "db test", "manual")
        dc.register_in_db(DSN, cfg, run, col.manifest)        # second run: no duplicate, no error
    finally:
        with psycopg.connect(DSN) as con, con.cursor() as c:
            c.execute("DELETE FROM meta.source_file WHERE source_id=%s", (sid,))
            c.execute("DELETE FROM meta.ingest_run WHERE run_id=%s", (col.run_id,))
            c.execute("DELETE FROM meta.data_source WHERE source_id=%s", (sid,))
