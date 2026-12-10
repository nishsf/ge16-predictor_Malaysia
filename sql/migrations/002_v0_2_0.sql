-- =====================================================================
-- GE16 Predictor: migrate an existing 0.1.0 database to schema 0.2.0
--
-- Run from the project folder (psql is needed because of \ir):
--   psql -d ge16 -v ON_ERROR_STOP=1 -f sql/migrations/002_v0_2_0.sql
--
-- * Runs in ONE transaction: if anything fails, nothing is changed.
-- * Safe to run twice: every step checks whether it was already done.
-- * Take a backup first:  pg_dump -Fc -d ge16 -f ge16_before_0_2_0.dump
--
-- What it changes in existing DATA (everything else is structure only):
--   1. elec.electorate_aggregate: suppressed cells lose their stored count
--      (voters and ethnicity_modelled_share set to NULL). This is the point
--      of the privacy fix and cannot be undone except from the backup.
--   2. elec.contest: 'final' uncontested contests whose polling day is still
--      in the future become 'nomination_stage'.
--   3. elec.candidacy: votes/votes_pct/rank of candidates in PENDING contests
--      are set to NULL (MECo stores placeholder zeros there; they are not results).
--   4. elec.election: gets status 'completed' if polling day has passed, else
--      'scheduled'; status_as_of = today.
--   5. geo.dm_crosswalk / geo.unit_crosswalk: existing links get
--      review_status 'proposed', so they are NOT used until someone accepts them.
--
-- Constraints that existing rows might violate are added NOT VALID (enforced
-- for every new or changed row) and then validated when possible. Anything
-- that could not be validated is listed at the end with the fix to apply.
-- =====================================================================

\set ON_ERROR_STOP on
\o /dev/null
BEGIN;
SET LOCAL client_min_messages = warning;   -- the follow-up report at the end is printed as NOTICEs

DO $$ BEGIN
  IF to_regclass('meta.source_file') IS NULL THEN
    RAISE EXCEPTION 'this does not look like a GE16 0.1.0 database (meta.source_file missing); for a new database run sql/schema.sql';
  END IF;
END $$;

CREATE EXTENSION IF NOT EXISTS btree_gist;

-- helpers (temporary, dropped at the end of the session)
CREATE FUNCTION pg_temp.add_con(tbl regclass, cname text, def text, not_valid boolean DEFAULT false)
RETURNS void LANGUAGE plpgsql AS $f$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = tbl AND conname = cname) THEN
    EXECUTE format('ALTER TABLE %s ADD CONSTRAINT %I %s%s', tbl, cname, def,
                   CASE WHEN not_valid THEN ' NOT VALID' ELSE '' END);
  END IF;
END $f$;

CREATE TEMP TABLE _migration_report (item text, detail text) ON COMMIT DROP;

CREATE FUNCTION pg_temp.try_validate(tbl regclass, cname text, fix text)
RETURNS void LANGUAGE plpgsql AS $f$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = tbl AND conname = cname AND NOT convalidated) THEN
    BEGIN
      EXECUTE format('ALTER TABLE %s VALIDATE CONSTRAINT %I', tbl, cname);
    EXCEPTION WHEN check_violation OR foreign_key_violation THEN
      INSERT INTO _migration_report VALUES (format('%s.%s NOT VALIDATED', tbl, cname), fix);
    END;
  END IF;
END $f$;

CREATE FUNCTION pg_temp.drop_check_like(tbl regclass, pattern text, keep text)
RETURNS void LANGUAGE plpgsql AS $f$
DECLARE r record;
BEGIN
  FOR r IN SELECT conname FROM pg_constraint
           WHERE conrelid = tbl AND contype = 'c' AND pg_get_constraintdef(oid) ~ pattern AND conname <> keep LOOP
    EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', tbl, r.conname);
  END LOOP;
END $f$;

CREATE TABLE IF NOT EXISTS meta.schema_migration (
    version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now(), note text);
INSERT INTO meta.schema_migration (version, note) VALUES ('0.2.0', 'migration 002 from 0.1.0')
ON CONFLICT (version) DO NOTHING;

-- ---------------------------------------------------------------- meta
ALTER TABLE meta.data_source DROP CONSTRAINT IF EXISTS data_source_category_check;
ALTER TABLE meta.data_source ADD CONSTRAINT data_source_category_check CHECK (category IN
    ('elections','boundaries','demographic','socioeconomic','economic','employment','education',
     'infrastructure','urbanisation','political','opinion','other'));
ALTER TABLE meta.data_source ADD COLUMN IF NOT EXISTS audit_checked_on date;
ALTER TABLE meta.data_source ADD COLUMN IF NOT EXISTS audit_evidence text;
SELECT pg_temp.add_con('meta.data_source', 'data_source_audit_status_check',
    $$CHECK (audit_status IN ('V1','V2','V3','U'))$$, true);
SELECT pg_temp.try_validate('meta.data_source', 'data_source_audit_status_check',
    'run: python data_collector.py --register-db (rewrites audit_status from config.yaml), then VALIDATE');

ALTER TABLE meta.source_file ADD COLUMN IF NOT EXISTS final_url text;
ALTER TABLE meta.source_file ADD COLUMN IF NOT EXISTS original_source_url text;
ALTER TABLE meta.source_file ADD COLUMN IF NOT EXISTS source_downloaded_on date;
ALTER TABLE meta.source_file ADD COLUMN IF NOT EXISTS provenance_notes text;
ALTER TABLE meta.source_file ADD COLUMN IF NOT EXISTS sources_csv_sha256 char(64);
-- 0.1.0 stored manual files with url = NULL; nothing to copy, provenance comes from SOURCES.csv.
SELECT pg_temp.add_con('meta.source_file', 'source_file_manual_provenance',
    $$CHECK (acquisition <> 'manual' OR (original_source_url IS NOT NULL AND source_downloaded_on IS NOT NULL))$$, true);
SELECT pg_temp.add_con('meta.source_file', 'source_file_original_url_http',
    $$CHECK (original_source_url IS NULL OR original_source_url ~* '^https?://')$$);
SELECT pg_temp.add_con('meta.source_file', 'source_file_download_date_plausible',
    $$CHECK (source_downloaded_on IS NULL OR source_downloaded_on <= (downloaded_at AT TIME ZONE 'UTC')::date + 1)$$);
SELECT pg_temp.add_con('meta.source_file', 'source_file_no_voter_roll',
    $$CHECK (coalesce(url,'') || ' ' || coalesce(final_url,'') || ' ' || coalesce(original_source_url,'')
             !~* '(voter_roll|voter-roll|/voter_rolls/)')$$, true);
SELECT pg_temp.try_validate('meta.source_file', 'source_file_manual_provenance',
    'fill data/manual_inbox/SOURCES.csv, run: python data_collector.py --only <manual ids> --register-db, '
    'then: ALTER TABLE meta.source_file VALIDATE CONSTRAINT source_file_manual_provenance;');
SELECT pg_temp.try_validate('meta.source_file', 'source_file_no_voter_roll',
    'a recorded file came from a voter-roll URL: review it, remove it, then VALIDATE');

-- ---------------------------------------------------------------- ref
SELECT pg_temp.add_con('ref.state', 'state_code_region_key', 'UNIQUE (state_code, region)');

-- ---------------------------------------------------------------- geo.boundary_version
ALTER TABLE geo.boundary_version ADD COLUMN IF NOT EXISTS parent_boundary_version_id integer
    REFERENCES geo.boundary_version(boundary_version_id);
SELECT pg_temp.add_con('geo.boundary_version', 'boundary_version_level_region_key',
    'UNIQUE (boundary_version_id, level, region)');
SELECT pg_temp.add_con('geo.boundary_version', 'boundary_version_parent_not_self',
    'CHECK (parent_boundary_version_id <> boundary_version_id)');
SELECT pg_temp.add_con('geo.boundary_version', 'boundary_version_parlimen_no_parent',
    $$CHECK (level <> 'parlimen' OR parent_boundary_version_id IS NULL)$$);
SELECT pg_temp.add_con('geo.boundary_version', 'boundary_version_proposed_not_effective',
    $$CHECK (status <> 'proposed' OR effective_from IS NULL)$$, true);
SELECT pg_temp.try_validate('geo.boundary_version', 'boundary_version_proposed_not_effective',
    'a proposed version has effective dates: clear them or mark it gazetted, then VALIDATE');
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'boundary_version_no_overlap') THEN
    BEGIN
      ALTER TABLE geo.boundary_version ADD CONSTRAINT boundary_version_no_overlap EXCLUDE USING gist (
          region WITH =, level WITH =, daterange(effective_from, effective_to, '[]') WITH &&)
          WHERE (effective_from IS NOT NULL);
    EXCEPTION WHEN exclusion_violation THEN
      INSERT INTO _migration_report VALUES ('geo.boundary_version.boundary_version_no_overlap NOT ADDED',
        'two versions of one region and level overlap in time: fix effective_from/effective_to, then re-run this migration');
    END;
  END IF;
END $$;

-- ---------------------------------------------------------------- geo units
ALTER TABLE geo.parlimen ADD COLUMN IF NOT EXISTS bv_level text NOT NULL DEFAULT 'parlimen' CHECK (bv_level = 'parlimen');
ALTER TABLE geo.dun ADD COLUMN IF NOT EXISTS bv_level text NOT NULL DEFAULT 'dun' CHECK (bv_level = 'dun');
ALTER TABLE geo.polling_district ADD COLUMN IF NOT EXISTS bv_level text NOT NULL DEFAULT 'dm' CHECK (bv_level = 'dm');
ALTER TABLE geo.parlimen ADD COLUMN IF NOT EXISTS region text;
ALTER TABLE geo.dun ADD COLUMN IF NOT EXISTS region text;
ALTER TABLE geo.polling_district ADD COLUMN IF NOT EXISTS region text;
UPDATE geo.parlimen u SET region = s.region FROM ref.state s WHERE s.state_code = u.state_code AND u.region IS NULL;
UPDATE geo.dun u SET region = s.region FROM ref.state s WHERE s.state_code = u.state_code AND u.region IS NULL;
UPDATE geo.polling_district u SET region = s.region FROM ref.state s WHERE s.state_code = u.state_code AND u.region IS NULL;
ALTER TABLE geo.parlimen ALTER COLUMN region SET NOT NULL;
ALTER TABLE geo.dun ALTER COLUMN region SET NOT NULL;
ALTER TABLE geo.polling_district ALTER COLUMN region SET NOT NULL;
SELECT pg_temp.add_con('geo.parlimen', 'parlimen_version_level_fk',
    'FOREIGN KEY (boundary_version_id, bv_level, region) REFERENCES geo.boundary_version (boundary_version_id, level, region)', true);
SELECT pg_temp.add_con('geo.dun', 'dun_version_level_fk',
    'FOREIGN KEY (boundary_version_id, bv_level, region) REFERENCES geo.boundary_version (boundary_version_id, level, region)', true);
SELECT pg_temp.add_con('geo.polling_district', 'dm_version_level_fk',
    'FOREIGN KEY (boundary_version_id, bv_level, region) REFERENCES geo.boundary_version (boundary_version_id, level, region)', true);
SELECT pg_temp.add_con('geo.parlimen', 'parlimen_state_region_fk',
    'FOREIGN KEY (state_code, region) REFERENCES ref.state (state_code, region)');
SELECT pg_temp.add_con('geo.dun', 'dun_state_region_fk',
    'FOREIGN KEY (state_code, region) REFERENCES ref.state (state_code, region)');
SELECT pg_temp.add_con('geo.polling_district', 'dm_state_region_fk',
    'FOREIGN KEY (state_code, region) REFERENCES ref.state (state_code, region)');
SELECT pg_temp.try_validate('geo.parlimen', 'parlimen_version_level_fk',
    'parliament seats sit in a version of another level or region: SELECT * FROM geo.v_boundary_integrity_issues');
SELECT pg_temp.try_validate('geo.dun', 'dun_version_level_fk',
    'DUNs sit in a version of another level or region: SELECT * FROM geo.v_boundary_integrity_issues');
SELECT pg_temp.try_validate('geo.polling_district', 'dm_version_level_fk',
    'DMs sit in a version of another level or region: SELECT * FROM geo.v_boundary_integrity_issues');

-- ---------------------------------------------------------------- crosswalks
ALTER TABLE geo.dm_crosswalk ADD COLUMN IF NOT EXISTS from_boundary_version_id integer REFERENCES geo.boundary_version(boundary_version_id);
ALTER TABLE geo.dm_crosswalk ADD COLUMN IF NOT EXISTS to_boundary_version_id integer REFERENCES geo.boundary_version(boundary_version_id);
ALTER TABLE geo.dm_crosswalk ADD COLUMN IF NOT EXISTS review_status text NOT NULL DEFAULT 'proposed'
    CHECK (review_status IN ('proposed','accepted','rejected'));
ALTER TABLE geo.dm_crosswalk ADD COLUMN IF NOT EXISTS reviewed_by text;
ALTER TABLE geo.dm_crosswalk ADD COLUMN IF NOT EXISTS reviewed_at timestamptz;
ALTER TABLE geo.dm_crosswalk ADD COLUMN IF NOT EXISTS evidence text;
ALTER TABLE geo.dm_crosswalk ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now();
UPDATE geo.dm_crosswalk x SET from_boundary_version_id = f.boundary_version_id, to_boundary_version_id = t.boundary_version_id
FROM geo.polling_district f, geo.polling_district t
WHERE f.dm_id = x.from_dm_id AND t.dm_id = x.to_dm_id AND (x.from_boundary_version_id IS NULL OR x.to_boundary_version_id IS NULL);
ALTER TABLE geo.dm_crosswalk ALTER COLUMN from_boundary_version_id SET NOT NULL;
ALTER TABLE geo.dm_crosswalk ALTER COLUMN to_boundary_version_id SET NOT NULL;
SELECT pg_temp.add_con('geo.dm_crosswalk', 'dm_crosswalk_between_versions',
    'CHECK (from_boundary_version_id <> to_boundary_version_id)', true);
SELECT pg_temp.add_con('geo.dm_crosswalk', 'dm_crosswalk_review_recorded',
    $$CHECK (review_status = 'proposed' OR (reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL))$$);
SELECT pg_temp.add_con('geo.dm_crosswalk', 'dm_crosswalk_evidence_required',
    $$CHECK (match_method IN ('code_exact','name_exact') OR evidence IS NOT NULL)$$, true);
SELECT pg_temp.try_validate('geo.dm_crosswalk', 'dm_crosswalk_between_versions',
    'crosswalk rows link two DMs of the same version: delete them, then VALIDATE');
SELECT pg_temp.try_validate('geo.dm_crosswalk', 'dm_crosswalk_evidence_required',
    'fuzzy/spatial/manual links without evidence: add evidence (or delete), then VALIDATE');

ALTER TABLE geo.unit_crosswalk ADD COLUMN IF NOT EXISTS review_status text NOT NULL DEFAULT 'proposed'
    CHECK (review_status IN ('proposed','accepted','rejected'));
ALTER TABLE geo.unit_crosswalk ADD COLUMN IF NOT EXISTS reviewed_by text;
ALTER TABLE geo.unit_crosswalk ADD COLUMN IF NOT EXISTS reviewed_at timestamptz;
SELECT pg_temp.add_con('geo.unit_crosswalk', 'unit_crosswalk_review_recorded',
    $$CHECK (review_status = 'proposed' OR (reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL))$$);
SELECT pg_temp.add_con('geo.unit_crosswalk', 'unit_crosswalk_keys_versioned',
    $$CHECK (from_key LIKE '%:%' AND to_key LIKE '%:%')$$, true);
SELECT pg_temp.try_validate('geo.unit_crosswalk', 'unit_crosswalk_keys_versioned',
    'keys must name their boundary version, e.g. peninsular_2003_parlimen:P.001');

-- ---------------------------------------------------------------- elec.election status
ALTER TABLE elec.election ADD COLUMN IF NOT EXISTS status text;
ALTER TABLE elec.election ADD COLUMN IF NOT EXISTS status_as_of date;
UPDATE elec.election SET status = CASE WHEN polling_date <= current_date THEN 'completed' ELSE 'scheduled' END
WHERE status IS NULL;
UPDATE elec.election SET status_as_of = current_date WHERE status_as_of IS NULL;
ALTER TABLE elec.election ALTER COLUMN status SET DEFAULT 'scheduled';
ALTER TABLE elec.election ALTER COLUMN status SET NOT NULL;
ALTER TABLE elec.election ALTER COLUMN status_as_of SET DEFAULT current_date;
ALTER TABLE elec.election ALTER COLUMN status_as_of SET NOT NULL;
SELECT pg_temp.add_con('elec.election', 'election_status_check',
    $$CHECK (status IN ('scheduled','nomination_closed','completed','cancelled'))$$);
SELECT pg_temp.add_con('elec.election', 'election_nomination_before_polling',
    'CHECK (nomination_date IS NULL OR nomination_date <= polling_date)', true);
SELECT pg_temp.add_con('elec.election', 'election_completed_in_past',
    $$CHECK (status <> 'completed' OR polling_date <= status_as_of)$$);
SELECT pg_temp.add_con('elec.election', 'election_future_not_completed',
    $$CHECK (status NOT IN ('scheduled','nomination_closed') OR polling_date >= status_as_of)$$);
SELECT pg_temp.add_con('elec.election', 'election_nomination_closed_known',
    $$CHECK (status <> 'nomination_closed' OR (nomination_date IS NOT NULL AND nomination_date <= status_as_of))$$);
SELECT pg_temp.try_validate('elec.election', 'election_nomination_before_polling',
    'an election has nomination_date after polling_date: correct it, then VALIDATE');

-- ---------------------------------------------------------------- elec.contest status
ALTER TABLE elec.contest ADD COLUMN IF NOT EXISTS status_as_of date;
UPDATE elec.contest SET status_as_of = current_date WHERE status_as_of IS NULL;
ALTER TABLE elec.contest ALTER COLUMN status_as_of SET DEFAULT current_date;
ALTER TABLE elec.contest ALTER COLUMN status_as_of SET NOT NULL;
ALTER TABLE elec.contest DROP CONSTRAINT IF EXISTS contest_status_check;
ALTER TABLE elec.contest ADD CONSTRAINT contest_status_check
    CHECK (status IN ('final','nomination_stage','pending','countermanded','void'));
WITH moved AS (
  UPDATE elec.contest SET status = 'nomination_stage'
  WHERE status = 'final' AND uncontested AND polling_date > status_as_of RETURNING 1)
INSERT INTO _migration_report SELECT 'elec.contest reclassified', count(*) || ' uncontested future contests: final -> nomination_stage'
FROM moved HAVING count(*) > 0;
SELECT pg_temp.add_con('elec.contest', 'contest_final_not_future',
    $$CHECK (status <> 'final' OR polling_date <= status_as_of)$$, true);
SELECT pg_temp.add_con('elec.contest', 'contest_nomination_stage_rule',
    $$CHECK (status <> 'nomination_stage' OR (uncontested AND polling_date > status_as_of))$$);
SELECT pg_temp.add_con('elec.contest', 'contest_pending_has_no_results',
    $$CHECK (status <> 'pending' OR (ballots_issued IS NULL AND ballots_unreturned IS NULL AND votes_rejected IS NULL
             AND votes_valid IS NULL AND turnout_pct IS NULL AND majority IS NULL))$$, true);
SELECT pg_temp.try_validate('elec.contest', 'contest_final_not_future',
    'contested future contests are marked final: set status = pending, then VALIDATE');
SELECT pg_temp.try_validate('elec.contest', 'contest_pending_has_no_results',
    'pending contests carry result figures: set them to NULL, then VALIDATE');
WITH cleared AS (
  UPDATE elec.candidacy cd SET votes = NULL, votes_pct = NULL, rank = NULL
  FROM elec.contest c
  WHERE c.contest_id = cd.contest_id AND c.status = 'pending'
    AND (cd.votes IS NOT NULL OR cd.votes_pct IS NOT NULL OR cd.rank IS NOT NULL) RETURNING 1)
INSERT INTO _migration_report SELECT 'elec.candidacy cleared', count(*) || ' placeholder votes in pending contests set to NULL'
FROM cleared HAVING count(*) > 0;

-- ---------------------------------------------------------------- elec.electorate_aggregate (privacy)
ALTER TABLE elec.electorate_aggregate ALTER COLUMN voters DROP NOT NULL;
WITH wiped AS (
  UPDATE elec.electorate_aggregate SET voters = NULL, ethnicity_modelled_share = NULL
  WHERE suppressed AND (voters IS NOT NULL OR ethnicity_modelled_share IS NOT NULL) RETURNING 1)
INSERT INTO _migration_report SELECT 'elec.electorate_aggregate wiped', count(*) || ' suppressed cells no longer keep a count'
FROM wiped HAVING count(*) > 0;
SELECT pg_temp.drop_check_like('elec.electorate_aggregate', 'suppressed', 'electorate_aggregate_suppression');
SELECT pg_temp.add_con('elec.electorate_aggregate', 'electorate_aggregate_suppression',
    $$CHECK ((suppressed AND voters IS NULL AND ethnicity_modelled_share IS NULL)
          OR (NOT suppressed AND voters IS NOT NULL
              AND (voters >= 10 OR (age_band = 'all' AND sex = 'all' AND ethnicity = 'all'))))$$);

-- ---------------------------------------------------------------- stat
ALTER TABLE stat.indicator DROP CONSTRAINT IF EXISTS indicator_domain_check;
ALTER TABLE stat.indicator ADD CONSTRAINT indicator_domain_check CHECK (domain IN
    ('demographic','socioeconomic','economic','geographic','employment','education','infrastructure','urbanisation'));
SELECT pg_temp.add_con('stat.observation', 'observation_electoral_geo_versioned',
    $$CHECK (geo_level NOT IN ('parlimen','dun','dm') OR boundary_version_id IS NOT NULL)$$, true);
SELECT pg_temp.try_validate('stat.observation', 'observation_electoral_geo_versioned',
    'constituency statistics without boundary_version_id: set it, then VALIDATE');

-- ---------------------------------------------------------------- functions, triggers, views
-- schema.sql is idempotent: existing tables are left alone (CREATE TABLE IF NOT EXISTS), and its
-- functions, triggers and views (all new or replaced in 0.2.0) are (re)created here.
\ir ../schema.sql
SET LOCAL client_min_messages = notice;

-- ---------------------------------------------------------------- report
INSERT INTO _migration_report
SELECT 'geo.v_boundary_integrity_issues', count(*) || ' issue(s): SELECT * FROM geo.v_boundary_integrity_issues;'
FROM geo.v_boundary_integrity_issues HAVING count(*) > 0;
INSERT INTO _migration_report
SELECT 'manual files without provenance', count(*) || ' row(s) in meta.source_file (see NOT VALIDATED fix above)'
FROM meta.source_file WHERE acquisition = 'manual' AND original_source_url IS NULL HAVING count(*) > 0;

DO $$ DECLARE r record; n int := 0; BEGIN
  FOR r IN SELECT * FROM _migration_report LOOP
    RAISE NOTICE '% | %', r.item, r.detail; n := n + 1;
  END LOOP;
  IF n = 0 THEN RAISE NOTICE 'migration 0.2.0: done, nothing to follow up'; END IF;
END $$;

COMMIT;
\o
