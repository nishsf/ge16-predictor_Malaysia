-- =====================================================================
-- GE16 Predictor: PostgreSQL schema
-- Version: 0.2.0 (2026-12-08)   (0.1.0 databases: run sql/migrations/002_v0_2_0.sql instead)
-- Target: PostgreSQL 15+ (uses UNIQUE NULLS NOT DISTINCT) with PostGIS 3+
--
-- Design rules (from the project's data integrity requirements):
--   * Every fact row points to the raw file it came from (meta.source_file).
--   * Boundaries are versioned; every electoral unit belongs to exactly one
--     boundary version. Nothing is overwritten when boundaries change.
--   * Recorded channel (saluran) results live in elec.*; modelled estimates
--     live in model.* and can never be mixed up with recorded results.
--   * Statistics carry the date they were published, so features for an
--     election can be restricted to data available before polling day.
--   * Voter registration data is stored as AGGREGATE COUNTS ONLY. There is
--     no table that can hold an individual voter, name, IC number or address.
--     Suppressed small cells keep no count at all (voters IS NULL).
--   * Units are tied to boundary versions by composite keys: a DUN can only
--     sit in a 'dun' version of its own region, its parliament seat must be in
--     the parent version, and contests can only use versions in force on
--     polling day. geo.v_boundary_integrity_issues lists anything unverifiable.
--   * Crosswalks between boundary versions are never used until reviewed
--     (review_status = 'accepted', with reviewer and time).
--   * Every election and contest carries a status and the as-of date of that
--     status. Pending and nomination-stage records are kept apart from
--     completed results; elec.results_available_as_of(cutoff) returns only
--     results declared before a cutoff.
--
-- Run:  psql -d ge16 -f sql/schema.sql
-- The script is idempotent for a fresh database (uses IF NOT EXISTS where
-- PostgreSQL supports it). To rebuild from scratch, drop the schemas first.
-- =====================================================================

SET client_min_messages = warning;

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS btree_gist;   -- for the non-overlapping boundary period constraint

CREATE SCHEMA IF NOT EXISTS meta;    -- sources, raw files, runs, data quality
CREATE SCHEMA IF NOT EXISTS ref;     -- small reference lists (states, parties, ...)
CREATE SCHEMA IF NOT EXISTS geo;     -- boundary versions and geographic units
CREATE SCHEMA IF NOT EXISTS elec;    -- recorded election results
CREATE SCHEMA IF NOT EXISTS stat;    -- demographic, socioeconomic, economic statistics
CREATE SCHEMA IF NOT EXISTS opinion; -- published polls and sentiment indicators
CREATE SCHEMA IF NOT EXISTS model;   -- modelled estimates and forecasts (never recorded data)

-- ---------------------------------------------------------------------
-- 1. META: provenance, raw files, ingestion runs, data quality
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS meta.data_source (
    source_id        text PRIMARY KEY,                -- matches config.yaml sources[].id
    name             text NOT NULL,
    publisher        text NOT NULL,
    category         text NOT NULL CONSTRAINT data_source_category_check CHECK (category IN
                       ('elections','boundaries','demographic','socioeconomic','economic',
                        'employment','education','infrastructure','urbanisation',
                        'political','opinion','other')),
    page_url         text,
    licence          text,
    access_method    text NOT NULL CHECK (access_method IN ('http','resolve_page','api','manual')),
    priority         text CHECK (priority IN ('P1','P2','P3')),
    audit_status     text CONSTRAINT data_source_audit_status_check
                       CHECK (audit_status IN ('V1','V2','V3','U')),
                                                       -- V1 downloaded+inspected, V2 URL read from page,
                                                       -- V3 page/catalogue confirmed only, U unverified
    audit_checked_on date,                             -- when the audit status was established
    audit_evidence   text,                             -- how (page read, file inspected, search result ...)
    notes            text,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS meta.ingest_run (
    run_id            uuid PRIMARY KEY,
    tool              text NOT NULL,                   -- e.g. data_collector.py
    tool_version      text NOT NULL,
    started_at        timestamptz NOT NULL,
    finished_at       timestamptz,
    host              text,
    status            text NOT NULL CHECK (status IN ('running','success','partial','failed')),
    args              jsonb,
    log_path          text
);

-- One row per raw file ever downloaded or registered. Raw files are immutable.
CREATE TABLE IF NOT EXISTS meta.source_file (
    file_id            bigserial PRIMARY KEY,
    source_id          text NOT NULL REFERENCES meta.data_source(source_id),
    run_id             uuid REFERENCES meta.ingest_run(run_id),
    url                text,                            -- exact URL fetched (manual files: original source URL)
    final_url          text,                            -- URL after redirects (checked against the privacy block list)
    resolved_from      text,                            -- page the URL was read from, if any
    acquisition        text NOT NULL CHECK (acquisition IN ('download','manual')),
    downloaded_at      timestamptz NOT NULL,
    http_status        integer,
    content_type       text,
    etag               text,
    last_modified_hdr  text,
    bytes              bigint NOT NULL CHECK (bytes >= 0),
    sha256             char(64) NOT NULL,
    raw_path           text NOT NULL,                   -- path relative to the data directory
    file_format        text,                            -- parquet, csv, geojson, kmz, xlsx, pdf ...
    row_count          bigint,
    column_names       text[],
    validation_status  text NOT NULL CHECK (validation_status IN ('passed','warning','failed','not_validated')),
    validation_report  jsonb,
    superseded_by      bigint REFERENCES meta.source_file(file_id),
    -- provenance of files downloaded by hand (data/manual_inbox/SOURCES.csv)
    original_source_url  text,
    source_downloaded_on date,
    provenance_notes     text,
    sources_csv_sha256   char(64),
    UNIQUE (source_id, sha256),
    CONSTRAINT source_file_manual_provenance CHECK (acquisition <> 'manual'
        OR (original_source_url IS NOT NULL AND source_downloaded_on IS NOT NULL)),
    CONSTRAINT source_file_original_url_http CHECK (original_source_url IS NULL
        OR original_source_url ~* '^https?://'),
    CONSTRAINT source_file_download_date_plausible CHECK (source_downloaded_on IS NULL
        OR source_downloaded_on <= (downloaded_at AT TIME ZONE 'UTC')::date + 1),
    CONSTRAINT source_file_no_voter_roll CHECK (
        coalesce(url,'') || ' ' || coalesce(final_url,'') || ' ' || coalesce(original_source_url,'')
        !~* '(voter_roll|voter-roll|/voter_rolls/)')
);
CREATE INDEX IF NOT EXISTS source_file_source_idx ON meta.source_file (source_id, downloaded_at DESC);

-- Schema versions applied to this database (fresh installs record 0.2.0 directly).
CREATE TABLE IF NOT EXISTS meta.schema_migration (
    version     text PRIMARY KEY,
    applied_at  timestamptz NOT NULL DEFAULT now(),
    note        text
);
INSERT INTO meta.schema_migration (version, note) VALUES ('0.2.0', 'schema.sql')
ON CONFLICT (version) DO NOTHING;

-- Issues found in data (missing values, failed reconciliations, corrections).
CREATE TABLE IF NOT EXISTS meta.data_quality_issue (
    issue_id       bigserial PRIMARY KEY,
    file_id        bigint REFERENCES meta.source_file(file_id),
    table_name     text NOT NULL,
    record_key     jsonb,                               -- e.g. {"election":"GE-15","seat":"P.001"}
    check_name     text NOT NULL,                       -- e.g. votes_reconcile
    severity       text NOT NULL CHECK (severity IN ('info','warning','error')),
    description    text NOT NULL,
    expected_value text,
    observed_value text,
    detected_at    timestamptz NOT NULL DEFAULT now(),
    resolution     text CHECK (resolution IN ('open','accepted','corrected','excluded')) DEFAULT 'open',
    resolved_note  text
);

-- Corrections applied to published figures (e.g. MECo corrections log, SPR errata).
CREATE TABLE IF NOT EXISTS meta.correction (
    correction_id   bigserial PRIMARY KEY,
    file_id         bigint REFERENCES meta.source_file(file_id),
    table_name      text NOT NULL,
    record_key      jsonb NOT NULL,
    field_name      text NOT NULL,
    original_value  text,
    corrected_value text,
    corrected_by    text NOT NULL,                      -- 'MECo', 'SPR erratum', 'project'
    reason          text,
    evidence_url    text,
    recorded_at     timestamptz NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- 2. REF: reference lists
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ref.state (
    state_code   text PRIMARY KEY,                      -- ISO 3166-2:MY suffix, e.g. '01' Johor
    state_name   text NOT NULL UNIQUE,
    region       text NOT NULL CHECK (region IN ('peninsular','sabah','sarawak')),
    has_dun      boolean NOT NULL,
    CONSTRAINT state_code_region_key UNIQUE (state_code, region)   -- target of composite FKs from geo.*
);

INSERT INTO ref.state (state_code, state_name, region, has_dun) VALUES
 ('01','Johor','peninsular',true),
 ('02','Kedah','peninsular',true),
 ('03','Kelantan','peninsular',true),
 ('04','Melaka','peninsular',true),
 ('05','Negeri Sembilan','peninsular',true),
 ('06','Pahang','peninsular',true),
 ('07','Pulau Pinang','peninsular',true),
 ('08','Perak','peninsular',true),
 ('09','Perlis','peninsular',true),
 ('10','Selangor','peninsular',true),
 ('11','Terengganu','peninsular',true),
 ('12','Sabah','sabah',true),
 ('13','Sarawak','sarawak',true),
 ('14','W.P. Kuala Lumpur','peninsular',false),
 ('15','W.P. Labuan','sabah',false),
 ('16','W.P. Putrajaya','peninsular',false)
ON CONFLICT (state_code) DO NOTHING;

-- Alternative spellings seen in sources (e.g. 'Penang', 'WP Kuala Lumpur').
CREATE TABLE IF NOT EXISTS ref.state_alias (
    alias       text PRIMARY KEY,
    state_code  text NOT NULL REFERENCES ref.state(state_code)
);

CREATE TABLE IF NOT EXISTS ref.party (
    party_uid     text PRIMARY KEY,                     -- MECo party_uid, e.g. '001-UMNO'
    abbreviation  text NOT NULL,
    full_name     text,
    founded_date  date,
    dissolved_date date,
    notes         text
);

CREATE TABLE IF NOT EXISTS ref.coalition (
    coalition_uid text PRIMARY KEY,                     -- MECo coalition_uid; '000-ALONE' = no coalition
    abbreviation  text NOT NULL,
    full_name     text,
    formed_date   date,
    dissolved_date date
);

-- Which coalition a party belonged to, over time (coalitions change between elections).
CREATE TABLE IF NOT EXISTS ref.party_coalition_membership (
    party_uid      text NOT NULL REFERENCES ref.party(party_uid),
    coalition_uid  text NOT NULL REFERENCES ref.coalition(coalition_uid),
    scope_state    text REFERENCES ref.state(state_code),   -- NULL = national
    valid_from     date NOT NULL,
    valid_to       date,
    evidence_url   text,
    UNIQUE NULLS NOT DISTINCT (party_uid, coalition_uid, valid_from, scope_state)
);

-- ---------------------------------------------------------------------
-- 3. GEO: boundary versions and geographic units
-- ---------------------------------------------------------------------

-- A delimitation (or polling-district subdivision) exercise for one region and level.
CREATE TABLE IF NOT EXISTS geo.boundary_version (
    boundary_version_id  serial PRIMARY KEY,
    version_code         text NOT NULL UNIQUE,          -- e.g. 'peninsular_2018_parlimen', 'sarawak_2026_parlimen_p1'
    region               text NOT NULL CHECK (region IN ('peninsular','sabah','sarawak')),
    level                text NOT NULL CHECK (level IN ('parlimen','dun','dm')),
    exercise_year        integer NOT NULL,
    status               text NOT NULL CHECK (status IN ('gazetted','proposed','superseded')),
    gazetted_date        date,
    effective_from       date,                          -- first election held on these boundaries
    effective_to         date,                          -- day before first election on the next version
    first_election_code  text,
    -- the version this one nests in: dun -> its parlimen version, dm -> its dun version
    -- (or parlimen version where there is no DUN, e.g. Federal Territories)
    parent_boundary_version_id integer REFERENCES geo.boundary_version(boundary_version_id),
    source_file_id       bigint REFERENCES meta.source_file(file_id),
    notes                text,
    CHECK (effective_to IS NULL OR effective_from IS NULL OR effective_to >= effective_from),
    CONSTRAINT boundary_version_level_region_key UNIQUE (boundary_version_id, level, region),
    CONSTRAINT boundary_version_parent_not_self CHECK (parent_boundary_version_id <> boundary_version_id),
    CONSTRAINT boundary_version_parlimen_no_parent CHECK (level <> 'parlimen' OR parent_boundary_version_id IS NULL),
    -- a proposed map has never been used at an election
    CONSTRAINT boundary_version_proposed_not_effective CHECK (status <> 'proposed' OR effective_from IS NULL),
    -- two versions of the same region and level can never be in force on the same day
    CONSTRAINT boundary_version_no_overlap EXCLUDE USING gist (
        region WITH =, level WITH =,
        daterange(effective_from, effective_to, '[]') WITH &&)
        WHERE (effective_from IS NOT NULL)
);

-- Fills region from ref.state when a loader leaves it NULL (used by parlimen, dun, polling_district).
CREATE OR REPLACE FUNCTION geo.fill_region() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.region IS NULL THEN
        SELECT region INTO NEW.region FROM ref.state WHERE state_code = NEW.state_code;
    END IF;
    RETURN NEW;
END $$;

-- Parent version must be one level up and in the same region.
CREATE OR REPLACE FUNCTION geo.check_boundary_version_parent() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE p geo.boundary_version;
BEGIN
    IF NEW.parent_boundary_version_id IS NULL THEN RETURN NEW; END IF;
    SELECT * INTO p FROM geo.boundary_version WHERE boundary_version_id = NEW.parent_boundary_version_id;
    IF p.region <> NEW.region THEN
        RAISE EXCEPTION 'boundary version %: parent % is in region %, not %',
            NEW.version_code, p.version_code, p.region, NEW.region USING ERRCODE = 'check_violation';
    END IF;
    IF NOT ((NEW.level = 'dun' AND p.level = 'parlimen')
         OR (NEW.level = 'dm' AND p.level IN ('dun','parlimen'))) THEN
        RAISE EXCEPTION 'boundary version %: a % version cannot nest in a % version (%)',
            NEW.version_code, NEW.level, p.level, p.version_code USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS boundary_version_parent_chk ON geo.boundary_version;
CREATE TRIGGER boundary_version_parent_chk BEFORE INSERT OR UPDATE ON geo.boundary_version
    FOR EACH ROW EXECUTE FUNCTION geo.check_boundary_version_parent();

-- Units carry (boundary_version_id, bv_level, region) so a composite FK guarantees that a seat
-- only sits in a version of the right level and of its own state's region.
CREATE TABLE IF NOT EXISTS geo.parlimen (
    parlimen_id          serial PRIMARY KEY,
    boundary_version_id  integer NOT NULL REFERENCES geo.boundary_version(boundary_version_id),
    bv_level             text NOT NULL DEFAULT 'parlimen' CHECK (bv_level = 'parlimen'),
    state_code           text NOT NULL REFERENCES ref.state(state_code),
    region               text NOT NULL,                 -- filled from ref.state when NULL
    code                 text NOT NULL,                 -- 'P.001'
    name                 text NOT NULL,
    geom                 geometry(MultiPolygon, 4326),
    area_km2             numeric(12,3),
    UNIQUE (boundary_version_id, code),
    CONSTRAINT parlimen_version_level_fk FOREIGN KEY (boundary_version_id, bv_level, region)
        REFERENCES geo.boundary_version (boundary_version_id, level, region),
    CONSTRAINT parlimen_state_region_fk FOREIGN KEY (state_code, region) REFERENCES ref.state (state_code, region)
);
CREATE INDEX IF NOT EXISTS parlimen_geom_idx ON geo.parlimen USING gist (geom);

CREATE TABLE IF NOT EXISTS geo.dun (
    dun_id               serial PRIMARY KEY,
    boundary_version_id  integer NOT NULL REFERENCES geo.boundary_version(boundary_version_id),
    bv_level             text NOT NULL DEFAULT 'dun' CHECK (bv_level = 'dun'),
    parlimen_id          integer REFERENCES geo.parlimen(parlimen_id),
    state_code           text NOT NULL REFERENCES ref.state(state_code),
    region               text NOT NULL,
    code                 text NOT NULL,                 -- 'N.01'
    name                 text NOT NULL,
    geom                 geometry(MultiPolygon, 4326),
    area_km2             numeric(12,3),
    UNIQUE (boundary_version_id, state_code, code),
    CONSTRAINT dun_version_level_fk FOREIGN KEY (boundary_version_id, bv_level, region)
        REFERENCES geo.boundary_version (boundary_version_id, level, region),
    CONSTRAINT dun_state_region_fk FOREIGN KEY (state_code, region) REFERENCES ref.state (state_code, region)
);
CREATE INDEX IF NOT EXISTS dun_geom_idx ON geo.dun USING gist (geom);

-- Polling district (daerah mengundi, DM). Polygons exist only for some versions.
CREATE TABLE IF NOT EXISTS geo.polling_district (
    dm_id                serial PRIMARY KEY,
    boundary_version_id  integer NOT NULL REFERENCES geo.boundary_version(boundary_version_id),
    bv_level             text NOT NULL DEFAULT 'dm' CHECK (bv_level = 'dm'),
    state_code           text NOT NULL REFERENCES ref.state(state_code),
    region               text NOT NULL,
    parlimen_id          integer REFERENCES geo.parlimen(parlimen_id),
    dun_id               integer REFERENCES geo.dun(dun_id),
    code_dm              text NOT NULL,                 -- e.g. '001/01/01'
    name                 text NOT NULL,
    geom                 geometry(MultiPolygon, 4326),  -- NULL when no map exists for this version
    UNIQUE (boundary_version_id, state_code, code_dm),
    CONSTRAINT dm_version_level_fk FOREIGN KEY (boundary_version_id, bv_level, region)
        REFERENCES geo.boundary_version (boundary_version_id, level, region),
    CONSTRAINT dm_state_region_fk FOREIGN KEY (state_code, region) REFERENCES ref.state (state_code, region)
);
CREATE INDEX IF NOT EXISTS dm_geom_idx ON geo.polling_district USING gist (geom);

DROP TRIGGER IF EXISTS parlimen_fill_region ON geo.parlimen;
CREATE TRIGGER parlimen_fill_region BEFORE INSERT OR UPDATE ON geo.parlimen
    FOR EACH ROW EXECUTE FUNCTION geo.fill_region();
DROP TRIGGER IF EXISTS dun_fill_region ON geo.dun;
CREATE TRIGGER dun_fill_region BEFORE INSERT OR UPDATE ON geo.dun
    FOR EACH ROW EXECUTE FUNCTION geo.fill_region();
DROP TRIGGER IF EXISTS dm_fill_region ON geo.polling_district;
CREATE TRIGGER dm_fill_region BEFORE INSERT OR UPDATE ON geo.polling_district
    FOR EACH ROW EXECUTE FUNCTION geo.fill_region();

-- A DUN's parliament seat must be in the DUN version's parent version and in the same state.
-- A DM's DUN and parliament seat must be in the matching parent versions and agree with each other.
CREATE OR REPLACE FUNCTION geo.check_unit_hierarchy() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    bv        geo.boundary_version;
    parent    geo.boundary_version;
    p         geo.parlimen;
    d         geo.dun;
    want_parl integer;
BEGIN
    SELECT * INTO bv FROM geo.boundary_version WHERE boundary_version_id = NEW.boundary_version_id;
    IF bv.parent_boundary_version_id IS NOT NULL THEN
        SELECT * INTO parent FROM geo.boundary_version WHERE boundary_version_id = bv.parent_boundary_version_id;
    END IF;

    IF TG_TABLE_NAME = 'dun' THEN
        IF NEW.parlimen_id IS NULL THEN RETURN NEW; END IF;
        SELECT * INTO p FROM geo.parlimen WHERE parlimen_id = NEW.parlimen_id;
        IF p.state_code <> NEW.state_code THEN
            RAISE EXCEPTION 'DUN % (%): parliament seat % is in state %, not %',
                NEW.code, bv.version_code, p.code, p.state_code, NEW.state_code USING ERRCODE = 'check_violation';
        END IF;
        IF bv.parent_boundary_version_id IS NULL THEN
            RAISE EXCEPTION 'DUN % : boundary version % has no parent parlimen version; set parent_boundary_version_id before linking DUNs to parliament seats',
                NEW.code, bv.version_code USING ERRCODE = 'check_violation';
        END IF;
        IF p.boundary_version_id <> bv.parent_boundary_version_id THEN
            RAISE EXCEPTION 'DUN % (%) linked to parliament seat % of an incompatible boundary version (expected version id %, got %)',
                NEW.code, bv.version_code, p.code, bv.parent_boundary_version_id, p.boundary_version_id
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END IF;

    -- polling district
    IF NEW.dun_id IS NULL AND NEW.parlimen_id IS NULL THEN RETURN NEW; END IF;
    IF bv.parent_boundary_version_id IS NULL THEN
        RAISE EXCEPTION 'DM % : boundary version % has no parent version; set parent_boundary_version_id before linking DMs',
            NEW.code_dm, bv.version_code USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.dun_id IS NOT NULL THEN
        SELECT * INTO d FROM geo.dun WHERE dun_id = NEW.dun_id;
        IF parent.level <> 'dun' OR d.boundary_version_id <> parent.boundary_version_id THEN
            RAISE EXCEPTION 'DM % (%) linked to DUN % of an incompatible boundary version',
                NEW.code_dm, bv.version_code, d.code USING ERRCODE = 'check_violation';
        END IF;
        IF d.state_code <> NEW.state_code THEN
            RAISE EXCEPTION 'DM %: DUN % is in state %, not %', NEW.code_dm, d.code, d.state_code, NEW.state_code
                USING ERRCODE = 'check_violation';
        END IF;
        IF NEW.parlimen_id IS NOT NULL AND d.parlimen_id IS NOT NULL AND d.parlimen_id <> NEW.parlimen_id THEN
            RAISE EXCEPTION 'DM %: parlimen_id % disagrees with its DUN % (parlimen_id %)',
                NEW.code_dm, NEW.parlimen_id, d.code, d.parlimen_id USING ERRCODE = 'check_violation';
        END IF;
    END IF;
    IF NEW.parlimen_id IS NOT NULL THEN
        SELECT * INTO p FROM geo.parlimen WHERE parlimen_id = NEW.parlimen_id;
        want_parl := CASE WHEN parent.level = 'parlimen' THEN parent.boundary_version_id
                          ELSE parent.parent_boundary_version_id END;
        IF want_parl IS NULL OR p.boundary_version_id <> want_parl THEN
            RAISE EXCEPTION 'DM % (%) linked to parliament seat % of an incompatible boundary version',
                NEW.code_dm, bv.version_code, p.code USING ERRCODE = 'check_violation';
        END IF;
        IF p.state_code <> NEW.state_code THEN
            RAISE EXCEPTION 'DM %: parliament seat % is in state %, not %', NEW.code_dm, p.code, p.state_code,
                NEW.state_code USING ERRCODE = 'check_violation';
        END IF;
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS dun_hierarchy_chk ON geo.dun;
CREATE TRIGGER dun_hierarchy_chk BEFORE INSERT OR UPDATE ON geo.dun
    FOR EACH ROW EXECUTE FUNCTION geo.check_unit_hierarchy();
DROP TRIGGER IF EXISTS dm_hierarchy_chk ON geo.polling_district;
CREATE TRIGGER dm_hierarchy_chk BEFORE INSERT OR UPDATE ON geo.polling_district
    FOR EACH ROW EXECUTE FUNCTION geo.check_unit_hierarchy();

-- Links an older/unmapped DM to a mapped DM of ANOTHER boundary version.
-- Never silently assigned: every link records how it was made, and only links that a named
-- person accepted (review_status = 'accepted') are used, via geo.v_dm_crosswalk_accepted.
CREATE TABLE IF NOT EXISTS geo.dm_crosswalk (
    from_dm_id     integer NOT NULL REFERENCES geo.polling_district(dm_id),
    to_dm_id       integer NOT NULL REFERENCES geo.polling_district(dm_id),
    weight         numeric(7,6) NOT NULL CHECK (weight > 0 AND weight <= 1),
    match_method   text NOT NULL CHECK (match_method IN ('code_exact','name_exact','name_fuzzy','spatial','manual')),
    confidence     text NOT NULL CHECK (confidence IN ('high','medium','low')),
    notes          text,
    from_boundary_version_id integer NOT NULL REFERENCES geo.boundary_version(boundary_version_id),  -- filled by trigger
    to_boundary_version_id   integer NOT NULL REFERENCES geo.boundary_version(boundary_version_id),  -- filled by trigger
    review_status  text NOT NULL DEFAULT 'proposed' CHECK (review_status IN ('proposed','accepted','rejected')),
    reviewed_by    text,
    reviewed_at    timestamptz,
    evidence       text,                                -- e.g. gazette page, name match score, overlap share
    created_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (from_dm_id, to_dm_id),
    CONSTRAINT dm_crosswalk_between_versions CHECK (from_boundary_version_id <> to_boundary_version_id),
    CONSTRAINT dm_crosswalk_review_recorded CHECK (review_status = 'proposed'
        OR (reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL)),
    CONSTRAINT dm_crosswalk_evidence_required CHECK (match_method IN ('code_exact','name_exact')
        OR evidence IS NOT NULL)
);

CREATE OR REPLACE FUNCTION geo.check_dm_crosswalk() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE f geo.polling_district; t geo.polling_district;
BEGIN
    SELECT * INTO f FROM geo.polling_district WHERE dm_id = NEW.from_dm_id;
    SELECT * INTO t FROM geo.polling_district WHERE dm_id = NEW.to_dm_id;
    IF NEW.from_boundary_version_id IS NOT NULL AND NEW.from_boundary_version_id <> f.boundary_version_id
       OR NEW.to_boundary_version_id IS NOT NULL AND NEW.to_boundary_version_id <> t.boundary_version_id THEN
        RAISE EXCEPTION 'dm_crosswalk %->%: boundary version ids do not match the DMs', NEW.from_dm_id, NEW.to_dm_id
            USING ERRCODE = 'check_violation';
    END IF;
    NEW.from_boundary_version_id := f.boundary_version_id;
    NEW.to_boundary_version_id   := t.boundary_version_id;
    IF f.state_code <> t.state_code THEN
        RAISE EXCEPTION 'dm_crosswalk %->%: DMs are in different states (% and %)', f.code_dm, t.code_dm,
            f.state_code, t.state_code USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS dm_crosswalk_chk ON geo.dm_crosswalk;
CREATE TRIGGER dm_crosswalk_chk BEFORE INSERT OR UPDATE ON geo.dm_crosswalk
    FOR EACH ROW EXECUTE FUNCTION geo.check_dm_crosswalk();

-- Polling centre (pusat mengundi) used at a given election. Points are optional.
CREATE TABLE IF NOT EXISTS geo.polling_centre (
    pm_id            serial PRIMARY KEY,
    dm_id            integer NOT NULL REFERENCES geo.polling_district(dm_id),
    election_id      integer,                           -- FK added after elec.election exists
    name             text NOT NULL,
    location         geometry(Point, 4326),
    location_source  text,
    UNIQUE (dm_id, election_id, name)
);

-- Saluran (voting stream) inside a polling centre at a given election. Has no geography of its own.
CREATE TABLE IF NOT EXISTS geo.saluran (
    saluran_id   serial PRIMARY KEY,
    pm_id        integer NOT NULL REFERENCES geo.polling_centre(pm_id),
    saluran_no   integer NOT NULL CHECK (saluran_no > 0),
    UNIQUE (pm_id, saluran_no)
);

-- Administrative districts (daerah pentadbiran) used by DOSM.
CREATE TABLE IF NOT EXISTS geo.admin_district (
    district_id   serial PRIMARY KEY,
    state_code    text NOT NULL REFERENCES ref.state(state_code),
    name          text NOT NULL,
    valid_from    date,
    valid_to      date,
    geom          geometry(MultiPolygon, 4326),
    UNIQUE (state_code, name, valid_from)
);

-- Generic weights for moving statistics between geographies (areal or population weighting).
CREATE TABLE IF NOT EXISTS geo.unit_crosswalk (
    from_level     text NOT NULL,
    from_key       text NOT NULL,                       -- e.g. 'peninsular_2003_parlimen:P.001'
    to_level       text NOT NULL,
    to_key         text NOT NULL,
    weight         numeric(9,8) NOT NULL CHECK (weight >= 0 AND weight <= 1),
    weight_basis   text NOT NULL CHECK (weight_basis IN ('area','population','electorate','manual')),
    basis_ref      text,                                -- e.g. 'WorldPop 2015'
    review_status  text NOT NULL DEFAULT 'proposed' CHECK (review_status IN ('proposed','accepted','rejected')),
    reviewed_by    text,
    reviewed_at    timestamptz,
    PRIMARY KEY (from_level, from_key, to_level, to_key, weight_basis),
    CONSTRAINT unit_crosswalk_review_recorded CHECK (review_status = 'proposed'
        OR (reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL)),
    CONSTRAINT unit_crosswalk_keys_versioned CHECK (from_key LIKE '%:%' AND to_key LIKE '%:%')
);

-- ---------------------------------------------------------------------
-- 4. ELEC: recorded election results
-- ---------------------------------------------------------------------

-- One election event: a general election (GE), a state election (SE) in one state,
-- or a by-election date. MECo codes: 'GE-15', 'SE-15', 'BY-ELECTION'.
CREATE TABLE IF NOT EXISTS elec.election (
    election_id     serial PRIMARY KEY,
    election_code   text NOT NULL,                      -- MECo code
    election_type   text NOT NULL CHECK (election_type IN ('GE','SE','BY')),
    state_code      text REFERENCES ref.state(state_code),  -- NULL for a GE
    official_name   text,                               -- e.g. 'PRU-15', 'PRN Sabah ke-17'
    polling_date    date NOT NULL,                      -- main polling day
    dissolution_date date,
    nomination_date date,
    -- what was known about this election, and on which date
    status          text NOT NULL DEFAULT 'scheduled'
                      CHECK (status IN ('scheduled','nomination_closed','completed','cancelled')),
    status_as_of    date NOT NULL DEFAULT current_date,
    notes           text,
    UNIQUE (election_code, state_code, polling_date),
    CONSTRAINT election_nomination_before_polling CHECK (nomination_date IS NULL OR nomination_date <= polling_date),
    CONSTRAINT election_completed_in_past CHECK (status <> 'completed' OR polling_date <= status_as_of),
    CONSTRAINT election_future_not_completed CHECK (status NOT IN ('scheduled','nomination_closed')
        OR polling_date >= status_as_of),
    CONSTRAINT election_nomination_closed_known CHECK (status <> 'nomination_closed'
        OR (nomination_date IS NOT NULL AND nomination_date <= status_as_of))
);
ALTER TABLE geo.polling_centre
    DROP CONSTRAINT IF EXISTS polling_centre_election_fk;
ALTER TABLE geo.polling_centre
    ADD CONSTRAINT polling_centre_election_fk FOREIGN KEY (election_id) REFERENCES elec.election(election_id);

-- One seat contested at one election (or a by-election for one seat).
CREATE TABLE IF NOT EXISTS elec.contest (
    contest_id           serial PRIMARY KEY,
    election_id          integer NOT NULL REFERENCES elec.election(election_id),
    level                text NOT NULL CHECK (level IN ('parlimen','dun')),
    parlimen_id          integer REFERENCES geo.parlimen(parlimen_id),
    dun_id               integer REFERENCES geo.dun(dun_id),
    seat_code            text NOT NULL,                 -- as published, e.g. 'P.001'
    seat_name            text NOT NULL,
    state_code           text NOT NULL REFERENCES ref.state(state_code),
    polling_date         date NOT NULL,                 -- can differ from election date (e.g. postponed polls)
    -- final            result declared (polling held, or won uncontested at an election already held)
    -- nomination_stage won uncontested at nomination; polling day for the election is after status_as_of
    -- pending          contested, result not yet declared: no result figures allowed
    status               text NOT NULL CONSTRAINT contest_status_check
                           CHECK (status IN ('final','nomination_stage','pending','countermanded','void')),
    status_as_of         date NOT NULL DEFAULT current_date,  -- date the status was read from the source
    uncontested          boolean NOT NULL DEFAULT false,
    electorate           integer CHECK (electorate >= 0),
    ballots_issued       integer CHECK (ballots_issued >= 0),
    ballots_unreturned   integer CHECK (ballots_unreturned >= 0),
    votes_rejected       integer CHECK (votes_rejected >= 0),
    votes_valid          integer CHECK (votes_valid >= 0),
    turnout_pct          numeric(6,3) CHECK (turnout_pct BETWEEN 0 AND 100),
    majority             integer CHECK (majority >= 0),
    source_file_id       bigint REFERENCES meta.source_file(file_id),
    CHECK ((level = 'parlimen' AND dun_id IS NULL) OR (level = 'dun' AND parlimen_id IS NULL)),
    UNIQUE (election_id, level, state_code, seat_code, polling_date),
    CONSTRAINT contest_final_not_future CHECK (status <> 'final' OR polling_date <= status_as_of),
    CONSTRAINT contest_nomination_stage_rule CHECK (status <> 'nomination_stage'
        OR (uncontested AND polling_date > status_as_of)),
    CONSTRAINT contest_pending_has_no_results CHECK (status <> 'pending' OR (ballots_issued IS NULL
        AND ballots_unreturned IS NULL AND votes_rejected IS NULL AND votes_valid IS NULL
        AND turnout_pct IS NULL AND majority IS NULL))
);
CREATE INDEX IF NOT EXISTS contest_seat_idx ON elec.contest (level, state_code, seat_code);

CREATE TABLE IF NOT EXISTS elec.candidate (
    candidate_uid   text PRIMARY KEY,                   -- MECo candidate_uid (Crockford base-32)
    full_name       text NOT NULL,
    sex             text CHECK (sex IN ('M','F')),
    ethnicity       text,                               -- aggregate category as published for candidates
    birth_year      integer,                            -- derived from age at contest when consistent
    notes           text
);

-- A candidate standing in a contest.
CREATE TABLE IF NOT EXISTS elec.candidacy (
    candidacy_id     bigserial PRIMARY KEY,
    contest_id       integer NOT NULL REFERENCES elec.contest(contest_id),
    candidate_uid    text NOT NULL REFERENCES elec.candidate(candidate_uid),
    ballot_order     integer NOT NULL CHECK (ballot_order > 0),
    name_on_ballot   text NOT NULL,
    party_on_ballot  text,                              -- symbol/party label used on the ballot
    party_uid        text REFERENCES ref.party(party_uid),
    coalition_uid    text REFERENCES ref.coalition(coalition_uid),
    age_at_contest   integer CHECK (age_at_contest IS NULL OR age_at_contest BETWEEN 18 AND 120),
    votes            integer CHECK (votes >= 0),
    votes_pct        numeric(7,4),
    rank             integer,
    result           text NOT NULL CHECK (result IN ('won','won_uncontested','lost','lost_deposit','pending')),
    is_incumbent     boolean,                           -- derived; NULL until computed
    source_file_id   bigint REFERENCES meta.source_file(file_id),
    UNIQUE (contest_id, candidate_uid),
    UNIQUE (contest_id, ballot_order)
);

-- Raises unless a boundary version may be used for a recorded result on polling_date.
CREATE OR REPLACE FUNCTION geo.assert_version_in_force(what text, v_code text, v_status text,
                                                       v_from date, v_to date, polling_date date)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF v_status = 'proposed' THEN
        RAISE EXCEPTION '% on %: boundary version % is only proposed; recorded results cannot use it',
            what, polling_date, v_code USING ERRCODE = 'check_violation';
    END IF;
    IF v_from IS NOT NULL AND (polling_date < v_from OR (v_to IS NOT NULL AND polling_date > v_to)) THEN
        RAISE EXCEPTION '% on %: boundary version % is in force % to %, not on polling day',
            what, polling_date, v_code, v_from, coalesce(v_to::text, 'now') USING ERRCODE = 'check_violation';
    END IF;
END $$;

-- Contests may only use boundary versions in force on polling day, never proposed maps, and
-- the seat must be in the contest's state. Candidacies must agree with the contest status:
-- pending contests carry no votes (MECo's placeholder zeros must be loaded as NULL).
CREATE OR REPLACE FUNCTION elec.check_contest_boundary() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE v_code text; v_status text; v_from date; v_to date; unit_state text; unit_code text;
BEGIN
    IF NEW.parlimen_id IS NOT NULL THEN
        SELECT b.version_code, b.status, b.effective_from, b.effective_to, p.state_code, p.code
          INTO v_code, v_status, v_from, v_to, unit_state, unit_code
          FROM geo.parlimen p JOIN geo.boundary_version b USING (boundary_version_id)
         WHERE p.parlimen_id = NEW.parlimen_id;
    ELSIF NEW.dun_id IS NOT NULL THEN
        SELECT b.version_code, b.status, b.effective_from, b.effective_to, d.state_code, d.code
          INTO v_code, v_status, v_from, v_to, unit_state, unit_code
          FROM geo.dun d JOIN geo.boundary_version b USING (boundary_version_id)
         WHERE d.dun_id = NEW.dun_id;
    ELSE
        RETURN NEW;
    END IF;
    PERFORM geo.assert_version_in_force('contest ' || NEW.seat_code, v_code, v_status, v_from, v_to,
                                        NEW.polling_date);
    IF unit_state <> NEW.state_code THEN
        RAISE EXCEPTION 'contest % %: seat % is in state %, contest says %', NEW.seat_code, NEW.polling_date,
            unit_code, unit_state, NEW.state_code USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS contest_boundary_chk ON elec.contest;
CREATE TRIGGER contest_boundary_chk BEFORE INSERT OR UPDATE ON elec.contest
    FOR EACH ROW EXECUTE FUNCTION elec.check_contest_boundary();

CREATE OR REPLACE FUNCTION elec.check_candidacy_status() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE c elec.contest;
BEGIN
    SELECT * INTO c FROM elec.contest WHERE contest_id = NEW.contest_id;
    IF c.status = 'pending' AND (NEW.result <> 'pending' OR NEW.votes IS NOT NULL OR NEW.votes_pct IS NOT NULL
                                 OR NEW.rank IS NOT NULL) THEN
        RAISE EXCEPTION 'candidacy % in pending contest %: result must be pending and votes, votes_pct, rank NULL',
            NEW.candidate_uid, c.seat_code USING ERRCODE = 'check_violation';
    END IF;
    IF c.status = 'nomination_stage' AND (NEW.result <> 'won_uncontested' OR NEW.votes IS NOT NULL) THEN
        RAISE EXCEPTION 'candidacy % in nomination-stage contest %: only won_uncontested with no votes',
            NEW.candidate_uid, c.seat_code USING ERRCODE = 'check_violation';
    END IF;
    IF c.status = 'final' AND NEW.result = 'pending' THEN
        RAISE EXCEPTION 'candidacy % in final contest %: result cannot be pending', NEW.candidate_uid, c.seat_code
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.result = 'won_uncontested' AND NOT c.uncontested THEN
        RAISE EXCEPTION 'candidacy %: won_uncontested in contest % that is not marked uncontested',
            NEW.candidate_uid, c.seat_code USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS candidacy_status_chk ON elec.candidacy;
CREATE TRIGGER candidacy_status_chk BEFORE INSERT OR UPDATE ON elec.candidacy
    FOR EACH ROW EXECUTE FUNCTION elec.check_candidacy_status();

-- Party changes, defections and expulsions between elections (curated, with evidence).
CREATE TABLE IF NOT EXISTS elec.party_switch_event (
    event_id        bigserial PRIMARY KEY,
    candidate_uid   text NOT NULL REFERENCES elec.candidate(candidate_uid),
    event_date      date NOT NULL,
    from_party_uid  text REFERENCES ref.party(party_uid),
    to_party_uid    text REFERENCES ref.party(party_uid),
    event_type      text NOT NULL CHECK (event_type IN ('defection','expulsion','resignation','party_merger','declared_independent','other')),
    seat_vacated    boolean,
    evidence_url    text NOT NULL,
    notes           text
);

-- Recorded results by voting stream. Postal and early votes are separate vote_type rows
-- with no polling centre. ONLY official/recorded figures go here.
CREATE TABLE IF NOT EXISTS elec.channel_stats (
    channel_stats_id     bigserial PRIMARY KEY,
    contest_id           integer NOT NULL REFERENCES elec.contest(contest_id),
    vote_type            text NOT NULL CHECK (vote_type IN ('ordinary','postal','early')),
    dm_code              text,                          -- as published
    dm_name              text,
    dm_id                integer REFERENCES geo.polling_district(dm_id),
    pm_name              text,
    saluran_no           integer,
    saluran_id           integer REFERENCES geo.saluran(saluran_id),
    voters_total         integer CHECK (voters_total >= 0),
    ballots_issued       integer CHECK (ballots_issued >= 0),
    ballots_not_returned integer CHECK (ballots_not_returned >= 0),
    votes_rejected       integer CHECK (votes_rejected >= 0),
    votes_valid          integer CHECK (votes_valid >= 0),
    source_file_id       bigint NOT NULL REFERENCES meta.source_file(file_id),
    CHECK (vote_type <> 'ordinary' OR saluran_no IS NOT NULL),
    UNIQUE NULLS NOT DISTINCT (contest_id, vote_type, dm_code, pm_name, saluran_no)
);

-- The recorded DM of a channel row must be in the contest's state and in a DM version in force
-- on polling day (older DMs without maps are rows of their own, older, version).
CREATE OR REPLACE FUNCTION elec.check_channel_dm() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE c_state text; c_date date; v_code text; v_status text; v_from date; v_to date; dm_state text;
BEGIN
    IF NEW.dm_id IS NULL THEN RETURN NEW; END IF;
    SELECT state_code, polling_date INTO c_state, c_date FROM elec.contest WHERE contest_id = NEW.contest_id;
    SELECT b.version_code, b.status, b.effective_from, b.effective_to, m.state_code
      INTO v_code, v_status, v_from, v_to, dm_state
      FROM geo.polling_district m JOIN geo.boundary_version b USING (boundary_version_id)
     WHERE m.dm_id = NEW.dm_id;
    IF dm_state <> c_state THEN
        RAISE EXCEPTION 'channel row %: DM is in state %, contest in %', NEW.dm_code, dm_state, c_state
            USING ERRCODE = 'check_violation';
    END IF;
    PERFORM geo.assert_version_in_force('channel row ' || coalesce(NEW.dm_code, ''), v_code, v_status,
                                        v_from, v_to, c_date);
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS channel_dm_chk ON elec.channel_stats;
CREATE TRIGGER channel_dm_chk BEFORE INSERT OR UPDATE ON elec.channel_stats
    FOR EACH ROW EXECUTE FUNCTION elec.check_channel_dm();

CREATE TABLE IF NOT EXISTS elec.channel_votes (
    channel_stats_id  bigint NOT NULL REFERENCES elec.channel_stats(channel_stats_id),
    candidacy_id      bigint NOT NULL REFERENCES elec.candidacy(candidacy_id),
    votes             integer NOT NULL CHECK (votes >= 0),
    PRIMARY KEY (channel_stats_id, candidacy_id)
);

-- Registered electorate composition, AGGREGATED. No individual records are ever stored.
-- Minimum cell size is enforced so small groups cannot single out a person.
CREATE TABLE IF NOT EXISTS elec.electorate_aggregate (
    election_id              integer NOT NULL REFERENCES elec.election(election_id),
    geo_level                text NOT NULL CHECK (geo_level IN ('state','parlimen','dun','dm','saluran')),
    geo_key                  text NOT NULL,             -- e.g. 'P.001', 'P.001/N.01/001/01/01', '...#3' for saluran
    age_band                 text NOT NULL,             -- '18-20','21-29',..., '70+', or 'all'
    sex                      text NOT NULL CHECK (sex IN ('M','F','all')),
    ethnicity                text NOT NULL,             -- aggregate category or 'all'
    voters                   integer CHECK (voters >= 0),  -- NULL exactly when suppressed
    ethnicity_modelled_share numeric(5,4) CHECK (ethnicity_modelled_share BETWEEN 0 AND 1),
    suppressed               boolean NOT NULL DEFAULT false,  -- true when the true count was below the threshold
                                                              -- (or hidden by secondary suppression)
    source_file_id           bigint REFERENCES meta.source_file(file_id),
    PRIMARY KEY (election_id, geo_level, geo_key, age_band, sex, ethnicity),
    -- Suppressed cells keep NO count (not even the true small value). Published cells need at least
    -- 10 voters, except the unit total row (age_band, sex and ethnicity all 'all').
    CONSTRAINT electorate_aggregate_suppression CHECK (
        (suppressed AND voters IS NULL AND ethnicity_modelled_share IS NULL)
        OR (NOT suppressed AND voters IS NOT NULL
            AND (voters >= 10 OR (age_band = 'all' AND sex = 'all' AND ethnicity = 'all'))))
);
COMMENT ON TABLE elec.electorate_aggregate IS
  'Aggregated voter counts only. Individual voter records, names, IC numbers and addresses must never be loaded into this database.';

-- ---------------------------------------------------------------------
-- 5. STAT: demographic, socioeconomic and economic statistics (long format)
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS stat.indicator (
    indicator_code  text PRIMARY KEY,                   -- e.g. 'hh_income_median'
    name            text NOT NULL,
    domain          text NOT NULL CONSTRAINT indicator_domain_check CHECK (domain IN
                      ('demographic','socioeconomic','economic','geographic','employment',
                       'education','infrastructure','urbanisation')),
    unit            text NOT NULL,                      -- 'RM', 'percent', 'persons_thousand', 'index_2010=100'
    is_nominal      boolean,                            -- money values not adjusted for inflation
    source_id       text REFERENCES meta.data_source(source_id),
    description     text
);

-- One value of one indicator for one place, one reference date and one breakdown.
-- published_at = when the figure first became public (used to stop look-ahead leakage).
CREATE TABLE IF NOT EXISTS stat.observation (
    observation_id       bigserial PRIMARY KEY,
    indicator_code       text NOT NULL REFERENCES stat.indicator(indicator_code),
    geo_level            text NOT NULL CHECK (geo_level IN ('national','state','district','parlimen','dun','dm','grid')),
    geo_key              text NOT NULL,                 -- 'MY', state name, 'P.001', ...
    state_code           text REFERENCES ref.state(state_code),
    boundary_version_id  integer REFERENCES geo.boundary_version(boundary_version_id),
    ref_date             date NOT NULL,                 -- period the figure describes
    ref_period           text NOT NULL CHECK (ref_period IN ('day','week','month','quarter','year','survey')),
    sex                  text NOT NULL DEFAULT 'all',
    age_group            text NOT NULL DEFAULT 'all',
    ethnicity            text NOT NULL DEFAULT 'all',
    breakdown            text NOT NULL DEFAULT 'all',   -- any other dimension (e.g. CPI division, currency)
    value                double precision,              -- NULL = published as missing
    value_status         text NOT NULL DEFAULT 'recorded' CHECK (value_status IN ('recorded','estimated_by_source','modelled_by_project','missing')),
    published_at         date,
    source_file_id       bigint NOT NULL REFERENCES meta.source_file(file_id),
    UNIQUE (indicator_code, geo_level, geo_key, ref_date, sex, age_group, ethnicity, breakdown, source_file_id),
    -- constituency and DM statistics are meaningless without the boundaries they were computed on
    CONSTRAINT observation_electoral_geo_versioned CHECK (geo_level NOT IN ('parlimen','dun','dm')
        OR boundary_version_id IS NOT NULL)
);

CREATE OR REPLACE FUNCTION stat.check_observation_boundary() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE lvl text;
BEGIN
    IF NEW.boundary_version_id IS NULL THEN RETURN NEW; END IF;
    SELECT level INTO lvl FROM geo.boundary_version WHERE boundary_version_id = NEW.boundary_version_id;
    IF NEW.geo_level IN ('parlimen','dun','dm') AND lvl <> NEW.geo_level THEN
        RAISE EXCEPTION 'observation % %: geo_level % but boundary version level %', NEW.indicator_code,
            NEW.geo_key, NEW.geo_level, lvl USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS observation_boundary_chk ON stat.observation;
CREATE TRIGGER observation_boundary_chk BEFORE INSERT OR UPDATE ON stat.observation
    FOR EACH ROW EXECUTE FUNCTION stat.check_observation_boundary();
CREATE INDEX IF NOT EXISTS observation_lookup_idx
    ON stat.observation (indicator_code, geo_level, geo_key, ref_date);

-- ---------------------------------------------------------------------
-- 6. OPINION: published polls (topline only) and sentiment indicators
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS opinion.poll_release (
    poll_id          bigserial PRIMARY KEY,
    pollster         text NOT NULL,
    title            text NOT NULL,
    fieldwork_start  date,
    fieldwork_end    date,
    published_date   date NOT NULL,
    sample_size      integer,
    margin_of_error  numeric(5,2),
    population       text,                              -- e.g. 'registered voters, Peninsular'
    method           text,                              -- e.g. 'CATI'
    source_url       text NOT NULL,
    reliability_note text
);

CREATE TABLE IF NOT EXISTS opinion.poll_value (
    poll_id     bigint NOT NULL REFERENCES opinion.poll_release(poll_id),
    question    text NOT NULL,
    subgroup    text NOT NULL DEFAULT 'all',
    option      text NOT NULL,
    pct         numeric(5,2) NOT NULL CHECK (pct BETWEEN 0 AND 100),
    PRIMARY KEY (poll_id, question, subgroup, option)
);

-- ---------------------------------------------------------------------
-- 7. MODEL: estimates and forecasts (kept apart from recorded data)
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS model.run (
    model_run_id     uuid PRIMARY KEY,
    model_name       text NOT NULL,
    model_version    text NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now(),
    training_cutoff  date NOT NULL,                     -- no input published after this date may be used
    target_election  text,
    code_commit      text,
    params           jsonb,
    notes            text
);

-- Modelled channel-level estimates. Recorded results never go here.
CREATE TABLE IF NOT EXISTS model.channel_estimate (
    estimate_id      bigserial PRIMARY KEY,
    model_run_id     uuid NOT NULL REFERENCES model.run(model_run_id),
    contest_id       integer NOT NULL REFERENCES elec.contest(contest_id),
    dm_id            integer REFERENCES geo.polling_district(dm_id),
    saluran_no       integer,
    party_uid        text REFERENCES ref.party(party_uid),
    est_vote_share   numeric(7,4),
    est_lower        numeric(7,4),
    est_upper        numeric(7,4),
    UNIQUE NULLS NOT DISTINCT (model_run_id, contest_id, dm_id, saluran_no, party_uid)
);

CREATE TABLE IF NOT EXISTS model.seat_forecast (
    forecast_id      bigserial PRIMARY KEY,
    model_run_id     uuid NOT NULL REFERENCES model.run(model_run_id),
    level            text NOT NULL CHECK (level IN ('parlimen','dun')),
    seat_key         text NOT NULL,
    party_uid        text,
    coalition_uid    text,
    vote_share_mean  numeric(7,4),
    vote_share_p05   numeric(7,4),
    vote_share_p95   numeric(7,4),
    win_probability  numeric(6,5) CHECK (win_probability BETWEEN 0 AND 1),
    turnout_mean     numeric(6,3),
    UNIQUE NULLS NOT DISTINCT (model_run_id, level, seat_key, party_uid, coalition_uid)
);

-- ---------------------------------------------------------------------
-- 8. VIEWS
-- ---------------------------------------------------------------------

CREATE OR REPLACE VIEW elec.v_candidate_results AS
SELECT e.election_code, e.election_type, c.state_code, c.level, c.seat_code, c.seat_name,
       c.polling_date, c.status AS contest_status, cd.ballot_order, cand.full_name,
       cd.party_uid, cd.coalition_uid, cd.votes, cd.votes_pct, cd.rank, cd.result,
       c.electorate, c.turnout_pct, c.majority, sf.url AS source_url, sf.downloaded_at
FROM elec.candidacy cd
JOIN elec.contest c   ON c.contest_id = cd.contest_id
JOIN elec.election e  ON e.election_id = c.election_id
JOIN elec.candidate cand ON cand.candidate_uid = cd.candidate_uid
LEFT JOIN meta.source_file sf ON sf.file_id = cd.source_file_id;

-- Contests where candidate votes do not add up to recorded valid votes.
CREATE OR REPLACE VIEW elec.v_contest_vote_reconciliation AS
SELECT c.contest_id, c.seat_code, c.polling_date, c.votes_valid,
       sum(cd.votes) AS candidate_votes_sum,
       sum(cd.votes) - c.votes_valid AS difference
FROM elec.contest c
JOIN elec.candidacy cd ON cd.contest_id = c.contest_id
WHERE c.status = 'final' AND NOT c.uncontested
GROUP BY c.contest_id, c.seat_code, c.polling_date, c.votes_valid
HAVING c.votes_valid IS NOT NULL AND sum(cd.votes) <> c.votes_valid;

-- Latest verified file per source.
CREATE OR REPLACE VIEW meta.v_latest_file AS
SELECT DISTINCT ON (source_id) *
FROM meta.source_file
WHERE validation_status IN ('passed','warning')
ORDER BY source_id, downloaded_at DESC;

-- Statistics that were public on or before a given date (use for leakage-safe features):
--   SELECT * FROM stat.available_as_of('2018-05-09');
CREATE OR REPLACE FUNCTION stat.available_as_of(cutoff date)
RETURNS SETOF stat.observation
LANGUAGE sql STABLE AS $$
    SELECT * FROM stat.observation
    WHERE published_at IS NOT NULL AND published_at <= cutoff;
$$;

-- ---------------------------------------------------------------------
-- 9. ELECTION STATUS AND LEAKAGE-SAFE ACCESS (0.2.0)
-- ---------------------------------------------------------------------

-- Completed results only (status final). Pending and nomination-stage rows never appear here.
CREATE OR REPLACE VIEW elec.v_completed_results AS
SELECT * FROM elec.v_candidate_results WHERE contest_status = 'final';

-- Seats decided at nomination whose polling day is still ahead (nomination-stage facts).
CREATE OR REPLACE VIEW elec.v_nomination_stage AS
SELECT c.contest_id, e.election_code, c.state_code, c.level, c.seat_code, c.seat_name, c.polling_date,
       e.nomination_date, c.status_as_of, cd.candidate_uid, cd.party_uid, cd.coalition_uid
FROM elec.contest c
JOIN elec.election e ON e.election_id = c.election_id
JOIN elec.candidacy cd ON cd.contest_id = c.contest_id
WHERE c.status = 'nomination_stage';

-- Contests whose status is out of date: polling day has passed since the status was recorded.
CREATE OR REPLACE VIEW elec.v_stale_status AS
SELECT contest_id, seat_code, state_code, polling_date, status, status_as_of
FROM elec.contest
WHERE status IN ('pending','nomination_stage') AND polling_date <= current_date;

-- Candidate results that were public BEFORE a prediction cutoff (results are declared on polling night,
-- so a contest counts only if polling_date < cutoff). Use this, never the raw tables, to build training data:
--   SELECT * FROM elec.results_available_as_of('2022-11-19');
CREATE OR REPLACE FUNCTION elec.results_available_as_of(cutoff date)
RETURNS SETOF elec.v_candidate_results
LANGUAGE sql STABLE AS $$
    SELECT * FROM elec.v_candidate_results
    WHERE contest_status = 'final' AND polling_date < cutoff;
$$;

-- Accepted DM crosswalk links only. Nothing proposed or rejected is ever used.
CREATE OR REPLACE VIEW geo.v_dm_crosswalk_accepted AS
SELECT * FROM geo.dm_crosswalk WHERE review_status = 'accepted';

-- Every geographic integrity problem that a constraint cannot catch on its own, including rows
-- loaded before 0.2.0. An empty result means the boundary data is consistent.
CREATE OR REPLACE VIEW geo.v_boundary_integrity_issues AS
-- DUN linked to a parliament seat outside its parent version or state
SELECT 'dun_parlimen_version_mismatch'::text AS issue, 'geo.dun'::text AS table_name,
       d.dun_id::text AS record_id,
       format('DUN %s (%s) -> %s (%s)', d.code, bd.version_code, p.code, bp.version_code) AS detail
FROM geo.dun d
JOIN geo.boundary_version bd ON bd.boundary_version_id = d.boundary_version_id
JOIN geo.parlimen p ON p.parlimen_id = d.parlimen_id
JOIN geo.boundary_version bp ON bp.boundary_version_id = p.boundary_version_id
WHERE bd.parent_boundary_version_id IS DISTINCT FROM p.boundary_version_id OR p.state_code <> d.state_code
UNION ALL
-- DM linked to a DUN of another version or state, or disagreeing with the DUN's parliament seat
SELECT 'dm_dun_version_mismatch', 'geo.polling_district', m.dm_id::text,
       format('DM %s (%s) -> DUN %s (%s)', m.code_dm, bm.version_code, d.code, bd.version_code)
FROM geo.polling_district m
JOIN geo.boundary_version bm ON bm.boundary_version_id = m.boundary_version_id
JOIN geo.dun d ON d.dun_id = m.dun_id
JOIN geo.boundary_version bd ON bd.boundary_version_id = d.boundary_version_id
WHERE bm.parent_boundary_version_id IS DISTINCT FROM d.boundary_version_id OR d.state_code <> m.state_code
   OR (m.parlimen_id IS NOT NULL AND d.parlimen_id IS NOT NULL AND m.parlimen_id <> d.parlimen_id)
UNION ALL
-- unit in a version of the wrong level or region (only possible for rows loaded before 0.2.0)
SELECT 'unit_version_level_or_region', 'geo.' || t.tbl, t.id::text,
       format('%s %s is in version %s (level %s, region %s)', t.tbl, t.code, b.version_code, b.level, b.region)
FROM (SELECT 'parlimen' AS tbl, parlimen_id AS id, code, boundary_version_id, state_code, 'parlimen' AS want FROM geo.parlimen
      UNION ALL SELECT 'dun', dun_id, code, boundary_version_id, state_code, 'dun' FROM geo.dun
      UNION ALL SELECT 'polling_district', dm_id, code_dm, boundary_version_id, state_code, 'dm' FROM geo.polling_district) t
JOIN geo.boundary_version b ON b.boundary_version_id = t.boundary_version_id
JOIN ref.state s ON s.state_code = t.state_code
WHERE b.level <> t.want OR b.region <> s.region
UNION ALL
-- contest on a proposed version, or on a version not in force on polling day
SELECT CASE WHEN b.status = 'proposed' THEN 'contest_on_proposed_boundaries'
            WHEN b.effective_from IS NULL THEN 'contest_boundary_dates_unknown'
            ELSE 'contest_boundary_not_in_force' END,
       'elec.contest', c.contest_id::text,
       format('%s %s on %s (in force %s to %s)', c.seat_code, c.polling_date, b.version_code,
              b.effective_from, coalesce(b.effective_to::text, 'now'))
FROM elec.contest c
LEFT JOIN geo.parlimen p ON p.parlimen_id = c.parlimen_id
LEFT JOIN geo.dun d ON d.dun_id = c.dun_id
JOIN geo.boundary_version b ON b.boundary_version_id = coalesce(p.boundary_version_id, d.boundary_version_id)
WHERE b.status = 'proposed' OR b.effective_from IS NULL
   OR c.polling_date < b.effective_from OR (b.effective_to IS NOT NULL AND c.polling_date > b.effective_to)
UNION ALL
-- recorded channel rows pointing at a DM version not in force on polling day
SELECT 'channel_dm_not_in_force', 'elec.channel_stats', cs.channel_stats_id::text,
       format('%s on %s uses %s', cs.dm_code, c.polling_date, b.version_code)
FROM elec.channel_stats cs
JOIN elec.contest c ON c.contest_id = cs.contest_id
JOIN geo.polling_district m ON m.dm_id = cs.dm_id
JOIN geo.boundary_version b ON b.boundary_version_id = m.boundary_version_id
WHERE b.status = 'proposed' OR (b.effective_from IS NOT NULL AND (c.polling_date < b.effective_from
      OR (b.effective_to IS NOT NULL AND c.polling_date > b.effective_to)))
UNION ALL
-- accepted crosswalk weights from one DM into one target version must add up to 1
SELECT 'dm_crosswalk_weights_not_1', 'geo.dm_crosswalk', x.from_dm_id::text,
       format('weights into version %s sum to %s', x.to_boundary_version_id, sum(x.weight))
FROM geo.dm_crosswalk x
WHERE x.review_status = 'accepted'
GROUP BY x.from_dm_id, x.to_boundary_version_id
HAVING abs(sum(x.weight) - 1) > 0.000001
UNION ALL
-- crosswalk links still waiting for review (they are not used until accepted)
SELECT 'dm_crosswalk_unreviewed', 'geo.dm_crosswalk', x.from_dm_id::text || '->' || x.to_dm_id::text,
       format('%s link, confidence %s', x.match_method, x.confidence)
FROM geo.dm_crosswalk x
WHERE x.review_status = 'proposed'
UNION ALL
-- constituency statistics without a boundary version, or with one of another level
SELECT 'observation_boundary_version', 'stat.observation', o.observation_id::text,
       format('%s %s %s', o.indicator_code, o.geo_level, o.geo_key)
FROM stat.observation o
LEFT JOIN geo.boundary_version b ON b.boundary_version_id = o.boundary_version_id
WHERE o.geo_level IN ('parlimen','dun','dm') AND (b.boundary_version_id IS NULL OR b.level <> o.geo_level);
