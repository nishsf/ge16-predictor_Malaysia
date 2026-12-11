# Changelog

## Unreleased (11 Dec 2026)

- **New:** the Model Consensus & Disagreement page and report 07, on why ML models lean to PH and swing models to PN. Neither lean has enough evidence behind it.
- **Tested and rejected:** whether the sitting MP stands again. Parties did better where they did, but it improves forecasts too little. See the Machine Learning Centre.
- **Fixed:** a fresh copy of the project could not run, because the processed tables were never in git and no script made them. `python -m demo.src.build` now does, and the research pipeline runs it first.
- **Fixed:** the README called some required downloads optional.
- **Fixed:** rerunning an unchanged analysis rewrote results files with rounding noise.
- Forecast unchanged.

## Engine 0.8.0 (10 Dec 2026): pact elections

- **Tested and rejected:** correcting state elections fought under a pact. The seat forecast is unchanged.
- **Correction to 0.7.0:** its advice leaned towards using state elections. They overstated BN in all 32 Johor and Melaka seats before GE15, so the advice is now not to.

## Engine 0.7.0 (10 Dec 2026): four further studies

- **Changed:** chances of winning and seat ranges now use heavy-tailed errors, so ranges are wider. The seat forecast is unchanged.
- **New:** tests of state elections and by-elections, spatial regression, turnout error breakdown, and report 06.

## Engine 0.6.0 (10 Dec 2026): research platform

- **Models:** 13 for vote share, 6 for the chance of winning, 9 for turnout, all tested on GE13, GE14 and GE15. GE11 added as training history.
- **Rejected input:** national vote share. It let models memorise blocs.
- **Saved models** with checksums, an append-only experiment history, and a command that checks they give the same forecast.
- **Living conditions:** data layer, statistics and page.
- **Explainability, geographic, data, reports and methodology pages.** Scenarios gain single-seat swings, other models as a baseline, and a sensitivity chart.
- **Data:** processed tables shown to follow exactly from raw; 108 validation checks; Sabah and Sarawak boundary overlap measured. Seats sharing under 75% of their land there are now left out of training.
- **Changed results:** ML backtest scores differ from 0.5.0 because of the training changes above. The GE16 seat forecast is unchanged.

## 0.2.0 (8 Dec 2026): patch of stage 1 after technical review

This version patches 0.1.0. The project structure is unchanged, raw files are never touched, and no machine-learning code was added. Collector, config and schema versions are all 0.2.0.

### 1. Manual source provenance (`data_collector.py`)

- **New: `read_sources_csv()`** reads and validates `data/manual_inbox/SOURCES.csv`. The header stays the same as 0.1.0 (`source_id,filename,page_or_file_url,downloaded_on_YYYY-MM-DD,notes`), and a UTF-8 BOM from Excel is accepted. Each line is checked for:
  - a non-empty `source_id`, with a warning if it is not in `config.yaml`
  - a bare file name, not a path
  - an `http(s)` URL that does not match a privacy block pattern
  - a strict `YYYY-MM-DD` date that is a real calendar date, not in the future and not before 1990
  - conflicting duplicate lines for the same file (identical duplicates are harmless)
- **Changed: `register_manual()`** looks up every inbox file in SOURCES.csv by `(source_id, filename)`.
  - A file with no line, or with an invalid line, is **not registered**. Its status is `failed` and the message says exactly which line to add. You can switch this off with `settings.require_manual_provenance: false`, but that is not recommended.
  - The manifest entry and the `.meta.json` now record `original_source_url`, `source_downloaded_on`, `provenance_notes`, `sources_csv_line`, `sources_csv_sha256` and `provenance_status`. `url` is set to the original source URL, and `acquisition` is `manual`.
  - Validation uses the download date from SOURCES.csv as the file's as-of date.
  - The `.meta.json` of a manual file is now made read-only, as it already was for downloads.
- **New: provenance backfill for files registered by 0.1.0.** When an already-registered file gets a valid SOURCES.csv line, the collector writes a sidecar `<file>.provenance.json` and appends a `provenance_added` event to the manifest. The original `.meta.json` stays read-only and unchanged.
- **Changed: `register_in_db()`**
  - Writes the new provenance columns and `final_url` to `meta.source_file`.
  - Merges `provenance_added` events into earlier records. `ON CONFLICT … DO UPDATE` only fills columns that are still NULL, so existing values are never overwritten.
  - Skips manual files that still have no provenance (with a warning), because the database refuses them.
  - Fills the new `audit_checked_on` and `audit_evidence` columns of `meta.data_source`.
- **New CLI option `--check-sources-csv`** validates SOURCES.csv and exits with code 1 if any line is invalid.

### 2. Candidate age missing values

- `check_meco_ballots()` no longer uses `(df["age"] < 0).mean()`. The new helper `candidate_age_missing()` counts missing ages with `df["age"].isna()`.
- **Why it also counts negative ages:** in the real MECo file (`consol_ballots.parquet`, SHA-256 `e1edae1c…`, re-downloaded today), `age` is an integer column with **no NaN at all**. Unknown age is coded as `-1` in 7,233 of 27,212 rows (26.58%). Using `isna()` alone would report 0% missing on the real data. So the report now has three numbers:
  - `candidate_age_missing_share`: NaN **or** negative, counted once (real file: 0.2658)
  - `candidate_age_nan_share`: real NaN only (real file: 0.0)
  - `candidate_age_negative_code_share`: the `-1` code (real file: 0.2658)
- There are tests with real `NaN`/`None` ages, and with a mix of NaN and `-1`.

### 3. Geographic integrity (`sql/schema.sql`)

- `geo.boundary_version`:
  - New `parent_boundary_version_id`: a DUN version points to its parlimen version, and a DM version to its DUN version (or to a parlimen version where there is no DUN).
  - A trigger checks that the parent is one level up and in the same region.
  - New constraints:
    - `UNIQUE (boundary_version_id, level, region)`, the target of the new composite foreign keys
    - a parlimen version cannot have a parent, and no version can be its own parent
    - **a proposed version cannot have effective dates**
    - **an exclusion constraint (btree_gist): two versions of the same region and level can never be in force on the same day**
- `geo.parlimen`, `geo.dun`, `geo.polling_district`:
  - New columns `bv_level`, a fixed value per table, and `region`, filled from `ref.state` by a trigger.
  - **Composite foreign keys** `(boundary_version_id, bv_level, region) → boundary_version` and `(state_code, region) → ref.state`. A DUN can no longer be put in a parlimen version, and a Sabah seat can no longer be put in a Peninsular version.
- Trigger `geo.check_unit_hierarchy()`:
  - A DUN's parliament seat must belong to the DUN version's parent version and to the same state.
  - A DM's DUN and parliament seat must be in the matching parent versions, in the same state, and agree with each other.
- `elec.contest` trigger: a contest's seat must be in the contest's state, on a boundary version that is not `proposed` and is in force on polling day (when the dates are known).
- `elec.channel_stats` trigger: the same rule for the recorded DM.
- `stat.observation`:
  - Parliament, DUN and DM statistics must carry a `boundary_version_id`.
  - A trigger checks that the version's level matches `geo_level`.
- **Crosswalks are never silently assigned:**
  - `geo.dm_crosswalk` has new columns `from/to_boundary_version_id` (filled and checked by a trigger), `review_status` (default `proposed`), `reviewed_by`, `reviewed_at`, `evidence` and `created_at`.
  - A link must join two different versions in the same state.
  - Fuzzy, spatial and manual links need evidence.
  - `accepted` needs a reviewer and a review time.
  - Only `geo.v_dm_crosswalk_accepted` is meant to be used.
  - `geo.unit_crosswalk` gets the same review columns, and its keys must name their version (`version:key`).
- **New view `geo.v_boundary_integrity_issues`** lists everything a constraint cannot catch on its own:
  - version mismatches in rows loaded before 0.2.0
  - contests on proposed versions, on versions not in force, or on versions with unknown dates
  - channel rows on DM versions not in force
  - accepted crosswalk weights that do not add up to 1
  - unreviewed links
  - constituency statistics without a version

### 4. Privacy

- **Redirects:** `Http` now follows redirects itself (`allow_redirects=False`, at most `settings.max_redirects`, default 10). It checks **every hop and the final URL against `blocked_url_patterns` before requesting it**. A blocked hop raises `BlockedURLError`, so no byte is written and nothing is requested from the blocked URL. The run records a `blocked` manifest event with the redirect chain.
  - The same check is used for dataset pages (`resolve_page`) and for `--probe`, which shows `BLOCKED`.
  - Downloads now record `final_url` and `redirect_chain`.
- **Small cells:** in `elec.electorate_aggregate`, `voters` can now be NULL. The new constraint `electorate_aggregate_suppression` requires:
  - `suppressed = TRUE` → `voters IS NULL` and `ethnicity_modelled_share IS NULL`, so the true small count cannot be kept
  - `suppressed = FALSE` → `voters IS NOT NULL` and `voters >= 10`, except the total row (`age_band = sex = ethnicity = 'all'`)
- **New helpers `suppress_small_cells()` and `electorate_violations()`**:
  - `suppress_small_cells()` replaces small counts with NA and does basic secondary suppression. When exactly one cell of a breakdown is hidden, the next smallest is hidden too, so the hidden cell cannot be worked out by subtracting from the total.
  - `electorate_violations()` checks a table against the same rule as the database.
  - Its output is tested against the real database constraint.
- `meta.source_file` refuses any `url`, `final_url` or `original_source_url` that matches the voter-roll patterns.

### 5. Link resolver

- `choose_link()` now always enforces `match_tokens`, **including when the page has only one link**. If that lone link does not carry the tokens, the source fails with "the only link on the page does not contain all of …".
- Tokens are matched as whole tokens in the **file name only**, never in the folder. So `ge1` does not match `ge15_ballots`, and `results` is not satisfied by `/results_headline/`.
- Two or more matches are refused as ambiguous. With no tokens, only a single link is accepted.
- `load_config()` now requires at least one `match_token` for every `resolve_page` source. All 155 existing ones already had them.

### 6. Future elections and temporal leakage

- New record status, judged against an as-of date by `classify_meco_records()`:
  - `completed`: polling on or before the as-of date with a final result, including uncontested seats at past elections
  - `nomination_stage`: won uncontested at nomination, with polling after the as-of date. These are kept, but are **not** treated as polling results.
  - `pending`: MECo `result = 'pending'`. The file stores **placeholder `votes = 0`**, which must never be read as results.
  - `invalid_future_result`: a won or lost result dated after the as-of date. This is an error.
- `check_meco_ballots()`:
  - reports row and contest counts by status
  - errors on future-dated final results
  - warns about pending and nomination-stage records, and about pending contests whose polling day has passed (a stale file)
- `validate_file(..., as_of=)` receives the download date: the download time for downloads, and the SOURCES.csv date for manual files.
- New helpers:
  - `split_meco_results(df, as_of)`
  - `training_records(df, cutoff)`: only completed contests polled **before** the cutoff; pending and nomination-stage rows are always excluded
  - `nomination_records(df, cutoff, nomination_dates)`: uncontested facts are used only when their nomination date is known and before the cutoff
  - `assert_no_leakage(df, cutoff)`
- **New CLI option `--split-results --as-of YYYY-MM-DD`** writes `data/interim/meco_status/<as_of>/{completed,nomination_stage,pending}.parquet` and `summary.json` (source SHA-256 and counts). The raw file is not changed.
- Database:
  - `elec.election.status` (`scheduled`, `nomination_closed`, `completed`, `cancelled`) and `status_as_of`, with checks: completed needs polling day on or before `status_as_of`; scheduled and nomination_closed need it on or after; nomination_closed needs a known nomination date.
  - `elec.contest.status` adds `nomination_stage`, plus `status_as_of`, with checks:
    - `final` cannot be dated after `status_as_of`
    - `nomination_stage` must be uncontested with polling still ahead
    - `pending` cannot carry turnout, valid votes or other result figures
  - A trigger on `elec.candidacy` keeps candidacies consistent with the contest status. Candidates in pending contests have NULL `votes`, `votes_pct` and `rank`.
  - New views and function:
    - `elec.v_completed_results`
    - `elec.v_nomination_stage`
    - `elec.v_stale_status` (pending or nomination-stage contests whose polling day has passed)
    - **`elec.results_available_as_of(cutoff)`**: final results with `polling_date < cutoff` only
- Real MECo file as of 8 Dec 2026: 10,120 completed contests (27,044 rows), 29 nomination-stage seats (Sarawak SE-13, uncontested) and 53 pending contests (139 rows, polling 12 Dec 2026).

### 7. Data source coverage (`config.yaml`)

- Sources: 174 → **208**. All 34 new entries are marked `added_in: 0.2.0` and have `audit_checked_on` and `audit_evidence`.
- Audit statuses are defined in the config header and enforced by `load_config()`:
  - `http` needs V1 or V2
  - `U` must be `manual`
  - the categories are validated
- New categories: `economic` 12, `employment` 4, `education` 4, `infrastructure` 6, `urbanisation` 2, `opinion` 2. There are also 2 new `demographic` and 2 new `socioeconomic` sources.
- **27 V2 sources.**
  - 22 were upgraded today. Their dataset pages were read on 8 Dec 2026 with a web page fetch, and the parquet links were copied from the pages. Some fetches were served from a cache dated 5 to 8 Dec, which is noted per source.
  - 5 are V2 from the 7 Dec audit.
  - None of the 27 has been downloaded yet, because the cloud machine is blocked from `*.gov.my`.
- **3 V3** (page or coverage confirmed, file not read): GHSL Degree of Urbanisation, Merdeka Center toplines, and the minimum wage orders.
- **4 U**, never downloaded automatically: BNM OPR API endpoints, OpenStreetMap/Geofabrik, the WorldPop Malaysia file, and other pollsters.
- Gaps that are still open:
  - urban/rural share, adult education attainment, household size and B40/M40/T20 shares are not published at parliament or DUN level in the open catalogue (Census 2020 publications only)
  - no road-length dataset was found
  - polls exist only as toplines
  - PriceCatcher was left out because its files are monthly and need a month list

### Other fixes found while patching

- `validate_file()` no longer crashes the run on a corrupt or mislabelled file, such as a truncated XLSX/ZIP. It now fails validation with a clear message.
- `--probe` reports blocked URLs instead of fetching them.

### Schema bookkeeping

- New table `meta.schema_migration`.
- New migration `sql/migrations/002_v0_2_0.sql`: one transaction, idempotent, tested.
- `meta.data_source.category` and `stat.indicator.domain` accept the new categories. `meta.data_source.audit_status` is restricted to V1, V2, V3 and U.

### Tests

- `tests/test_collector.py`: all 9 original tests are kept. One test was changed: the manual registration test now writes its SOURCES.csv line first, because manual files without provenance are refused by design.
- New `tests/test_patch_020.py`: 36 offline tests covering findings 1 to 7.
- New `tests/test_schema_db.py`: 16 PostgreSQL tests. They are skipped unless `GE16_TEST_DSN` is set.
- Result on 8 Dec 2026: **61 passed** (PostgreSQL 16.16, PostGIS 3.4.2, Python 3.13). Without a database: 45 passed, 16 skipped.
