# Malaysia GE16 Predictor

Forecasting and research on Malaysian general elections, built from public data. It tests itself on past elections and says plainly what it cannot know.

**What it found:** across GE13, GE14 and GE15, none of 12 alternatives picked seat winners better than repeating the last result (74.9% correct). So the GE16 seat forecast repeats GE15, and the useful parts are the uncertainty, the close seats and the research.

## Run everything

```powershell
python -m venv ..\.venv                                         # first time only
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r demo/requirements.txt         #    or -r demo/requirements.lock.txt for the exact versions used
python data_collector.py --priority P1 P2                       # 1. download the data (first time only, up to an hour)
python -m demo.src.research.run                                 # 2. every analysis and model, about 2 minutes
python -m pytest -q                                             # 3. check it
streamlit run demo/app.py                                       # 4. open the app
```

`python -m demo.src.research.run --help` lists the stages, which can be run one at a time.

| Read | For |
|---|---|
| [How it works](docs/methodology/METHODOLOGY.md) | Method, tests and limits |
| [Model cards](docs/model_cards/MODEL_CARDS.md) | What each model is for, and how well it did |
| [Project audit](docs/PROJECT_AUDIT.md) | What works, what does not, and the evidence |
| [Backlog](docs/BACKLOG.md) | What is left, and what is blocking it |
| [Data dictionary](docs/data_dictionary/) | Every source, variable and model input |
| [Contributing](CONTRIBUTING.md) | How to help |

`docs/data_dictionary/` is written by the pipeline. The forecasting code is in `demo/`; [demo/README.md](demo/README.md) describes it. The rest of this file covers the data collector and database.

## Licence

[MIT](LICENSE). It does not cover the source data, which keeps its publishers' licences: most is CC0 (ElectionData.MY), and the rest is listed in `config.yaml`. The data is not in the repository; the collector downloads it.

---

# Data collector and database (stage 1, version 0.2.0)

This folder holds stage 1 of the GE16 Predictor:

- a PostgreSQL and PostGIS schema for election results, boundaries, statistics and source tracking
- a Python collector that downloads open data, keeps every raw file unchanged, records where each file came from, and checks each file before accepting it

The collector itself trains no model. Version 0.2.0 patches 0.1.0 after the technical review; every change is listed in [CHANGELOG.md](CHANGELOG.md).

```
ge16-predictor/
├── README.md              this file
├── CHANGELOG.md           what changed in 0.2.0 and why
├── requirements.txt       Python packages
├── config.yaml            the 208 data sources and the collector's settings
├── data_collector.py      the collector
├── sql/schema.sql         the database schema for a NEW database (PostgreSQL 15+ with PostGIS 3+)
├── sql/migrations/002_v0_2_0.sql   upgrades an existing 0.1.0 database to 0.2.0
├── tests/                 test_collector.py, test_patch_020.py (offline), test_schema_db.py (needs PostgreSQL)
├── data/                  created on the first run
│   ├── raw/<source_id>/<UTC time>/<file>   original files, read-only, never overwritten
│   ├── raw/_manifest.jsonl                 append-only record of every download
│   ├── manual_inbox/<source_id>/           where you put files you downloaded by hand
│   ├── manual_inbox/SOURCES.csv            one line per manual file: URL, download date, notes (required)
│   ├── interim/meco_status/<as_of>/        completed / nomination_stage / pending split (--split-results)
│   ├── interim/  processed/                for cleaned data (later stages)
└── logs/                  one log file, one summary CSV and an optional probe report per run
```

## 1. What has been tested, and how

Version 0.2.0 was tested on 8 Dec 2026 on a cloud machine. That machine's network blocks Malaysian government sites and ElectionData.MY, so those sources still need their first real run on your computer.

| What | Result |
|---|---|
| Automated tests (`python -m pytest -v`) with a test database | **61 passed**: 9 original, 36 new offline tests, and 16 database tests on PostgreSQL 16.16 with PostGIS 3.4.2 |
| Automated tests without a database | 45 passed, 16 skipped (the database tests need `GE16_TEST_DSN`) |
| `sql/schema.sql` on a new database | Loads without errors and can be run again safely. It creates 43 tables and views in 7 schemas. |
| `sql/migrations/002_v0_2_0.sql` on a 0.1.0 database | Tested on a 0.1.0 database with sample rows: boundaries, contests, a pending contest, an uncontested future contest, suppressed electorate cells, a manual file without provenance, and an unreviewed crosswalk. Afterwards, the tables, columns, constraints, triggers, functions, views and indexes match a new 0.2.0 build. The only differences are two constraints left NOT VALID on purpose until the sample data is fixed. Running it a second time changes nothing. All 16 database tests also pass on an empty database that was migrated from 0.1.0. |
| MECo results, GitHub mirror (`meco_ballots_github`) | **Downloaded again and verified** with 0.2.0: 968,537 bytes, SHA-256 `e1edae1ce72c…` (unchanged), 27,212 rows. As of 8 Dec 2026: 10,120 completed contests, 29 Sarawak seats won uncontested at nomination (kept as nomination-stage), and 53 pending contests (polling 12 Dec 2026). Candidate age is missing for 26.58% of rows: the file codes it as -1 and has no NaN. |
| `--split-results --as-of 2026-12-08` | Wrote the three parquet files and `summary.json` with the source SHA-256 |
| Manual file + `SOURCES.csv` + `--register-db` | A file without a SOURCES.csv line was refused. A line with a `08/12/2026` date was rejected by `--check-sources-csv`. After the date was corrected, the file was registered, and PostgreSQL stored its original URL, download date and notes. |
| ElectionData.MY, OpenDOSM, data.gov.my, SPR | **Not downloaded.** The cloud network refuses these hosts. The 22 dataset pages added or upgraded to V2 in 0.2.0 were read with a web page fetch, not downloaded. |

Every source other than MECo has not yet been downloaded by anyone using this code. Your first run is that test, and the summary CSV tells you exactly what succeeded.

## 2. One-time setup on your computer (Windows with VS Code)

On macOS or Linux, the commands are the same except where noted.

1. **Install Python 3.10 or newer** from python.org. On Windows, tick "Add python.exe to PATH" during install.
2. **Install VS Code** and its Python extension.
3. **Put this folder** somewhere simple, such as `C:\ge16-predictor`, and open it in VS Code (File > Open Folder).
4. **Open a terminal** in VS Code (Terminal > New Terminal) and create a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.
5. **Check the install:**

   ```powershell
   python -m pytest -q                 # expect: 45 passed, 16 skipped (16 database tests need GE16_TEST_DSN, section 7)
   python data_collector.py --list     # lists all 208 sources
   ```

## 3. Run the collector

```powershell
# 1) Check which source sites your network can reach (downloads nothing)
python data_collector.py --probe

# 2) Download every P1 source (the default)
python data_collector.py

# 3) Optional: more sources
python data_collector.py --priority P1 P2        # adds state-election saluran results, Gini, expenditure, labour force
python data_collector.py --only dosm_hh_income_dun boundary_peninsular_2018_dm
python data_collector.py --all

# See which links would be used, without downloading
python data_collector.py --dry-run

# After saluran files are downloaded: compare saluran totals with seat-level results
python data_collector.py --crosscheck

# Check data/manual_inbox/SOURCES.csv before registering manual files
python data_collector.py --check-sources-csv

# Split MECo results into completed / nomination-stage / pending, as of a date (default: today)
python data_collector.py --split-results --as-of 2026-12-08
```

Each run prints a summary and writes:

- `logs/collector_<time>.log`: the full log
- `logs/run_<time>_summary.csv`: one row per file, with its status, validation result, row count, SHA-256, raw path and URL

The exit code is 0 when everything succeeded, 1 when any source failed, and 2 when database registration failed.

**How to read the statuses**

- `downloaded (passed)`: the file was downloaded and passed every check.
- `downloaded (warning)`: the file was downloaded and the checks passed, with notes, such as pending contests.
- `downloaded (failed)`: the file was kept for inspection but failed validation, for example because a column is missing or the server sent an HTML error page instead of data. Don't use it.
- `unchanged`: the file is identical to the last accepted download, so no new copy was kept.
- `failed`: the download did not happen. The message says why.
- `skipped`: either a manual source with an empty inbox, or a URL (or a redirect) blocked by the privacy rule.
- `failed` for a manual source: usually a file with no valid line in `SOURCES.csv`. The message gives the line to add.

Only a `downloaded (passed)` or `downloaded (warning)` row means the file has been downloaded and verified.

## 4. How sources are found (no guessed URLs)

Each source in `config.yaml` uses one of three methods:

- `http`: downloads a URL that was read from the dataset's own page during the audit (audit status V1 or V2).
- `resolve_page`: opens the dataset's page, finds links that match `link_pattern`, and keeps the one whose **file name** contains every `match_tokens` value as a whole token (`ge1` does not match `ge15`). The tokens are checked even when the page has only one link. If no single link matches, the source fails and the log lists the links that were found. Nothing is guessed. To fix a failure, adjust `match_tokens` or `link_pattern` in `config.yaml` using the links shown in the log.
- `manual`: for sources with no stable download link (SPR, curated tables, sources that are not verified).

Every source has an audit status, which `load_config` enforces:

| Status | Meaning | Allowed methods |
|---|---|---|
| V1 | file downloaded and inspected by the project | http |
| V2 | dataset page read and download URL copied from it; file not yet downloaded | http |
| V3 | source and page or catalogue entry confirmed; file URL not read | resolve_page, manual |
| U | not verified | manual only (never downloaded automatically) |

Sources added in 0.2.0 also record `audit_checked_on` and `audit_evidence`.

The data.gov.my API allows only 4 requests per minute, so the collector downloads Parquet files directly. It waits 2 seconds between requests to the same host, and retries on 429 and 5xx errors with backoff.

## 5. SPR official data (manual step)

The SPR Open Data portal (https://opendata.spr.gov.my/katalog) builds its pages with JavaScript and has no documented API. Collect its files by hand:

1. Open the portal in your browser and download the files you need: results (PRU, PRN, PRK), registered voter statistics, and KMZ boundaries.
2. Put each file in the matching folder:
   - `data/manual_inbox/spr_results_official/`
   - `data/manual_inbox/spr_voter_statistics/`
   - `data/manual_inbox/spr_boundaries_kmz/`
   - `data/manual_inbox/spr_gazette_pdf/`
3. Add one line per file to `data/manual_inbox/SOURCES.csv`. **This is required:** a file without a valid line is not registered.

   ```
   source_id,filename,page_or_file_url,downloaded_on_YYYY-MM-DD,notes
   spr_results_official,PRU15_Keputusan.xlsx,https://opendata.spr.gov.my/katalog?bahagian=pru,2026-12-09,PRU15 results by seat
   ```

   - `filename` is the file name only, exactly as it is in the inbox folder.
   - The URL must start with `http://` or `https://`. Use the most exact page or file URL you have.
   - The date must be `YYYY-MM-DD`. Excel often changes dates to `09/12/2026`, so check before saving. Saving from Excel as "CSV UTF-8" is fine.
4. Check the file: `python data_collector.py --check-sources-csv`
5. Run `python data_collector.py --only spr_results_official spr_voter_statistics spr_boundaries_kmz`.

The collector copies each file into `data/raw/`, so your inbox copy stays where it is. It then hashes and validates the copy, and records the URL, download date and notes in the manifest, in the file's `.meta.json`, and (with `--register-db`) in `meta.source_file`. A file that was registered before is not registered again.

Files you registered with 0.1.0 have no provenance yet. Add their lines to SOURCES.csv and run the same command again. The collector adds a `<file>.provenance.json` next to the raw file. It does not edit the original record, which stays read-only.

Do not collect data from MySPR Semak. It is a personal lookup service, not open data.

## 6. Privacy rule: aggregate voter counts only

Any URL containing `voter_roll`, `voter-roll` or `/voter_rolls/` is refused (`blocked_url_patterns` in `config.yaml`). The collector follows redirects one hop at a time and checks **every hop and the final URL** before requesting it, so a link that redirects to a voter roll is never fetched. The same patterns are refused in SOURCES.csv and in `meta.source_file`. The database has no table that can hold an individual voter, a name, an IC number or an address.

Electorate composition goes only into `elec.electorate_aggregate`:

- A suppressed cell (`suppressed = TRUE`) must have `voters = NULL`, so its true small count is not stored anywhere.
- A published cell must have at least 10 voters. The only exception is the unit's total row (`age_band`, `sex` and `ethnicity` all `'all'`).
- `data_collector.suppress_small_cells()` prepares tables this way before loading. It also hides a second cell when only one cell of a breakdown is small, so the hidden value cannot be worked out from the total.

## 7. Database setup (PostgreSQL + PostGIS)

1. **Install PostgreSQL 15 or newer.**
   - Windows: use the EDB installer from postgresql.org. At the end, let **Stack Builder** run, then choose *Spatial Extensions > PostGIS 3.x Bundle*.
   - macOS: Postgres.app, which includes PostGIS.
   - Ubuntu: `sudo apt install postgresql postgresql-16-postgis-3`
2. **New database: create it and load the schema.** If you already have a 0.1.0 database, skip to "Upgrade an existing 0.1.0 database" below. On Windows, run this from "SQL Shell (psql)" or a terminal where `psql` is on PATH:

   ```powershell
   psql -U postgres -c "CREATE DATABASE ge16;"
   psql -U postgres -d ge16 -v ON_ERROR_STOP=1 -f sql/schema.sql
   ```

3. **Check it:**

   ```powershell
   psql -U postgres -d ge16 -c "SELECT table_schema, count(*) FROM information_schema.tables WHERE table_schema IN ('meta','ref','geo','elec','stat','opinion','model') GROUP BY 1 ORDER BY 1;"
   ```

   Expected counts: elec 13, geo 11, meta 7, model 3, opinion 2, ref 5, stat 2.
4. **Optional: record runs and files in the database.** Set a connection string, then add `--register-db` to any run:

   ```powershell
   $env:GE16_DSN = "host=localhost port=5432 dbname=ge16 user=postgres password=YOUR_PASSWORD"   # PowerShell
   # macOS/Linux: export GE16_DSN="host=localhost port=5432 dbname=ge16 user=postgres password=YOUR_PASSWORD"
   python data_collector.py --register-db
   ```

   This fills `meta.data_source` from `config.yaml` and copies every accepted file from the manifest into `meta.source_file`. Runs made without `--register-db` still have their files recorded, but those files are not linked to a run.

Loading results and statistics into the `elec`, `geo` and `stat` tables is the next stage.

### Upgrade an existing 0.1.0 database

```powershell
# 1) Back up first
pg_dump -U postgres -Fc -d ge16 -f ge16_before_0_2_0.dump

# 2) Upgrade (one transaction: if anything fails, nothing changes; safe to run twice)
psql -U postgres -d ge16 -v ON_ERROR_STOP=1 -f sql/migrations/002_v0_2_0.sql

# 3) Fill data/manual_inbox/SOURCES.csv for files registered with 0.1.0, then
python data_collector.py --check-sources-csv
python data_collector.py --only spr_results_official spr_voter_statistics spr_boundaries_kmz spr_gazette_pdf --register-db
python data_collector.py --only meco_ballots_github --register-db   # refreshes meta.data_source (208 sources, audit status)

# 4) Validate the constraints the migration left NOT VALID (it prints which ones), e.g.
psql -U postgres -d ge16 -c "ALTER TABLE meta.source_file VALIDATE CONSTRAINT source_file_manual_provenance;"

# 5) Check that nothing is left to fix
psql -U postgres -d ge16 -c "SELECT * FROM geo.v_boundary_integrity_issues;"
psql -U postgres -d ge16 -c "SELECT * FROM meta.schema_migration;"
```

The migration changes data in only these places:

- **Suppressed electorate cells lose their stored count.** This is the privacy fix, and it can only be undone from the backup.
- Uncontested contests marked `final` whose polling day is still ahead become `nomination_stage`.
- Placeholder votes in pending contests are set to NULL.
- Elections get a status and an as-of date.
- Existing crosswalk links become `proposed`, so they are not used until someone accepts them.

At the end it prints a NOTICE list of anything that needs follow-up.

### Database tests

Run these on a scratch database, never on your real one:

```powershell
psql -U postgres -c "CREATE DATABASE ge16_test;"
psql -U postgres -d ge16_test -v ON_ERROR_STOP=1 -f sql/schema.sql
$env:GE16_TEST_DSN = "host=localhost port=5432 dbname=ge16_test user=postgres password=YOUR_PASSWORD"
python -m pytest -v                    # expect: 61 passed
```

### Loading rules the database enforces (0.2.0)

- Every boundary version has a level, a region and (for DUN and DM versions) a parent version (`parent_boundary_version_id`). Set the parent before linking DUNs to parliament seats or DMs to DUNs.
- Two versions of the same region and level cannot be in force on the same day. A `proposed` version, such as the Sarawak 2026 maps, cannot have effective dates and cannot be used by recorded contests.
- A contest's seat must be on a version in force on polling day. Contests on versions with unknown dates are allowed but listed in `geo.v_boundary_integrity_issues`.
- Crosswalks need a method and, for fuzzy, spatial or manual links, evidence. They are used only after a named person accepts them (`geo.v_dm_crosswalk_accepted`).
- Elections need an explicit `status` and `status_as_of` (a past election loaded without `status = 'completed'` is refused). Contests are `final`, `nomination_stage` or `pending`, each with `status_as_of`. Pending contests carry no votes.
- Build training data from `elec.results_available_as_of(cutoff)` (results with polling day before the cutoff) and `stat.available_as_of(cutoff)`, not from the raw tables.

### Schema overview

| Schema | Holds |
|---|---|
| `meta` | Sources, ingest runs, raw files (URL, time, SHA-256, validation report), data quality issues, corrections |
| `ref` | States, parties, coalitions, and party-to-coalition membership over time |
| `geo` | Boundary versions (region, level, exercise year, gazetted or proposed, effective dates), parliament seats, DUNs, polling districts, polling centres, saluran, the DM crosswalk, administrative districts, and areal-weight crosswalks |
| `elec` | Elections (GE, SE, BY) with status, contests (final, nomination-stage, pending), candidates, candidacies, party switches, recorded saluran statistics and votes, aggregated electorate counts, and leakage-safe views |
| `stat` | A long-format table of statistics with `published_at`, plus `stat.available_as_of(date)` to stop look-ahead leakage |
| `opinion` | Poll releases (topline figures only) |
| `model` | Model runs with a training cutoff, channel estimates and seat forecasts, kept separate from recorded results |

## 8. Data integrity rules built into the code

- **Raw files are never overwritten.** Each download goes to a new timestamped folder and is opened in exclusive-create mode, then made read-only. Every file gets a `.meta.json` record of its source URL, download time, HTTP headers, SHA-256 and validation report.
- **Downloads are validated before being accepted.** The collector checks the file format, rejects HTML error pages, checks required columns and minimum row counts, and runs source-specific checks: MECo winners and vote shares, and saluran counts.
- **Recorded and modelled results are kept apart.** Recorded saluran results go only to `elec.channel_*`, and estimates go only to `model.channel_estimate`.
- **Boundaries are versioned**, with gazetted dates and effective dates. The Sarawak 2026 maps are stored as `proposed`. Composite keys and triggers stop a unit from being attached to the wrong level, region or parent version.
- **Completed, nomination-stage and pending results are kept apart.** The MECo file includes Sarawak SE-13 (polling 12 Dec 2026). Its 53 pending contests have placeholder zero votes and are never treated as results. Its 29 seats won uncontested at nomination are kept as nomination-stage records, not polling results. `training_records(df, cutoff)` in Python, and `elec.results_available_as_of(cutoff)` in SQL, return only contests polled before the cutoff.

## 9. Troubleshooting

- **`--probe` shows ERROR for .gov.my sites:** check your internet connection, VPN or office firewall. The sites may also be down; try again later.
- **`no download link matching link_pattern was found on the page`:** the page layout may have changed, or the page may load its links with JavaScript. Open the page in a browser, copy the Parquet link, and either add it to that source's `urls` with `method: http`, or download it by hand.
- **`ambiguous: N links match`:** add a more specific value to `match_tokens`.
- **`downloaded (failed)` with "HTML page instead of a data file":** the server sent an error page. Wait and run again.
- **A source keeps failing:** the full error is in `logs/collector_<time>.log`.
- **`the only link on the page does not contain all of [...]`:** the page now links a different file than expected. Check the link in the log before changing `match_tokens`.
- **`blocked by privacy rule ... -> ...`:** a URL redirected to a voter-roll address. Nothing was downloaded. Do not work around it.
- **`not registered, provenance missing or invalid`:** add or fix the file's line in `data/manual_inbox/SOURCES.csv`, then run `--check-sources-csv`.

## 10. Sources

The full source list, with audit notes, is in `config.yaml` and in the data source audit (GE16 Data Source Audit doc and `GE16_data_source_inventory.xlsx`).

| Category | Sources | Added in 0.2.0 |
|---|---|---|
| elections | 118 | 0 |
| boundaries | 44 | 0 |
| socioeconomic | 12 | 2 (HIES by district, income percentiles by state) |
| economic | 12 | 12 (GDP national, quarterly, state and district; CPI national, state and strata; fuel prices; exchange and interest rates; OPR (U); minimum wage orders (V3)) |
| infrastructure | 6 | 6 (water, sanitation and electricity access by district; treated water; electricity; household internet; hospital beds; OpenStreetMap (U)) |
| demographic | 4 | 2 (population by state and by district) |
| employment | 4 | 4 (labour force monthly, quarterly by state, annual by district; wages by state) |
| education | 4 | 4 (schools, teachers, enrolment and completion rates by district) |
| urbanisation | 2 | 2 (GHSL Degree of Urbanisation (V3), WorldPop 100 m (U)) |
| opinion | 2 | 2 (Merdeka Center toplines (V3), other pollsters (U)) |
| **Total** | **208** | **34** (27 V2, 3 V3, 4 U) |

Still missing from the open catalogue at parliament or DUN level: urban/rural share, adult education attainment, household size and B40/M40/T20 shares (Census 2020 publications only). No road-length dataset was found. Polls are published as toplines only. Most of the new statistics are national, state or district figures. Moving them to constituencies needs the weights in `geo.unit_crosswalk`, and the results must be labelled `modelled_by_project`.

MECo: Thevananthan, T. (2025), *Scientific Data*, https://doi.org/10.1038/s41597-025-06502-7, CC0.
