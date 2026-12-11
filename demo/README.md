# MALAYSIA GE16 PREDICTOR: engine and app

**National Election Intelligence & Forecasting System**

This is an interactive prototype built on the project's validated GE12–GE15 parliamentary results. Everything here lives inside `demo/`. The prototype only reads `data/`, except that the build step adds any processed table that is missing.

## Run it

From the `ge16-predictor` folder, in PowerShell:

```powershell
..\.venv\Scripts\Activate.ps1
pip install -r demo/requirements.txt      # once: adds streamlit and scikit-learn to the existing venv
python -m demo.src.build                  # once: makes the processed tables from the downloaded files
python -m pytest demo/tests -q            # engine tests
python -m demo.src.pipeline               # optional: writes CSV outputs to demo/outputs, model card to demo/models
streamlit run demo/app.py
```

The app runs the same pipeline itself the first time it starts (about 10–30 s) and caches the result.

## Structure

```
demo/
├── app.py                 Streamlit entry point (19 pages, st.navigation)
├── views/                 one file per page
├── src/
│   ├── config.py          paths, boundary vintages, thresholds, colours
│   ├── loader.py          read-only loaders, standard identifiers, in-person turnout
│   ├── validation.py      record counts, vote reconciliation, anomalies, SPR cross-check
│   ├── blocs.py           bloc definition and party-composition lineage
│   ├── features.py        comparability flags, transition (feature/label) tables
│   ├── research/          experiments, saved models, socioeconomic statistics, explanations, reports
│   ├── build.py           makes the processed tables that are missing
│   ├── stable.py          saves results only when they change
│   ├── rebuild.py         processed tables from raw, with comparison
│   ├── boundary_audit.py  Sabah and Sarawak land overlap
│   ├── models.py          the 13 vote-share models
│   ├── backtest.py        temporal backtests and metrics
│   ├── uncertainty.py     error model from backtests, Monte Carlo, calibration check
│   ├── turnout.py         turnout model and backtest
│   ├── forecast.py        GE16 experimental forecast and seat projection
│   ├── scenario.py        swing and turnout scenarios
│   ├── landscape.py       national/state aggregates, competitiveness, government formation
│   ├── state_elections.py state assembly elections (context, not in the model)
│   ├── local.py           DUN seats, polling districts, channels
│   ├── audit.py           re-derives displayed numbers independently
│   ├── provenance.py      data fingerprint and run metadata
│   ├── pipeline.py        end-to-end run (python -m demo.src.pipeline)
│   └── ui.py              shared Streamlit helpers (cache, map, charts)
├── models/model_card.json written by the pipeline
├── outputs/               CSVs written by the pipeline
├── docs/                  phase reports (AUDIT_PHASE1, PHASE2, PHASE3)
└── tests/                 engine and app tests
```

## Data used (all existing, read only)

| Data | Path | Use |
|---|---|---|
| Candidate results GE12–GE15 | `data/processed/historical/geXX/geXX_parliament_candidates.csv` | votes, shares, blocs, lineage |
| Seat results GE12–GE15 | `data/processed/historical/geXX/geXX_parliament_seats.csv` | winners, margins, walkovers |
| Saluran statistics GE12–GE15 | `data/raw/saluran_stats_geXX/<time>/geXX_stats.parquet` | in-person turnout, postal counts |
| Ballots-vs-stats cross-validation | `data/interim/historical_cross_validation/` | validation (reported) |
| Peninsular 2003→2018 overlap audit | `data/processed/boundary_crosswalk/` | comparability screening only |
| Boundaries (6 vintages) | `data/raw/boundary_*_parlimen/` | maps in the vintage of each election |
| Headline results and rolls | `data/raw/meco_headline_*` | state elections, total turnout |
| SPR winner table, by-elections | `data/manual_inbox/spr_results_official/` | independent cross-check; by-elections shown, not modelled |

## Method

**Unit.** One row per (seat, bloc) contesting an election. A *bloc* is the coalition a candidate stood for. A party standing alone is its own bloc, and an unaligned independent is `IND`. Parties and coalitions are never treated as interchangeable.

**Lineage.** A bloc's history at an earlier election is the vote won there by the parties (`party_uid`) that formed the bloc at the target election, whatever coalition they stood for then. For example, PN at GE15 = BERSATU + PAS + GERAKAN, so its GE14 lineage includes PAS (under GS) and BERSATU (under PH). Parties that did not yet exist contribute nothing, which is the structural break at GE14.

**Features** (from T−1 only, plus T's nomination-day contest): lineage seat and state share; whether the lineage stood or won; gap to the T−1 winner; T−1 margin and turnout; number of blocs standing at T and T−1; region; boundary-change flag; missing-data flag.

**Models and backtests.** See [docs/methodology/METHODOLOGY.md](../docs/methodology/METHODOLOGY.md).

**Uncertainty.** The error model is a bloc-wide shift plus seat noise, with scales estimated from out-of-sample backtest errors. Win probabilities and seat ranges come from Monte Carlo simulation. Calibration is checked on GE15 using scales learned from GE14 only.

**Turnout.** The only valid definition is in-person turnout (ordinary and early streams). Postal streams have `voters_total = 0` in every election and are excluded. GE12 walkovers are undefined.

**Scenarios.**
- Swings in pp, nationally or by state. The swung bloc moves by exactly that amount and the others absorb it.
- Turnout change, with an optional voter mix for the extra or lost voters.
- Scenarios never change the model forecast.

## GE16 forecast assumptions

1. Each seat is contested by the blocs that stood there at GE15, with GE15 composition. Parties documented as dissolved (`config.DISSOLVED_SINCE_GE15`, currently PSB) are removed. Pacts and other coalition changes are not modelled.
2. GE15 boundaries. A Sarawak redelineation review is under way and could change this.
3. No polls, by-elections or state elections are used.
4. GE15 electorate.

## Results (research run 10 Dec 2026, engine 0.6.0)

Average over three tests (GE13, GE14, GE15). "Winners" = seats with the correct winning bloc. "Error" = average vote-share error per bloc and seat.

| Model | Winners | Error (pp) |
|---|---|---|
| Repeat last result | **74.9%** | 11.2 |
| Linear regression | 74.8% | 10.1 |
| Multilevel | 74.6% | 10.2 |
| Lasso | 74.5% | 10.5 |
| Ridge | 73.6% | 10.1 |
| Constituency swing | 72.8% | 12.9 |
| State swing | 72.7% | 12.2 |
| Random forest | 71.9% | 9.6 |
| XGBoost | 71.5% | **9.1** |
| National swing | 70.6% | 12.0 |
| Gradient boosting | 68.9% | 9.7 |
| LightGBM | 68.6% | 9.5 |
| CatBoost | 68.5% | 9.4 |

Full results: `demo/reports/01_historical_backtests.html`.

## Known limitations

- Three backtests. Error scales rest on very few elections.
- Structural breaks (new parties, coalition realignments) are only partly captured by lineage.
- For boundary changes, only land overlap has been checked. Same P-code does not mean the same area.
- The GE16 contest configuration is unknown. The forecast is conditional on a GE15-style contest.
- Scenario turnout is in person only; the GE16 Forecast page counts all ballots. The GE16 roll is not in the data.
