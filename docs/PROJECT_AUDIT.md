# Project audit

10 December 2026, engine 0.6.0. "Before" is engine 0.5.0, the state when this audit began.

## Summary

The existing engine was sound: 248 tests passed, and its numbers matched the raw data. It has been extended, not rewritten. The main gaps were socioeconomic data that had been downloaded but never used, few models, no saved models or experiment history, and no explanations.

## Feature by feature

| Area | Before | Now | Evidence |
|---|---|---|---|
| Data collection | Working, 149 sources | 153 of 208 sources | `docs/data_dictionary/source_registry.csv` |
| Raw to processed tables | **No script existed** | Made from raw by a build step, identical | `python -m demo.src.build` makes 10 tables; `python -m demo.src.rebuild` checks 8 |
| Validation | Seat-level checks | 108 checks from polling channel up, 0 errors | `demo/reports/04_data_quality.html` |
| Boundaries | Peninsular only | All redrawn seats graded by land overlap | `demo/reference/boundary_overlap_borneo.csv` |
| Socioeconomic | Downloaded, unused | Data layer, statistics, page, report | `demo/reports/02_socioeconomic_analysis.html` |
| Vote-share models | 5 | 13, including multilevel | Machine Learning Centre page |
| Winner classification | None | 5 classifiers and a baseline | same |
| Turnout models | 3, in-person turnout | 9, all ballots. The old in-person model still feeds scenarios | same |
| Backtests | GE13 could not test ML | All three tests work, using GE11 as history | `demo/reports/01_historical_backtests.html` |
| Prediction ranges | Seat-count ranges | Plus vote-share and turnout ranges, with tested coverage | `interval_coverage.csv` |
| Experiment history | None | Append-only log | `demo/models/experiments/registry.jsonl` |
| Saved models | None | 28, with checksums | `python -m demo.src.research.run verify` |
| Explainability | Ridge coefficients | Permutation, SHAP, partial dependence, residuals, disagreement, fragility | Model Explainability page |
| Scenarios | National, state, turnout | Plus single seat, other models, sensitivity, saved assumptions | Scenario Simulator page |
| App | 10 pages | 18 pages | every page tested |
| Reports, contribution files | None | 5 reports, contribution guide, templates | `demo/reports`, `CONTRIBUTING.md` |
| Database | Schema only, 16 tests | **Unchanged, still untested here** | PostgreSQL is not installed on this computer |

## The seven known data issues, rechecked

| # | Issue | Finding |
|---|---|---|
| 1 | GE12: eight zero-vote seats "incomplete" | **Not incomplete.** All eight were won unopposed. Kept, and not used as vote or turnout observations |
| 2 | Postal channels with no voter count | Confirmed, 222 in **every** election, not only GE15. Kept out of channel-level turnout |
| 3 | GE15: eight undefined percentages | Confirmed: two channels with no votes. GE12 has 543 and GE14 has 7 |
| 4 | Boundary information incomplete | Still true. Origin and legal dates are unverified |
| 5 | `channels_recorded` | Explained: it counts distinct saluran numbers, so it is not the number of channels |
| 6 | `ALONE` is not a coalition | Handled: a party standing alone is its own bloc |
| 7 | Consistent party and candidate identifiers | Party identifiers are consistent within each election. Candidate identifiers across elections have since been checked. Incumbency was tested and does not help enough to use |

## Problems found in this audit

| Problem | Effect | Action |
|---|---|---|
| National vote share used as a model input | Models memorised blocs: one classifier gave BN about 90 GE16 seats with it and 26 without, for the same test score | Removed, and the test is now a permanent output |
| DOSM population file puts the citizen label in different columns in different years | Could silently give wrong citizen shares | Handled in the loader |
| GE11 to GE12 Sarawak seats would have borrowed later boundary figures | Wrong comparability class | Fixed before use |
| A turnout model was about to be chosen for a 0.08 pp gain | False precision | Rule added: a complex winner or turnout model must be at least 5% better |
| The collector's user-agent contains the project name | Sites can see it | The new downloads used a generic one. `config.yaml` is unchanged |

## Acceptance criteria

| | Criterion | Status |
|---|---|---|
| A | Pipeline runs from raw inputs | Met |
| B | Validation produces reports | Met |
| C | Socioeconomic variables keep source, geography and year | Met |
| D | Documented model features | Met |
| E | Baseline and ML model for each task | Met |
| F | Genuine out-of-time backtests | Met |
| G | Model comparison | Met |
| H | GE16 forecast from a saved model | Met |
| I | Uncertainty handled and labelled | Met, with a warning: 80% vote-share ranges were right only 41% of the time at GE14 |
| J | Scenarios respond to their assumptions | Met |
| K | Explanations come from the trained models | Met |
| L | Pages show real results | Met |
| M | Tests pass | Met, except 16 database tests that need PostgreSQL |
| N | A new developer can reproduce it | Commands documented and run here. **Not tried on a clean computer** |

What remains is in [BACKLOG.md](BACKLOG.md).
