# Phase 1: application audit and corrections

10 December 2026 · engine 0.2 → 0.3.0

## Answers to the audit questions

| # | Question | Finding |
|---|---|---|
| 1 | Where do the seat values come from? | `pipeline.run()` → `forecast.forecast_ge16()` → the highest forecast share in each of 222 seats, then counted |
| 2 | Dynamic or hardcoded? | Dynamic. Changing the GE15 input changes the forecast (tested) |
| 3 | Is party/coalition aggregation correct? | Yes. The winner by bloc matches the winning candidate in every polled seat, GE12–GE15. No party stood for two blocs in one election |
| 4 | Built from constituency predictions? | Yes |
| 5 | Does the scenario engine recalculate outcomes? | Yes, seat by seat. But the size of each swing was wrong (defect 2) |
| 6 | Is the GE15 baseline genuine? | Yes. A recount of raw polling-channel ballots matches all 222 seats |
| 7 | Reproducible? | Yes: fixed seed, and now a data fingerprint on every page |
| 8 | Inconsistencies? | Nine defects, below |

The old values (PN 91, PH 76, GPS 25, BN 17, GRS 7, WARISAN 3, KDM 1, PSB 1, PBM 1) were honestly computed, but the model behind them was faulty.

## Defects found and fixed

| # | Defect | Effect | Fix |
|---|---|---|---|
| 1 | Swing models treated a party's first appearance, or standing in more seats, as a swing in support, and added it again | Inflated new and expanding blocs (PN, GRS, KDM, PSB). Gave the state-swing model its small lead, so the wrong model was selected | Swing measured only over seats contested at both elections |
| 2 | Scenario swing was diluted by renormalisation | "PN +5 pp" moved PN by only 3.0 pp on average | The swung bloc moves exactly; the others absorb it |
| 3 | A dissolved party (PSB, March 2024) was forecast to win a seat | 1 seat wrong | Sourced list in `config.DISSOLVED_SINCE_GE15` |
| 4 | Scenario turnout could pass 100%, and also scaled postal votes | Wrong vote totals at extreme settings | Bounded at 0–100%; in-person votes only |
| 5 | Charts folded blocs into "Others" by how often they appeared, not by size | Could hide large blocs and show tiny ones | Folded by seats or votes |
| 6 | "By-elections after GE15" also listed those from 2008–2022 | Misleading constituency pages | Filtered to 2023 onwards |
| 7 | Swing page averaged in seats a party had never contested before | Overstated swings | Excluded by default; can be switched off |
| 8 | Loaders shared one cached table between all callers | A careless caller could corrupt later results | Each caller gets its own copy |
| 9 | Exact ties were resolved by row order | Not deterministic | Broken by bloc name |

## What changed in the forecast

| | Engine 0.2 | Engine 0.3 |
|---|---|---|
| Model selected | State swing | Persistence (GE15 carried forward) |
| Mean winner accuracy, GE14 and GE15 | 73.2% (state swing) | 71.2% (persistence); state swing falls to 70.5% |
| PH / PN / BN / GPS / GRS | 76 / 91 / 17 / 25 / 7 | 82 / 74 / 30 / 23 / 6 |

The corrected score is lower because the old one was partly an artefact. No tested model beats carrying the last result forward, so the point forecast equals GE15. The new information is in the uncertainty ranges and the list of insecure seats.

## Data available for later phases

| Level / topic | In the project now | Missing | How to get it |
|---|---|---|---|
| National, state, parliament | GE12–GE15 complete | – | – |
| DUN, parliamentary vote | Derivable: polling-district codes carry the DUN number, all 600 DUNs at GE15 | – | Must be labelled "parliamentary vote in this DUN area", not a DUN result |
| DUN, state election results | SPR winners only, 2016–2026 | Candidate votes and turnout | Collector already lists state-election channel files (`saluran_*_se12–se15`) |
| Polling district, channel | GE12–GE15 complete | Cross-election matching; names and codes change | Validate before any comparison |
| DUN and district boundaries | None | All | Collector: `boundary_*_dun`, `boundary_*_dm` |
| Population, income, poverty, inequality, labour force by parliament and DUN | None | All | Collector: `dosm_*_parlimen`, `dosm_*_dun` |
| Education attainment by parliament | None | Not in the collector list | Needs a source; district level is available |

## Open issues

- Sarawak: an Election Commission redelineation review is under way (state seats; EC says no proposal to add parliamentary seats). Boundaries for GE16 are not settled.
- Win probabilities rest on eight bloc-level errors.
- Sabah and Sarawak boundary audits, boundary provenance and legal dates remain unverified.
- Three SPR cross-source warnings remain. Processed data has not been changed.
