# Phase 3: parliamentary, DUN and polling-district intelligence

10 December 2026 · engine 0.5.0

## Added

- **Parliamentary Constituency Explorer**, rebuilt with seven tabs: forecast, why this forecast, what if, election history, inside the seat, socioeconomic (placeholder until Phase 4), data quality. A seat can be shared as `?seat=P.140`.
- **DUN Explorer** (new): all 600 DUN seats, state elections since 2008 including by-elections, swing, the parliamentary vote inside each DUN, map, downloads. Shareable as `?dun=Johor|N.02`.
- **Polling Districts & Channels** (new): results, maps and change by polling district; counts by channel; downloads.
- `src/local.py`, `forecast.seat_models()`, DUN and polling-district maps in `src/ui.py`.

## What was checked

- Channel votes add up exactly to every seat result, GE12–GE15.
- All 600 DUN areas are present once. Johor 2026 DUN winners were cross-checked against the SPR file.
- Every GE15 polling district has a boundary shape.
- GE14 and GE15 polling districts outside Sabah have identical codes and names (7,005 districts).

## Comparison rules

| Level | Compared | Not compared |
|---|---|---|
| DUN | Peninsular 2008–2013 and 2018 on; Sabah 2008–2018 and 2020 on; Sarawak 2011, and 2016 on | Across a redelineation |
| Polling district | GE12–GE13 (same code and name); GE14–GE15 except Sabah | GE13–GE14; Sabah GE14–GE15 |
| Channel | Never | Re-formed at each election |

Party shares are withheld for channels and districts with fewer than 30 valid votes.

## Fixed

- Shared links opened on a freshly started server skipped the app's menu and footer, because Streamlit serves a folder named `pages` itself. The folder is now `views`.

## Not done, and why

- **No DUN forecast.** GE16 does not elect state assemblies, and a DUN model would need its own backtests.
- Socioeconomic profile: Phase 4.
- DUN and polling-district boundaries have not been audited. DUN boundary dates are inferred from the data.
- Polling-district maps exist only for the 2018 (Peninsular), 2019 (Sabah) and 2015 (Sarawak) boundaries.
