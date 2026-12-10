# Phase 2: national and state intelligence

10 December 2026 · engine 0.4.0

## Added

- **National Overview**, five tabs: forecast and map, government formation, competitive seats, state by state, history and trends.
- **State Analysis**, six tabs: forecast and map, history and turnout, swing, state assembly, constituencies, data coverage. All 13 states and 3 Federal Territories.
- `src/landscape.py`: aggregates of actual results and of the seat-level forecast. State ranges come from the same simulated elections as the national ranges, so they add up.
- `src/state_elections.py`: state elections since 2008. Pending elections are never counted as results.
- CSV downloads of the seat and state tables.

## Data collected

135 sources, 0 failures, about 69 MB in `data/raw` in total: headline results for every federal, state and by-election; state-election channel files; DOSM population, income, poverty, inequality, expenditure and labour files by parliament, DUN and district; DUN and polling-district boundaries.
The 53 "ballots_issued > voters_total" warnings are the postal rows already known from GE12–GE15, except for `meco_headline_ballots`, which warns of contests still pending.
The collector's own config was not changed. The run used a copy with a generic user agent, so the project name was not sent to the sites.

## Findings

1. **PN may not exist in its GE15 form.** PAS ended cooperation with BERSATU in June 2026; BERSATU disputes that it has left. BERSATU won 31 of PN's 74 GE15 seats. Shown as a warning and as a split in the government-formation tool. Not applied to the forecast.
2. **Other coalition changes** visible in state results since 2022: UPKO stood outside PH, STAR outside GRS, MUDA outside PH, WAWASAN inside PN.
3. **Turnout was understated.** For GE13 to GE15 the roll in the ordinary streams already includes postal voters, so total turnout is all ballots over the seat roll: GE15 74.7%. National and State pages use this. The Turnout page and turnout model still use the in-person figure (Phase 6).
4. **GE11 (2004) results are in the headline file**, which can add a backtest in Phase 5.

## Limits

- Simulated swings are national and independent between blocs, so state ranges miss state-specific movements and government-formation chances are probably overconfident.
- State elections are shown beside the forecast, not used in it.
- Sarawak's state election of 12 December 2026 is pending in the data.
