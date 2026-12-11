# What is left to do

In order of value. "Blocked" means it needs something the project does not have.

## Needs a person

| Task | Why | What is needed |
|---|---|---|
| Install PostgreSQL and PostGIS | 16 database tests cannot run, so no database work was attempted | Local install, then set `GE16_TEST_DSN` |
| Official ruling or nominations for PN | The forecast keeps PAS and Bersatu together until then | Event |

## Blocked by missing data

| Task | Missing |
|---|---|
| Socioeconomic inputs in the forecast | Seat-level figures before 2019, so that they can be tested on a past election |
| Ethnicity, age and education in the socioeconomic models | Seat-level tables. Census 2020 is the place to look |
| Official urban and rural classes | GHSL Degree of Urbanisation (listed as a manual download) |
| Comparing seats across redrawn boundaries by voters, not land | A published match between old and new polling districts |
| Forecast of votes cast at GE16 | The GE16 electoral roll |
| Polls | A verified set of published polls, with past accuracy |

## Can be done now

1. Cross-check all GE15 seats against official gazettes. The PDFs must be downloaded by hand first.

## Waiting for a date

- **Sarawak state election, 12 December 2026.** Collect the results once published: `python data_collector.py --only meco_headline_ballots meco_headline_stats`, then rerun the research pipeline.

## Done

| Task | Result |
|---|---|
| Test state elections and by-elections | They cut past errors on average. Not applied to GE16: in five of nine states PH and BN never faced each other |
| Use state elections fought under a pact | **Failed its test, not used.** It called fewer past seats right (35 against 37), and made Negeri Sembilan's 2026 result harder to forecast |
| Decide on state elections generally | **Recommended: do not use.** They cut the average error, but Johor and Melaka overstated BN in all 32 seats before GE15 |
| Make ranges allow for shocks | Adopted. Heavier-tailed errors gave better chances at both GE14 and GE15. Seat ranges are wider |
| Spatial regression | Main links with poverty and density hold up. Neighbours matter for PH support and turnout |
| Tidy column names in the app | All tables, chart pop-ups and maps use plain names, from one list in `demo/src/labels.py`. A test stops code names coming back |
| Choose a licence | MIT, in `LICENSE`. Source data is not covered |
| Try the README on a fresh copy | A copy from GitHub could not run: tables it needs were never in git. Now a build step makes them. A fresh copy, with fresh downloads, gives the same results and passes the tests. Same computer, so other operating systems are untested |
| Put the project under version control | Git and a private GitHub repository. Reruns no longer rewrite unchanged results |
| Use candidate incumbency | **Failed its test, not used.** Candidate IDs passed the audit. Parties did about 4 points better where their MP stood again, but the best error cut was 3% against the 5% needed |
| Explain why ML and swing models disagree | **Neither lean has enough evidence.** ML's comes mostly from one input (a bloc's statewide vote), swing's from assuming the last swing repeats in full. Forecast unchanged |
| Explain turnout errors | 70 to 89% of the error is the whole country moving together. Growth in the voter roll does not explain it |

## Not planned, and why

- **DUN, polling-district and channel forecasts.** GE16 does not elect state assemblies, polling districts changed at each redrawing, and channels are re-formed every election. The history is on their pages.
- **Socioeconomic sliders in scenarios.** No tested model shows that changing income or poverty would change votes.
