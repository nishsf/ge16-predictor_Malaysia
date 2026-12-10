# Model cards

Results are averages over GE13, GE14 and GE15, each predicted using earlier elections only. Current figures: Machine Learning Centre page.

## 1. Seat forecast: repeat the last result

| | |
|---|---|
| **Predicts** | Each bloc's vote share in each seat, and so who wins |
| **How** | Each bloc keeps the share its parties won at GE15, scaled to total 100% |
| **Why this one** | It called 74.9% of seats correctly. The best of 12 alternatives, linear regression, called 74.8% |
| **Average vote-share error** | 11.2 pp. XGBoost does better on this (9.1 pp) but calls fewer seats correctly |
| **Use it for** | A baseline, and finding close seats |
| **Do not use it for** | Predicting change. By design it forecasts none |
| **Weak points** | Misses every new coalition. 80% vote-share ranges were right 41% of the time at GE14 and 88% at GE15 |

## 2. Chance of winning: XGBoost classifier

| | |
|---|---|
| **Predicts** | The chance that each bloc wins each seat |
| **Trained on** | GE11 to GE15 |
| **Inputs** | 15: past support, past margin and turnout, who is standing, region, boundary change |
| **Score** | Log loss 0.77, against 0.92 for the seat-holder baseline (lower is better) |
| **Use it for** | A second opinion on close seats |
| **Do not use it for** | National seat totals. Reasonable changes to its inputs move GE16 totals by dozens of seats |
| **Weak points** | It learned from four changes between elections, in which few blocs appear |

## 3. Turnout: repeat the last turnout

| | |
|---|---|
| **Predicts** | All ballots as a share of registered voters, by seat |
| **Why this one** | Average error 6.6 pp. LightGBM managed 6.5, too small a gain to justify |
| **Weak points** | Turnout rises and falls nationwide. No model saw the direction coming |

## Not inputs to any model

Income, poverty, employment and population density; candidates' ethnicity, sex or age; polls; by-elections; state elections; national vote share. Reasons: `docs/data_dictionary/rejected_features.csv`.

## Fair use

These models describe places, not people. They must not be used to infer how any person or group votes, or be presented as an election result.
