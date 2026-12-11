# How the GE16 Predictor works

## In short

The system learns from how votes moved between past general elections, tests what it learned on elections it had not seen, and uses the best-tested method to look ahead to GE16. Every step runs from code, and every forecast records the data and model behind it.

## 1. From data to forecast

| Step | What happens | Command |
|---|---|---|
| Collect | Download from official and research sources, keeping originals unchanged | `python data_collector.py --priority P1 P2` |
| Build | Make any processed table that is missing; never replace one | `python -m demo.src.research.run build` |
| Rebuild | Confirm the processed tables follow exactly from the raw files | `python -m demo.src.research.run rebuild` |
| Validate | Check every election from polling channel up | `python -m demo.src.research.run validate` |
| Boundaries | Measure how far each seat changed | `... run boundaries` |
| Catalogue | Write the source registry and data dictionaries | `... run catalogue` |
| Living conditions | Socioeconomic statistics | `... run socioeconomic` |
| Experiments | Train, test, compare and save every model; forecast GE16 | `... run experiments` |
| Explain | Show what the models learned | `... run explain` |
| Further studies | State elections, shocks, neighbouring seats, turnout | `... run studies` |
| Model disagreement | Compare the ML and swing models | `... run disagreement` |
| Report | Write the research reports | `... run reports` |
| Verify | Reload the saved models and confirm they give the same forecast | `... run verify` |

Leave out the last word to run them all in order.

## 2. What is being predicted

**Blocs, not just parties.** A bloc is the coalition a candidate stood for. A party standing alone is its own bloc. `ALONE` in the source files is a label, not a coalition.

**Following parties through coalition changes.** A bloc's history is the past vote of the parties in it now, whatever coalition they were in then. PN's history at GE14 is the vote for PAS and Bersatu, although they were on different sides.

**PN is kept as one bloc** (PAS and Bersatu together) until nominations or an official ruling, because splitting it would mean guessing who stands where.

## 3. Three separate forecasts

| Forecast | Predicts | Models tried |
|---|---|---|
| Vote share | Each bloc's share in each seat, scaled to total 100% | Repeat last result; national, state and seat swing; linear, ridge, lasso; multilevel; random forest; gradient boosting; XGBoost; LightGBM; CatBoost |
| Winner | Each bloc's chance of winning each seat, totalling 100% | Historical hold rate; logistic; random forest; XGBoost; LightGBM; CatBoost |
| Turnout | All ballots as a share of registered voters | Repeat last; national change; state average; linear; ridge; random forest; XGBoost; LightGBM; CatBoost |

Winner models score each bloc in each seat. They cannot learn fixed labels such as "PN", because the blocs change at every election.

## 4. Testing

| Test | Learns from | Predicts |
|---|---|---|
| A | GE11 and GE12 | GE13 |
| B | GE11 to GE13 | GE14 |
| C | GE11 to GE14 | GE15 |

GE11 (2004) is there because a model needs two elections to learn how votes move. Without it, test A could not test any model that learns. It leaves out Sarawak, whose seats were renumbered in 2005.

**Settings are fixed in advance.** With so few elections, tuning a model on any of them would be fitting to the answer.

**Choosing a model.** Seat forecasts: most seats called correctly, averaged over the three tests. Winner chances and turnout: a complex model is used only if it cuts the average error (log loss for chances) by at least 5% against the best simple rule, and beats it in at least two of three tests. Because the choice uses the same tests it is judged on, its scores are slightly flattering.

**One input was rejected on evidence.** A bloc's national vote share takes only a handful of values per election, so flexible models use it to memorise which bloc did well last time. Adding it moves one classifier's GE16 forecast for BN from 26 seats to about 90, while its test score hardly changes.

## 5. Uncertainty

| Figure | What it means | What it does not mean |
|---|---|---|
| Chance of winning | Share of 4,000 simulated elections won, using the size of past errors, with extra allowance for shocks because so few elections are available to learn from | Not a measured probability |
| 80% range | Contains the result 80% of the time if future errors resemble past ones | Not a confidence interval or a polling margin of error |
| Difference from baseline | 95% bootstrap interval, resampling whole states | Three elections is too few to be sure |

How often the ranges were right in past tests is shown beside them.

### When the models disagree

ML models give PH more seats at GE16 and swing models give PN more. **Neither is treated as evidence of who will win.** The Model Consensus & Disagreement page tests each lean four ways, the same way for both:

1. Does every model in the group give its lean at least a 90% chance?
2. Has the group called past seats better than repeating the last result?
3. Is its lead bigger than its usual miss on past leads?
4. Does the same bloc lead without the group's key assumption?

Models are not counted as votes: the nine ML models share inputs and make nearly the same mistakes. Averages are tested with weights learned from earlier elections only. None is used in the forecast.

## 6. Living conditions

Figures come from the Department of Statistics Malaysia, which publishes them for parliamentary seats, so nothing has been estimated from larger areas. State and district figures stay at that level.

- Only years before the election may be used. The reference year is recorded, never the publication year.
- Seat figures start in 2019, so **only GE15 has any from before the vote**. A model using them cannot be tested on an earlier election, which is why the forecast leaves them out.
- All results compare places. They cannot show how any group of people votes, or what causes a vote.

## 7. Boundaries

Same code does not mean same seat. Every redrawn seat is graded by how much land it kept: under 75% and it is left out of training. Land is only a warning sign, and votes are never moved between seats by area, because land is not where people live.

## 8. What the forecast cannot see

- Who will stand where at GE16, and any new pacts
- Polls
- By-elections and state elections. They cut the average error in past tests, but overstated BN in every Johor and Melaka seat before GE15, and many since were fought under a PH and BN pact that cannot be corrected for reliably. They are shown and not used
- The GE16 electoral roll
- Redrawn boundaries, including the Sarawak review under way in 2026
- Events, leaders, campaigns and the economy
