# Contributing

Thank you for helping. Contributions from researchers, developers, data analysts and mapping specialists are all welcome.

## Set up

```powershell
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r demo/requirements.txt
python data_collector.py --priority P1 P2  # downloads the source data
python -m demo.src.research.run          # makes the processed tables, then every analysis: about 5 minutes
python -m pytest -q
streamlit run demo/app.py
```

## Where help is most useful

| You are a | Good places to start |
|---|---|
| Researcher | Review [the method](docs/methodology/METHODOLOGY.md); find a seat-level source for ethnicity, age or education |
| Data analyst | Check an election against official gazettes; extend the [source registry](docs/data_dictionary/source_registry.csv) |
| Mapping specialist | Verify where boundary files came from and when they took legal effect; build a voter-based match between old and new seats |
| Developer | Anything in [the backlog](docs/BACKLOG.md) |

## Rules that keep the results trustworthy

1. **Never invent data.** If a value is missing, leave it missing and say why.
2. **No peeking.** A model tested on an election must not have seen it, or anything later. Add a test when you add a feature.
3. **Beat the baseline.** A new model has to be compared with repeating the last result on GE13, GE14 and GE15. Report it even if it loses.
4. **Same code does not mean same seat.** Check the boundary class before comparing elections. Never move votes by land area.
5. **Places, not people.** Report links between seats and results. Never claim that a group votes a certain way.
6. **No personal data.** No voter rolls, and no predictions from candidates' or voters' ethnicity, religion, sex or age.
7. **Say where it came from.** New data needs an entry in `config.yaml` with its source, licence and reference period.

## Sending a change

Keep each pull request to one subject. Run the tests. If results change, say which numbers moved and why. Do not commit files from `data/raw`: each publisher has its own licence. Your contribution is shared under the project's [MIT licence](LICENSE).
