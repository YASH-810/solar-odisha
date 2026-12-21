# Rooftop solar calculator for Odisha

Code Rushers, Pillai College of Engineering. Odisha Energy Innovation Hackathon 2027, Problem 5.

A household enters its bill, load and city. It gets a comparison of 1 to 10 kW systems with monthly
import and export, bill savings, subsidy and payback. Every figure is a range, every cost shows its
source, and the answer is "not worth it" when that is true.

## Run it (Windows)

Double-click `run.bat`. The first run installs packages and trains the model, so it takes a few minutes.

- Calculator: http://127.0.0.1:8000
- Solar desk: http://127.0.0.1:8000/desk. User `desk`. The password is printed in the window, or set `DESK_PASSWORD`.

On other systems:

```
pip install -r requirements.txt
python make_sample.py
python train.py data/sample
uvicorn app:app
```

Without the organisers' data, the app trains on made-up sample bills and shows a demo banner.

## Use the hackathon data

1. Put the files in `data/private/statement_5/` (with `train/`, `val/` and `test/` inside). Git ignores this folder.
2. Run `python train.py data/private/statement_5`, then restart the app.

This writes `model.joblib`, `metrics.json` (totals only) and `data/private/predictions_test.csv`
for the hidden test set. Nothing is sent over the network.

## Results

Scored on the official validation split: 166 households never used in training. MAE in kWh per bill.

| Task | Baseline | Model | Change |
|---|---|---|---|
| Generation, all bills, against the deck baseline | 48.99 | 11.72 | 76.1% lower |
| Generation, all bills, baseline told when solar was switched on | 36.07 | 11.72 | 67.5% lower |
| Generation, only bills with solar running | 95.90 | 29.78 | 68.9% lower |
| Calculator estimate for a new customer | 29.36 | 29.98 | 2.1% higher |

The target was 15% below baseline. The scored model meets it. The calculator model does not beat a
simple average, so size and load alone say little about how one roof will perform. See
[TECHNICAL_NOTE.md](TECHNICAL_NOTE.md).

## Files

| File | Purpose |
|---|---|
| `rules.json` | Tariff, subsidy, cost and net-metering rules, each with a source and date. Edit it and the app updates at once |
| `engine.py` | Bill, net metering, subsidy and payback maths |
| `train.py` | Both models, scoring and test predictions |
| `app.py`, `static/` | Web app and solar desk |
| `make_sample.py` | Made-up sample data |
| `data/irradiance.json` | PVGIS 5.3 monthly solar yield for 12 Odisha cities, 2005 to 2023 |
| `test_solar.py` | Tests: `python -m pytest -q` |
