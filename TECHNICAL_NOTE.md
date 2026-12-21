# Technical note

## What the data showed

These came from the training split and shaped the design.

1. **70.2% of bills show zero generation.** Most were issued before the home's solar meter was fitted. Averaging over them would make rooftop solar look nearly useless.
2. **35.3% of bills with generation have no recorded solar capacity.** The deck baseline, capacity × average yield, cannot work for those homes.
3. **`gross_cons_units` is not gross consumption once solar is running.** On 90.2% of generating bills it equals import − export, with negatives set to zero. The README says it matches import − export + generation in about 68% of rows. That holds mainly because generation is zero in those rows.
4. **Full solar bills exist only for June to September.** The dry season is not observed.

Point 3 is worth raising with the organisers, because it changes what "consumption" means in scoring.

## Two models, because there are two questions

**Meter model: what did this system generate in this bill?** This is the scored task. Import and export are known. A gradient-boosted regressor (scikit-learn, absolute-error loss) predicts the part of generation used at home, and the metered export is added back. An estimate can therefore never fall below export. The main inputs are:

- expected PVGIS yield over only the days solar was running in that bill period
- export, and export per unit of expected yield
- the fall in grid import compared with the same home before solar
- load, capacity where recorded, and days since the solar meter was fitted

**Planner model: what would a new system generate?** A new customer has no meter history, so this model sees only size and load. It predicts performance against PVGIS with a low, middle and high value. PVGIS supplies the shape of the year. The range was widened on cross-validated training homes until it covered 80% of bills. On validation it covered 84.5%.

## Scoring

The organisers' split was kept: 770 training, 166 validation and 164 test households, with no overlap (checked in code). Model settings were fixed before scoring, and validation was not used for tuning.

| MAE, kWh per bill | Baseline | Model | Change |
|---|---|---|---|
| All 1,800 bills, deck baseline | 48.99 | 11.72 | −76.1% |
| All 1,800 bills, baseline told when solar started | 36.07 | 11.72 | −67.5% |
| 677 bills with solar running | 95.90 | 29.78 | −68.9% |
| Planner, 290 full solar bills | 29.36 | 29.98 | +2.1% |

The first row flatters us, because the deck baseline does not know when solar started. The second is the fairer comparison.

Consumption by energy balance has the same error as generation, since import and export are metered. It is not a separate achievement. Against the recorded `gross_cons_units` field, import − export floored at zero scores 1.67 kWh, while the true energy balance scores 60.77. The prediction file therefore fills `gross_cons_units` with the first and gives the energy balance in its own column.

## Money

- **Tariff:** official OERC FY 2026-27 slabs and fixed charges. The bill assumes on-time digital payment. Electricity duty is left out because we could not verify the rate.
- **Net metering:** export credit carries forward from April to March and then lapses. Solar can offset at most 90% of yearly use.
- **Payback:** the poor case pairs low generation with a high price. The recommended size is the one with the best 25-year result in the poor case, within the sanctioned load and roof.
- **Kept simple:** flat tariffs, 0.7% yearly panel wear, ₹500 per kW yearly upkeep, no loan interest and no inverter replacement.

## Confirm before any public use

- State top-up for 2 and 3 kW. An official note confirms ₹25,000 for 1 kW. The higher amounts come from a Tata Power release.
- The exact 90% clause, which we read in summaries of the 2016 order. A 2026 draft regulation may replace it.
- System prices, which come from one installer's guide.

## Limits

- Only homes that already have solar are in the data. All are in central Odisha.
- There is no data on roof angle or shade.
- Performance outside June to September rests on PVGIS and is not checked against bills.

## Privacy

Training is offline. The private dataset, trained model and predictions are ignored by git. An enquiry needs consent and stores only a name, number, city, connection type and chosen system. Phone numbers are masked at the solar desk until an officer asks to see one. Before a public launch, add HTTPS, rate limiting and named officer accounts.
