# EDA notes

Data: all-India hourly demand, 2019-01-01 to 2024-04-30 (IST, MW), from `load_demand()`.
Every number below is in `results/data_validation.json` or `results/eda_stats.json`.
Figures are in `results/figures/`. Notebook: `notebooks/01_eda.ipynb`.

## Data quality

- 46,728 hourly rows. No missing hours, no duplicate timestamps, no values outside
  50-400 GW (`data_validation.json`).
- National equals the sum of the 5 regions to within 0.02 MW.
- April 2024 national demand replaced with Mendeley; April 2024 regions are missing
  (720 hours each). Reason and evidence: `data/README.md`, "Corrections".
- Gap handling: none needed; there are no gaps.

## Daily seasonality (`daily_profile.png`)

- Winter (Dec-Feb): sharpest daily swing. Trough 126.7 GW at 03:00, peak 180.2 GW at 10:00.
- Summer (Mar-May): peak 172.9 GW at 11:00, trough 152.2 GW at 04:00; nights stay high.
- Monsoon (Jun-Sep): evening peak, 175.0 GW at 20:00.
- Post-monsoon (Oct-Nov): peak 163.0 GW at 18:00.
- Implication: the hour-of-day shape changes by season, so models need hour x season
  interaction (trees get this from hour + month features).

## Weekly seasonality (`weekly_profile.png`)

- Sunday is 3.75% below the weekday average. Saturday is close to weekdays (100.3% of the
  weekly mean); Monday is slightly low (99.46%).

## Yearly trend (`yearly_trend.png`)

- Annual mean: 146.8 GW (2019), 142.0 (2020), 156.3 (2021), 168.9 (2022), 180.8 (2023).
- Growth: -3.3% (2020), +10.1% (2021), +8.1% (2022), +7.1% (2023). CAGR 2019-2023: 5.34%.
- Highest hour: 237.4 GW on 2023-09-01 12:00.
- Implication: strong upward trend. Lag features (24h, 168h) carry the level; a model on
  calendar + weather alone will drift low.

## Load vs temperature (`load_vs_temperature.png`)

Demand is shown as % of its own year's mean to remove growth.
- Correlation, daily: all-India vs weighted temperature 0.535; Northern region vs Delhi 0.621.
- Northern region by Delhi temperature: 91.9% (<=15 C), 85.4% (15-20), 83.9% (20-25),
  105.7% (25-30), 117.8% (30-35), 128.1% (>35). U-shape with the minimum around 20-25 C:
  heating/winter load below, cooling load above.
- Implication: non-linear. Use cooling degree hours above ~25 C and let trees split on
  temperature; a linear temperature term is wrong.
- Caveat: 2024 covers only Jan-Apr, so its "% of year's mean" is biased (cold months
  dominate). 2020 points below 80% are the lockdown.
- Caveat: these are observed temperatures. At forecast time (D-1 10:00) only a weather
  forecast for day D exists, so models using actuals will look better than reality.
  Phase 3 must either use lagged weather or state this as an optimistic upper bound.

## Holiday effects (`holiday_effects.png`)

- 91 holiday days analysed (lockdown excluded), mean effect -2.93% vs the same weekday
  1-2 weeks around.
- Largest drops: Diwali -11.87%, Holi -9.92%, Republic Day -5.12%, Dussehra -4.62%,
  Independence Day -4.59%.
- Christmas (+2.1%) and Ambedkar Jayanti (+0.83%) show no drop.
- Implication: one generic holiday flag is too coarse. Use per-holiday flags for the major
  ones (Diwali, Holi, national days) plus a generic flag for the rest.

## Outliers (`outliers.png`)

Method: robust z-score of daily mean vs a centred 29-day rolling median; |z| > 4 flagged.
29 days flagged; 5 fall on a listed holiday.
- **Days after Diwali** dominate: 2019-10-28, 2020-11-15/16, 2022-10-25, 2023-11-13/14.
  `holidays.India` marks only Diwali day itself, so features need a Diwali window (day + 1-2
  days after).
- **Cool, wet spells** (weighted temperature 1.8-3.0 C below its 29-day median):
  2023-04-30 to 2023-05-04 (lowest z -7.6) and 2022-05-23/24.
- **Hot spell**: 2023-04-18 to 2023-04-20 (z +4.9 to +4.1, temperature +1.0 to +2.6 C).
- **COVID lockdown** (25 Mar - 31 May 2020): 0 flagged days. The drop lasts weeks, so the
  rolling median absorbs it. It is a regime shift, not a point outlier.

## Handling decisions

- No rows are removed or imputed. Outliers are real demand.
- Lockdown period: keep out of every test window; flag it in training (or drop it) in
  Phase 3. Decide by backtest, not by guess.
- Weather-driven outliers: handled by temperature features, not removal.
- Holiday outliers: handled by per-holiday flags and a Diwali window.

## Regions

Share of national demand (2019 - Mar 2024): west 31.4%, north 29.9%, south 25.8%,
east 11.6%, northeast 1.3%.
