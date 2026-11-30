# Day-Ahead Electricity Demand Forecasting for India

Hourly all-India electricity demand forecasts for the next day, with prediction intervals
(P10 / P50 / P90), plus a reserve optimizer that turns the forecast range into a
cost-minimising decision. Served as an API.

> **Status:** work in progress. Data pipeline and exploratory analysis are done. Models,
> optimizer and API are not built yet. This README only reports numbers that exist in
> `results/`.

## Problem

A grid operator must schedule tomorrow's generation today. Scheduling too much wastes
money; scheduling too little risks shortfalls. Weather and renewables make demand
uncertain, so the right decision depends on the forecast *range*, not one number.

This project builds:
1. A day-ahead hourly forecaster with 10th, 50th and 90th percentile outputs.
2. A reserve optimizer that picks a margin to minimise expected cost under asymmetric
   shortfall and surplus costs.
3. A FastAPI service with drift monitoring.

**Forecast rule:** for each day D, the forecast is made at 10:00 on day D-1 and uses only
data available at that moment. All evaluation is a rolling-origin backtest with time-based
splits.

## Pipeline

```mermaid
flowchart LR
    A[Raw data<br/>Kaggle, Mendeley,<br/>Open-Meteo] --> B[Load, validate,<br/>correct]
    B --> C[Features<br/>calendar, lags,<br/>weather, holidays]
    C --> D[Models<br/>baselines, LightGBM,<br/>LSTM, Transformer]
    D --> E[Quantile forecast<br/>P10 / P50 / P90]
    E --> F[Reserve optimizer]
    E --> G[FastAPI]
    F --> G
    H[Rolling-origin backtest] -.scores.-> D
```

## Progress

| Phase | Content | Status |
|---|---|---|
| 0 | Repo, tooling, CI skeleton | Done |
| 1 | Data loading, validation, EDA | Done |
| 2 | Backtest harness, metrics, baselines, leakage test | Done |
| 3 | Features, LightGBM point and quantile models | Planned |
| 4 | LSTM and Transformer, model comparison, failure analysis | Planned |
| 5 | Reserve optimizer (newsvendor vs fixed margin) | Planned |
| 6 | FastAPI, drift monitoring, Docker, full CI | Planned |

## Data

| Source | Content | License |
|---|---|---|
| [Kaggle: Hourly Load India](https://www.kaggle.com/datasets/shubhamvashisht/hourly-load-india-electrical-load-forecasting) | All-India + 5 regional grids, hourly, Jan 2019 - Apr 2024 | CC BY 4.0 |
| [Mendeley: Grid-India demand, solar, wind](https://doi.org/10.17632/y58jknpgs8.2) | All-India demand, solar, wind, hourly, Jan 2024 - Jun 2025 | CC BY 4.0 |
| [Open-Meteo historical archive](https://open-meteo.com) | Hourly temperature and humidity, one city per region | CC BY 4.0 |

Raw data is not committed. Download steps: [`data/README.md`](data/README.md).

### Data validation

From [`results/data_validation.json`](results/data_validation.json):
- 46,728 hourly rows, 2019-01-01 to 2024-04-30 (IST). No missing hours, no duplicate
  timestamps, no implausible values.
- National demand equals the sum of the 5 regions to within 0.02 MW.

**April 2024 correction.** The two demand sources agree in Jan-Mar 2024 (correlation
0.9983) but diverge in April 2024. Checked against official Ministry of Power figures,
Kaggle is wrong and Mendeley is right:

| April 2024 | Official | Kaggle | Mendeley |
|---|---|---|---|
| Energy (BU) | 144.25 - 144.89 | 134.23 | 144.28 |
| Peak (GW) | 224.18 | 219.43 | 223.07 |

April 2024 national demand is replaced with Mendeley values; regional values for that month
are set to missing. Raw files are never edited. Details and sources:
[`data/README.md`](data/README.md#corrections).

## Exploratory findings

From [`results/eda_stats.json`](results/eda_stats.json); full notes in
[`results/eda_notes.md`](results/eda_notes.md).

| | |
|---|---|
| ![Daily profile](results/figures/daily_profile.png) | ![Yearly trend](results/figures/yearly_trend.png) |
| ![Load vs temperature](results/figures/load_vs_temperature.png) | ![Holiday effects](results/figures/holiday_effects.png) |

- **Growth:** annual mean demand rose from 146.8 GW (2019) to 180.8 GW (2023), a 5.34%
  compound annual growth rate. 2020 fell 3.3% (COVID lockdown).
- **Daily cycle changes by season:** winter swings from 126.7 GW at 03:00 to 180.2 GW at
  10:00; in the monsoon the peak moves to 20:00 (175.0 GW).
- **Weekly cycle:** Sunday is 3.75% below the weekday average.
- **Temperature is U-shaped:** Northern region demand is lowest at 20-25 °C (83.9% of its
  yearly mean) and highest above 35 °C (128.1%).
- **Holidays:** Diwali -11.87%, Holi -9.92%, Republic Day -5.12%; the average holiday is
  -2.93%.
- **Outliers:** 29 days with robust z-score above 4. They cluster on days after Diwali and
  in unusually cool or hot spells. The 2020 lockdown is a weeks-long shift, not a point
  outlier.

## Baselines

Rolling-origin backtest, 2023-05-01 to 2024-04-30 (366 days, 8,784 hours). Each day's
forecast is made at 10:00 the day before and sees only data up to 09:00. From
[`results/baselines.csv`](results/baselines.csv); errors in MW.

| Model | MAE | RMSE | MAPE % | Mean pinball | 80% coverage % | 80% width |
|---|---|---|---|---|---|---|
| Seasonal naive (same hour last week) | 8,340 | 11,078 | 4.60 | 2,686 | 76.0 | 25,816 |
| Same hour, last available day | 5,778 | 7,980 | 3.16 | 1,879 | 79.1 | 18,739 |
| ETS (weekly seasonality, 28-day window) | 5,502 | 7,277 | 3.03 | 1,772 | 78.4 | 17,125 |

- "Last available day" uses yesterday for hours before 10:00 and the day before yesterday
  for later hours, because yesterday's later hours are not known at forecast time.
- Naive intervals are empirical quantiles of the same rule's errors over the previous
  56 days; ETS intervals are its analytic 80% interval.
- A leakage test corrupts all data after the forecast time and checks forecasts do not
  change; a deliberately leaky model is included to prove the test catches leaks.

## How to run

Requires Python 3.13 and `make`.

```bash
make setup                      # create .venv, install dependencies, register notebook kernel
# download raw data into data/raw/ (see data/README.md)
make data                       # fetch weather, write results/data_validation.json
make eda                        # re-run notebooks/01_eda.ipynb
make backtest                   # baselines -> results/baselines.csv, results/predictions/
make test                       # pytest
make lint                       # ruff
```

On Windows without `python` on PATH: `make setup PYTHON="py -3.13"`.

## Repository layout

```
src/
  data/       loaders, validation, weather
  features/   calendar, lags, weather, holidays      (planned)
  models/     baselines (LightGBM, LSTM, Transformer planned)
  eval/       backtest.py, metrics.py
  optimize/   reserve decision                       (planned)
  serve/      FastAPI app                            (planned)
  monitor/    drift checks                           (planned)
tests/        data, metrics and leakage tests
notebooks/    exploration only
results/      metrics, figures, notes (committed)
data/         raw/ and processed/ are git-ignored; README.md has download steps
```

## Limitations so far

- Weather features use observed temperatures. At forecast time only a weather forecast is
  available, so results using them will be optimistic. This will be stated with every
  model result.
- One city per region represents regional weather.
- Regional data ends in March 2024 (April 2024 regional values are missing).

## License and attribution

Data: Kaggle dataset by Shubham Vashisht (CC BY 4.0); Mendeley dataset by Mukherjee,
Kalita and Kumar, data from Grid-India (CC BY 4.0); weather data by
[Open-Meteo.com](https://open-meteo.com) (CC BY 4.0).
