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
| 3 | Features, LightGBM point and quantile models, conformal intervals | Done |
| 4 | LSTM and Transformer, model comparison, failure analysis | Done |
| 5 | Reserve optimizer (newsvendor vs fixed margin) | Done |
| 6 | FastAPI, drift monitoring, Docker, full CI | Done |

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

## LightGBM

Same backtest and test year as the baselines. From [`results/lightgbm.csv`](results/lightgbm.csv);
errors in MW.

| Model | MAE | RMSE | MAPE % | Mean pinball | 80% coverage % | 80% width |
|---|---|---|---|---|---|---|
| LightGBM quantile + per-hour conformal intervals | 3,668 | 4,902 | 2.00 | 1,184 | 82.3 | 12,602 |
| LightGBM, squared-error median + per-hour conformal | 3,678 | 4,909 | 2.00 | 1,186 | 82.3 | 12,602 |
| LightGBM quantile + per-hour conformal, no weather | 3,785 | 5,123 | 2.06 | 1,222 | 82.0 | 12,644 |
| LightGBM quantile + one conformal margin | 3,668 | 4,902 | 2.00 | 1,184 | 81.4 | 12,125 |
| LightGBM quantile, uncalibrated | 3,664 | 4,897 | 2.00 | 1,269 | 54.4 | 6,926 |

- **Accuracy:** MAE 3,668 MW vs 5,502 for ETS (the best baseline) and 8,340 for seasonal
  naive ([`results/baselines.csv`](results/baselines.csv)).
- **Interval calibration:** raw quantile models are too tight (54.4% coverage for a nominal
  80%). Split conformalized quantile regression fixes this: at each monthly refit, the P10/P90
  models are trained without the last 56 days, and their errors on those days set how much to
  widen the interval. Mean pinball loss drops from 1,269 to 1,184.
- **Per-hour margins:** one margin for all hours gives 81.4% overall but only 72.7-77.3% for
  hours 11-16. A separate margin per hour of day keeps every hour between 79.8% and 84.2%
  ([`results/coverage_by_hour.csv`](results/coverage_by_hour.csv)), for intervals 4% wider
  on average (12,602 vs 12,125 MW).
- **Weather adds little:** dropping all weather features raises MAE from 3,668 to 3,785 MW.
  Weather here is observed, not forecast, so even this small gain is an upper bound.
- **Setup:** target is demand divided by the mean of the last 168 known hours, so the model
  learns shape and the level carries growth. Refit monthly on all data before the forecast
  time. Lags use only data known at 10:00 the day before.

| | |
|---|---|
| ![Error by hour](results/figures/error_by_hour.png) | ![Feature importance](results/figures/lightgbm_importance.png) |

From [`results/lightgbm_importance.csv`](results/lightgbm_importance.csv) (share of gain,
median model, averaged over monthly refits): the lag two days back at the same hour leads
(29.4%), then the 24 h lag (9.72%), the last known hour (8.74%) and the 168 h lag (8.1%).
Day of week (6.36%), day of year (5.54%) and daily max temperature (5.24%) follow.

From [`results/error_by_hour_gw.csv`](results/error_by_hour_gw.csv): LightGBM error is lowest
for hours 00-09 (2.75-3.42 GW), where yesterday's value is known, and highest at 14:00
(4.72 GW).

## Deep models and model comparison

`src/models/deep.py`: a bidirectional LSTM over hourly steps and a PatchTST-style Transformer
(one token per 24-hour patch). Both read the 168 known hours plus the target day's calendar and
weather, use the same demand / level target as LightGBM, output P10/P50/P90 trained with
pinball loss, and get the same per-hour conformal margins. Refit monthly with seed 0; settings
in [`configs/deep.toml`](configs/deep.toml). CPU only.

### Tuning on a validation year

The first version (v1: 40 epochs from scratch each month, one training window per day, no lag
inputs) lost to ETS. Three changes were tried on a separate validation year
(2022-05-01 to 2023-04-30), with the test year untouched:

- **lags**: the demand 24, 48 and 168 hours before each target hour, as extra inputs on the
  target steps. Values after the forecast cut-off (D-1 09:00) are masked to zero, so only the
  first 10 hours get the 24-hour lag (checked in `tests/test_deep.py`).
- **stride**: a training window every n hours instead of one per day (n = 1 for the
  Transformer; n = 3 for the LSTM, because stride 1 takes about 60 s per epoch on CPU), with
  10 epochs per refit.
- **fine-tune**: after the first month, continue training last month's network for 2 epochs
  instead of starting from scratch.

Validation-year results (MW), from
[`results/deep_tuning_lstm.csv`](results/deep_tuning_lstm.csv) and
[`results/deep_tuning_transformer.csv`](results/deep_tuning_transformer.csv):

| Setup | LSTM MAE | LSTM mean pinball | Transformer MAE | Transformer mean pinball |
|---|---|---|---|---|
| v1 | 5,255 | 1,670 | 4,832 | 1,521 |
| + lags | **4,607** | **1,470** | 4,680 | 1,472 |
| + lags + stride | 4,651 | 1,471 | 4,736 | 1,487 |
| + lags + stride + fine-tune | 4,884 | 1,606 | **4,503** | **1,439** |

- Lag inputs help both models most clearly (LSTM pinball -12.0%, Transformer -3.2%).
- Fine-tuning helps the Transformer but hurts the LSTM (pinball +9% against stride alone).
- The setup with the lowest validation pinball loss was chosen per model (LSTM: lags;
  Transformer: lags + stride + fine-tune) and run once on the test year. The v1 test results
  are replaced.

### Test-year comparison

All models, same backtest, from [`results/model_comparison.csv`](results/model_comparison.csv)
(MW, sorted by mean pinball loss; LightGBM variants other than the main one omitted):

| Model | MAE | RMSE | MAPE % | Mean pinball | 80% coverage % | 80% width |
|---|---|---|---|---|---|---|
| Ensemble: 0.75 LightGBM + 0.25 Transformer | 3,528 | 4,706 | 1.92 | 1,144 | 86.0 | 13,384 |
| LightGBM quantile + per-hour conformal | 3,668 | 4,902 | 2.00 | 1,184 | 82.3 | 12,602 |
| XGBoost quantile + per-hour conformal | 3,706 | 4,950 | 2.02 | 1,193 | 82.1 | 12,575 |
| Transformer (PatchTST-style, tuned) | 4,680 | 6,032 | 2.55 | 1,473 | 80.9 | 15,729 |
| LSTM (tuned) | 5,392 | 6,870 | 2.96 | 1,696 | 78.8 | 17,248 |
| ETS (weekly) | 5,502 | 7,277 | 3.03 | 1,772 | 78.4 | 17,125 |
| Same hour, last available day | 5,778 | 7,980 | 3.16 | 1,879 | 79.1 | 18,739 |
| Seasonal naive (168 h) | 8,340 | 11,078 | 4.60 | 2,686 | 76.0 | 25,816 |

- **Tuning helped, LightGBM is still the best single model.** Against v1 on the test year ([`results/deep_v1.csv`](results/deep_v1.csv): MAE 5,702 for the
  Transformer, 6,182 for the LSTM), MAE fell 17.9% and 12.8%; both now beat ETS. The
  Transformer is still 28% worse than LightGBM on MAE.
- Among single models, LightGBM has the lowest MAE in 11 of 12 months; in November the Transformer is level
  (3.950 vs 3.953 GW)
  ([`results/model_comparison_by_month_gw.csv`](results/model_comparison_by_month_gw.csv)).
- Likely reason: about 1,500 forecast days of history is small for a neural net, while
  LightGBM gets the lag and weather features ready-made.

### XGBoost and an ensemble

- **XGBoost** ([`src/models/xgb.py`](src/models/xgb.py)) reuses LightGBM's pipeline (features,
  target, monthly refit, per-hour conformal margins) with XGBoost quantile trees. Four settings
  were compared on the validation year, with LightGBM run alongside as a reference
  ([`results/xgb_tuning.csv`](results/xgb_tuning.csv)):

  | Setup | MAE | Mean pinball |
  |---|---|---|
  | LightGBM (reference) | 3,378 | 1,113 |
  | XGBoost, 63 leaves (LightGBM-like) | 3,358 | 1,104 |
  | XGBoost, depth 6 | **3,336** | **1,102** |
  | XGBoost, depth 8 | 3,359 | 1,110 |
  | XGBoost, 63 leaves, half learning rate, 1,000 trees | 3,338 | 1,105 |

  Depth 6 was about 1% better than LightGBM on validation, but on the test year it is about
  1% worse (MAE 3,706 vs 3,668, pinball 1,193 vs 1,184;
  [`results/xgb.csv`](results/xgb.csv)). The two libraries are within noise of each other:
  the same features limit both.
- **Ensemble** ([`src/models/ensemble.py`](src/models/ensemble.py)): a weighted average of the
  LightGBM and Transformer forecasts, each of p10/p50/p90 separately. The Transformer weight
  was chosen on the validation year from 0 to 1 in steps of 0.05
  ([`results/ensemble_weights.csv`](results/ensemble_weights.csv)); 0.25 had the lowest
  pinball loss and was applied once to the test year
  ([`results/ensemble.csv`](results/ensemble.csv)).
  - It is the best model on the test year: MAE 3,528 (3.8% below LightGBM), RMSE 4,706
    (-4.0%), mean pinball 1,144 (-3.4%). The two models make different errors, so averaging
    cancels part of them.
  - Its intervals are too wide: 86.0% coverage for a nominal 80%, because averaging two
    separately calibrated intervals is not itself calibrated. Re-running the conformal step on
    the blend would fix this.
  - The Transformer settings were also chosen on the validation year, so the validation
    numbers for the ensemble are slightly optimistic; the test year is not affected.
  - The API and the reserve optimizer still use LightGBM alone, which needs no PyTorch at
    serving time.

### Failure analysis: the 20 worst days

The 20 test days with the highest daily MAE for LightGBM, from
[`results/worst_days.csv`](results/worst_days.csv) and
[`results/worst_days_summary.csv`](results/worst_days_summary.csv). Tags are rules on data
known after the fact (thresholds in `src/eval/compare.py`).

| Tag | Share of worst 20 | Share of all test days |
|---|---|---|
| Demand fell more than 8% vs the same weekday a week earlier | 40% | 8.2% |
| Public holiday | 25% | 4.9% |
| Daily mean temperature at least 2 °C below the month's average | 20% | 3.6% |
| Day next to a holiday | 10% | 9.8% |
| Temperature at least 2 °C above the month's average | 0% | 4.9% |
| No tag | 40% | 68.0% |

- **Over-forecasting dominates:** LightGBM forecast too high on 16 of the 20 days. The model
  misses sudden drops, not peaks.
- **Holidays:** Guru Nanak's Birthday, Janmashtami, Diwali, Buddha Purnima, Independence Day
  and Holi are on the list. Holiday flags exist, but each holiday appears only 4-5 times in
  training.
- **Cool spells:** the worst day, 2023-05-01 (13.8 GW MAE), was 4.25 °C cooler than an
  average May day and demand was 15.9% below the week before; 2023-05-03 looks the same.
- **No heatwaves** among the worst days: hot days raise demand in ways the lags and weather
  features already track.
- On these days the tuned Transformer beats LightGBM 19 times out of 20 and the LSTM 11. This is
  partly selection bias (days were picked because LightGBM did badly), but it suggests an
  ensemble may help on unusual days.

## Reserve decision

`src/optimize/reserve.py` turns the LightGBM P10/P50/P90 forecast into a supply commitment for
each hour. Demand above the commitment costs `shortfall` per MWh; unused commitment costs
`surplus` per MWh. The **newsvendor** policy commits the forecast quantile at the critical
ratio shortfall / (shortfall + surplus), read from a split normal through P10/P50/P90. It is
compared with fixed margins of 0%, 3% and 5% above P50, and with the best fixed margin
**chosen in hindsight on the test year itself**, which no real operator could pick in advance.

> **The costs are assumptions, not real tariffs** ([`configs/costs.toml`](configs/costs.toml)).
> Base case: shortfall INR 10,000/MWh (near the Indian power exchange price ceiling), surplus
> INR 2,000/MWh. Results hold only under these assumptions.

Simulated over the whole test year, from [`results/optimizer.csv`](results/optimizer.csv)
(cost in INR crore, energy in MWh):

| Scenario (shortfall / surplus) | Policy | Total cost | Shortfall hours | Shortfall MWh | Surplus MWh |
|---|---|---|---|---|---|
| Base (10,000 / 2,000) | Newsvendor | 11,815 | 931 | 1,974,884 | 49,202,568 |
| | Fixed 3% | 13,212 | 684 | 1,766,129 | 57,231,233 |
| | Fixed 1.8% (best in hindsight) | 12,038 | 1,522 | 4,054,307 | 39,919,417 |
| Cheap shortfall (4,000 / 2,000) | Newsvendor | 8,549 | 2,341 | 6,044,486 | 30,658,414 |
| | Fixed 0.6% (best in hindsight) | 8,663 | 3,000 | 9,015,988 | 25,281,103 |
| Costly shortfall (20,000 / 1,000) | Newsvendor | 8,715 | 226 | 494,822 | 77,258,048 |
| | Fixed 3.8% (best in hindsight) | 8,884 | 410 | 966,976 | 69,498,743 |

- **Newsvendor beats every fixed margin** whenever costs are asymmetric. In the base case it is
  10.6% cheaper than the best configured rule (fixed 3%) and 1.85% cheaper than the best fixed
  margin chosen in hindsight. Against the hindsight-tuned margin, savings are 1.31% to 1.90%
  across scenarios.
- **Why:** a fixed margin adds the same share every hour. The newsvendor adds reserve where the
  forecast interval is wide and less where it is narrow, so it has fewer shortfall hours than
  the hindsight margin (931 vs 1,522) and pays for it with 23% more surplus MWh.
- **Symmetric costs:** the critical ratio is 0.5, so the newsvendor commits P50 and equals
  the 0% rule.
- The fixed rules need the right percentage for each cost ratio (0.6% to 3.8% in hindsight);
  the newsvendor adjusts by itself.
- The full table also lists fixed 0% and 5% for every scenario.

## Serving and monitoring

**API** (`src/serve/app.py`, FastAPI):

```bash
curl -X POST localhost:8000/forecast -H "Content-Type: application/json" \
     -d '{"date": "2023-06-15", "scenario": "base"}'
```

- **Response:** for each of the 24 hours, `p10`, `p50`, `p90`, the recommended supply
  `commit_mw` and `reserve_mw` (= `commit_mw - p50`), plus the critical ratio used.
- **Scenarios:** `scenario` picks a cost scenario from `configs/costs.toml`.
- **`GET /health`** returns the servable date range.
- **Validation:** an unknown scenario, a bad date or a date outside the range returns 422.
- **Logging:** every request is logged with its latency.
- **Model:** LightGBM trained once on data before 2023-05-01 and saved to
  `models/lightgbm.pkl` (trained on first start if missing).
- **Servable days:** the test year only, so every served forecast is out of sample. Demand
  features use only data before 10:00 the day before, as in the backtest.
- **Not monthly retrained:** the served model is never retrained, unlike the backtest, which
  refits monthly.

**Latency** ([`results/latency.json`](results/latency.json)): over 200 requests for random
test days, p50 88.8 ms, p95 103.9 ms, p99 120.8 ms. Measured in-process with FastAPI's
TestClient (no network) on a laptop CPU.

**Drift** (`src/monitor/drift.py`, [`results/drift.csv`](results/drift.csv)): population
stability index (PSI) per test month. PSI under 0.1 is stable, 0.1 to 0.25 is a moderate
shift, 0.25 and above is drift.

- **Inputs** (temperature, humidity, 48 h and 168 h demand lags): each month is compared with
  the same month a year earlier, so normal seasons are not flagged.
- **Forecast error** (absolute P50 error): each month is compared with the 90 days before it.
- **Totals:** of 57 checks, 34 are stable, 16 moderate and 7 drift.
- **Temperature and humidity drift:** August, October and November 2023. October and November
  were about 4.6-4.7% warmer than a year earlier.
- **Error drift:** December 2023 error fell 49.5% and March 2024 error rose 74.9%, each
  against the 90 days before. Both follow the seasonal error pattern (low in winter), so a
  90-day reference also flags seasonal change. A same-month-last-year error reference needs a
  second backtest year.

**Docker:** `docker compose up --build` builds `docker/Dockerfile`. The image holds only the
core dependencies: no torch, statsmodels or mlflow. It mounts `data/` read-only and `models/`
for the artifact.

**CI** (`.github/workflows/ci.yml`): ruff, pytest and a Docker image build. Raw data is not in
the repository, so tests that need it skip. The others run on synthetic data and include
end-to-end backtest smoke tests of LightGBM and the deep models, the leakage checks and the API.

## How to run

Requires Python 3.13 and `make`.

```bash
make setup                      # create .venv, install core + train + dev dependencies
# download raw data into data/raw/ (see data/README.md)
make data                       # fetch weather, write results/data_validation.json
make eda                        # re-run notebooks/01_eda.ipynb
make backtest                   # baselines, LightGBM, LSTM, Transformer, comparison, reserve
make test                       # pytest
make lint                       # ruff
make serve                      # API on localhost:8000 (trains models/lightgbm.pkl if missing)
make latency                    # results/latency.json
make monitor                    # results/drift.csv
docker compose up --build       # API in Docker on localhost:8000
```

On Windows without `python` on PATH: `make setup PYTHON="py -3.13"`.

## Repository layout

```
src/
  data/       loaders, validation, weather
  features/   calendar, lags, weather, holidays
  models/     baselines, LightGBM, LSTM, Transformer
  eval/       backtest.py, metrics.py, compare.py (comparison, worst days)
  optimize/   reserve decision (newsvendor vs fixed margin)
  serve/      FastAPI app, latency measurement
  monitor/    PSI drift checks
configs/      deep model settings and seeds, cost assumptions
tests/        data, metrics, leakage, reserve and API tests
docker/       API Dockerfile (docker-compose.yml at the root)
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
- Reserve costs are assumptions, not real tariffs or market prices. The ranking of policies
  holds across the four cost scenarios tried; the rupee totals do not mean anything outside
  them.

## License and attribution

Data: Kaggle dataset by Shubham Vashisht (CC BY 4.0); Mendeley dataset by Mukherjee,
Kalita and Kumar, data from Grid-India (CC BY 4.0); weather data by
[Open-Meteo.com](https://open-meteo.com) (CC BY 4.0).
