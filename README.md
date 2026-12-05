# Day-Ahead Electricity Demand Forecasting for India

Hourly all-India electricity demand forecasts for the next day, with prediction intervals
(P10 / P50 / P90), a reserve optimizer that turns the forecast range into a cost-minimising
supply decision, and a FastAPI service with drift monitoring, Docker and CI.

Every number in this README comes from a file in [`results/`](results/), produced by the
rolling-origin backtest in [`src/eval/backtest.py`](src/eval/backtest.py).

**Sample API call** (first 3 of 24 hours, values in MW rounded; full response in
[`results/sample_forecast.json`](results/sample_forecast.json)):

```bash
curl -X POST localhost:8000/forecast -H "Content-Type: application/json" \
     -d '{"date": "2024-01-15", "scenario": "base"}'
```

```json
{
  "date": "2024-01-15",
  "scenario": "base",
  "critical_ratio": 0.833,
  "hours": [
    {"ts": "2024-01-15T00:00:00+05:30", "p10": 141365, "p50": 145925, "p90": 152118,
     "commit_mw": 150600, "reserve_mw": 4675},
    {"ts": "2024-01-15T01:00:00+05:30", "p10": 136940, "p50": 141995, "p90": 147989,
     "commit_mw": 146520, "reserve_mw": 4525},
    {"ts": "2024-01-15T02:00:00+05:30", "p10": 133174, "p50": 138935, "p90": 146579,
     "commit_mw": 144705, "reserve_mw": 5770},
    ...
  ]
}
```

`p10`/`p50`/`p90` are the forecast range; `commit_mw` is the supply the reserve optimizer
recommends for the base cost scenario (shortfall 5× costlier than surplus, so it commits the
83rd percentile).

## Results at a glance

Test year 2023-05-01 to 2024-04-30 (366 days, 8,784 hours), forecast made at 10:00 the day
before.

| | Result | Source |
|---|---|---|
| Best model | Ensemble of LightGBM (0.75) and a PatchTST-style Transformer (0.25) | [`model_comparison.csv`](results/model_comparison.csv) |
| Accuracy | MAE 3,528 MW, MAPE 1.92%: 57.7% lower MAE than seasonal naive (8,340 MW) | same |
| Best single model | LightGBM: MAE 3,668 MW, MAPE 2.00% (56.0% below seasonal naive) | same |
| Prediction intervals | LightGBM 80% interval covers 82.3% of hours; pinball loss 1,184 vs 2,686 for seasonal naive | same |
| Reserve decision | Newsvendor policy 10.6% cheaper than a fixed 3% margin (base cost assumptions) | [`optimizer.csv`](results/optimizer.csv) |
| API latency | p95 103.9 ms per forecast (in-process) | [`latency.json`](results/latency.json) |

Weather inputs are observed, not forecast, so accuracy is optimistic for live use
(see [Limitations](#limitations)).

## Contents

- [Problem](#problem)
- [Architecture](#architecture)
- [Data](#data)
- [Method](#method)
- [Results](#results)
- [Ablations](#ablations)
- [Failure analysis](#failure-analysis)
- [Reserve decision](#reserve-decision)
- [Serving and monitoring](#serving-and-monitoring)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [How I would deploy this in production](#how-i-would-deploy-this-in-production)

## Problem

A grid operator must schedule tomorrow's generation today. Scheduling too much wastes money;
scheduling too little risks shortfalls. Weather and renewables make demand uncertain, so the
right decision depends on the forecast *range*, not one number.

This project builds:
1. A day-ahead hourly forecaster with 10th, 50th and 90th percentile outputs.
2. A reserve optimizer that picks a margin to minimise expected cost under asymmetric
   shortfall and surplus costs.
3. A FastAPI service with drift monitoring, packaged with Docker and tested in CI.

**Forecast rule:** the forecast for day D is made at 10:00 on day D-1, so the last known
demand hour is D-1 09:00. Every feature respects this cut-off, and every model is scored with
the same rolling-origin backtest with time-based splits.

## Architecture

```mermaid
flowchart LR
    K[Kaggle hourly demand] --> L
    M[Mendeley Grid-India<br/>April 2024 correction] --> L
    W[Open-Meteo weather] --> L
    L[Load, validate, correct<br/>src/data] --> F[Features<br/>src/features]
    F --> B[Baselines<br/>naive, ETS]
    F --> T[LightGBM / XGBoost<br/>quantile + conformal]
    F --> D[LSTM / Transformer<br/>quantile heads]
    T --> E[Ensemble]
    D --> E
    BT[Rolling-origin backtest<br/>src/eval] -.scores.-> B
    BT -.scores.-> T
    BT -.scores.-> D
    BT -.scores.-> E
    T --> R[Reserve optimizer<br/>newsvendor]
    T --> API[FastAPI<br/>Docker]
    R --> API
    API --> MON[Drift checks<br/>PSI]
```

The API serves the LightGBM model (no PyTorch needed at serving time). CI runs ruff, pytest
and a Docker build on every push.

## Data

| Source | Content | License |
|---|---|---|
| [Kaggle: Hourly Load India](https://www.kaggle.com/datasets/shubhamvashisht/hourly-load-india-electrical-load-forecasting) | All-India + 5 regional grids, hourly, Jan 2019 - Apr 2024 | CC BY 4.0 |
| [Mendeley: Grid-India demand, solar, wind](https://doi.org/10.17632/y58jknpgs8.2) | All-India demand, solar, wind, hourly, Jan 2024 - Jun 2025 | CC BY 4.0 |
| [Open-Meteo historical archive](https://open-meteo.com) | Hourly temperature and humidity, one city per region | CC BY 4.0 |

Raw data is not committed. Download steps: [`data/README.md`](data/README.md).

**Validation** ([`results/data_validation.json`](results/data_validation.json)):
- 46,728 hourly rows, 2019-01-01 to 2024-04-30 (IST). No missing hours, no duplicate
  timestamps, no implausible values.
- National demand equals the sum of the 5 regions to within 0.02 MW.

**April 2024 correction.** The two demand sources agree in Jan-Mar 2024 (correlation 0.9983)
but diverge in April 2024. Checked against official Ministry of Power figures, Kaggle is wrong
and Mendeley is right:

| April 2024 | Official | Kaggle | Mendeley |
|---|---|---|---|
| Energy (BU) | 144.25 - 144.89 | 134.23 | 144.28 |
| Peak (GW) | 224.18 | 219.43 | 223.07 |

April 2024 national demand is replaced with Mendeley values; regional values for that month
are set to missing. Raw files are never edited. Details:
[`data/README.md`](data/README.md#corrections).

### Exploratory findings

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
- **Outliers:** 29 days with robust z-score above 4, clustered after Diwali and in unusually
  cool or hot spells. The 2020 lockdown is a weeks-long shift, not a point outlier.

## Method

### Backtest

[`src/eval/backtest.py`](src/eval/backtest.py) is the only evaluation path. For each day D, a
model receives all data before D-1 10:00 plus the exogenous inputs (weather) for D, and must
return P10/P50/P90 for D's 24 hours.

- **Test year:** 2023-05-01 to 2024-04-30.
- **Validation year:** 2022-05-01 to 2023-04-30, used to choose settings for the deep models,
  XGBoost and the ensemble. Each chosen setting was then run on the test year once.
- **Refit:** tree and deep models retrain at the first forecast of each month on all history
  before that cut-off.
- **Leakage test:** corrupts every value after the forecast time and checks that forecasts do
  not change. A deliberately leaky model is included to prove the test catches leaks. Every
  model (baselines, LightGBM, XGBoost, LSTM, Transformer) passes it in `tests/`.

**Metrics** ([`src/eval/metrics.py`](src/eval/metrics.py)): MAE, RMSE and MAPE of P50; pinball
loss for each quantile (mean of the three is the main ranking metric); coverage and width of
the P10-P90 interval (nominal 80%).

### Features

Built in [`src/features/build.py`](src/features/build.py). The target is demand divided by
`level`, the mean of the last 168 known hours, so the model learns the shape of demand and the
level carries the year-on-year growth.

| Group | Features |
|---|---|
| Demand (÷ level) | `lag_24` (hours 00-09 only, because later hours are unknown at 10:00), `lag_48`, `lag_168`, `last_obs` (D-1 09:00), `mean_24` |
| Calendar | hour, day of week, month, day of year; India holiday flag, Diwali, Holi, two days after Diwali, 2020 lockdown |
| Weather (target day) | national and 5 regional temperatures, humidity, heat index, cooling degree hours above 24 °C, daily mean and max temperature, daily cooling degree hours |

The deep models get the same information as a 192-step hourly sequence (168 known hours plus
the 24 target hours), with calendar fields as sin/cos pairs and, after tuning, the 24/48/168 h
demand lags on each target step, masked to zero where not yet known at 10:00.

### Models

| Model | Code | Notes |
|---|---|---|
| Seasonal naive | [`baselines.py`](src/models/baselines.py) | Same hour a week earlier |
| Same hour, last available day | same | Yesterday for hours 00-09, two days back otherwise |
| ETS | same | Weekly seasonality on a 28-day window |
| LightGBM quantile | [`lgbm.py`](src/models/lgbm.py) | One model per quantile; intervals widened by split conformal prediction |
| XGBoost quantile | [`xgb.py`](src/models/xgb.py) | LightGBM's pipeline with XGBoost trees |
| LSTM | [`deep.py`](src/models/deep.py) | Bidirectional, 1 layer, pinball loss |
| Transformer | same | PatchTST-style: one token per 24-hour patch, pinball loss |
| Ensemble | [`ensemble.py`](src/models/ensemble.py) | Weighted average of LightGBM and Transformer quantiles |

**Intervals:** raw quantile models are too narrow (54.4% coverage for a nominal 80%). Split
conformalized quantile regression fixes this: at each refit the P10/P90 models are trained
without the last 56 days, and their errors on those days set a margin per hour of day that
widens the interval. The deep models use the same procedure.

## Results

All models, test year, from [`results/model_comparison.csv`](results/model_comparison.csv)
(MW, sorted by mean pinball loss; secondary LightGBM variants are under
[Ablations](#ablations)):

| Model | MAE | RMSE | MAPE % | Mean pinball | 80% coverage % | 80% width |
|---|---|---|---|---|---|---|
| Ensemble: 0.75 LightGBM + 0.25 Transformer | **3,528** | **4,706** | **1.92** | **1,144** | 86.0 | 13,384 |
| LightGBM quantile + per-hour conformal | 3,668 | 4,902 | 2.00 | 1,184 | 82.3 | 12,602 |
| XGBoost quantile + per-hour conformal | 3,706 | 4,950 | 2.02 | 1,193 | 82.1 | 12,575 |
| Transformer (PatchTST-style, tuned) | 4,680 | 6,032 | 2.55 | 1,473 | 80.9 | 15,729 |
| LSTM (tuned) | 5,392 | 6,870 | 2.96 | 1,696 | 78.8 | 17,248 |
| ETS (weekly) | 5,502 | 7,277 | 3.03 | 1,772 | 78.4 | 17,125 |
| Same hour, last available day | 5,778 | 7,980 | 3.16 | 1,879 | 79.1 | 18,739 |
| Seasonal naive (168 h) | 8,340 | 11,078 | 4.60 | 2,686 | 76.0 | 25,816 |

- **Against seasonal naive:** MAE is 57.7% lower for the ensemble and 56.0% lower for
  LightGBM; against ETS, the strongest classical baseline, 35.9% and 33.3% lower.
- **Tree models lead the single models.** LightGBM has the lowest MAE in 11 of 12 months
  among LightGBM, LSTM and Transformer; in November the Transformer is level (3.950 vs
  3.953 GW) ([`model_comparison_by_month_gw.csv`](results/model_comparison_by_month_gw.csv)).
- **Deep models lose to LightGBM** even after tuning: the Transformer has 28% higher MAE.
  About 1,500 forecast days of history is small for a neural net, while LightGBM gets the
  lag and weather features ready-made.
- **The ensemble wins** because the Transformer makes different errors from LightGBM, but
  its intervals are too wide (86.0% coverage for 80% nominal): averaging two calibrated
  intervals is not itself calibrated.
- **Intervals:** LightGBM's per-hour conformal margins keep every hour of day between 79.8%
  and 84.2% coverage ([`coverage_by_hour.csv`](results/coverage_by_hour.csv)).

| | |
|---|---|
| ![Error by hour](results/figures/error_by_hour.png) | ![MAE by month](results/figures/model_comparison_by_month.png) |

LightGBM error is lowest for hours 00-09 (2.75-3.42 GW), where yesterday's value is known,
and highest at 14:00 (4.72 GW) ([`error_by_hour_gw.csv`](results/error_by_hour_gw.csv)).

### Error on extreme days

Mean daily MAE in GW by day type, from
[`results/error_by_day_type_gw.csv`](results/error_by_day_type_gw.csv). Day types are rules
in `src/eval/compare.py`: hot/cool = daily mean temperature at least 2 °C above/below the
month's average; demand drop/surge = daily demand more than 8% below/above the same weekday a
week earlier (known only after the fact). A day can have several types.

| Day type | Days | Seasonal naive | ETS | LightGBM | Transformer | Ensemble |
|---|---|---|---|---|---|---|
| All days | 366 | 8.34 | 5.50 | 3.67 | 4.68 | 3.53 |
| Public holiday | 18 | 11.02 | 8.31 | 5.23 | 6.57 | 5.18 |
| Next to a holiday | 36 | 9.46 | 6.85 | 4.57 | 5.48 | 4.47 |
| Hot (≥ 2 °C above month average) | 18 | 5.50 | 7.67 | 3.61 | 4.26 | 3.50 |
| Cool (≥ 2 °C below month average) | 13 | 14.79 | 7.24 | 5.76 | 5.56 | 5.33 |
| Demand drop > 8% | 30 | 20.49 | 7.45 | 6.31 | 6.37 | 5.92 |
| Demand surge > 8% | 25 | 18.28 | 6.43 | 3.62 | 5.19 | 3.70 |
| None of the above | 249 | 6.25 | 4.81 | 3.27 | 4.29 | 3.11 |

- **Hot days are not hard:** LightGBM error on hot days (3.61 GW) is no higher than on all
  days (3.67). Heat raises demand gradually, which the lags and temperature features track.
- **Holidays, cool spells and demand drops are hard:** LightGBM error is 43% higher on
  holidays, 57% higher on cool days and 72% higher on demand-drop days than on all days.
- **The Transformer beats LightGBM on cool days** (5.56 vs 5.76 GW), one reason the ensemble
  helps.

## Ablations

Each row changes one thing; all numbers are MW on the year named.

**LightGBM** (test year, [`results/lightgbm.csv`](results/lightgbm.csv)):

| Variant | MAE | Mean pinball | 80% coverage % | 80% width |
|---|---|---|---|---|
| Quantile + per-hour conformal (main) | 3,668 | 1,184 | 82.3 | 12,602 |
| Uncalibrated (no conformal step) | 3,664 | 1,269 | 54.4 | 6,926 |
| One conformal margin for all hours | 3,668 | 1,184 | 81.4 | 12,125 |
| Squared-error median instead of quantile | 3,678 | 1,186 | 82.3 | 12,602 |
| No weather features | 3,785 | 1,222 | 82.0 | 12,644 |

- **Conformal calibration** lifts coverage from 54.4% to 82.3% and cuts pinball loss by 6.7%.
- **Per-hour margins:** one margin gives 81.4% overall but only 72.7-77.3% for hours 11-16.
- **Weather** lowers MAE by 3.1% (3,785 to 3,668); being observed, not forecast, this is an
  upper bound.
- **Feature importance** ([`lightgbm_importance.csv`](results/lightgbm_importance.csv), share
  of gain): `lag_48` 29.4%, `lag_24` 9.72%, `last_obs` 8.74%, `lag_168` 8.1%, `mean_24`
  6.51%, day of week 6.36%, day of year 5.54%, daily max temperature 5.24%.

**Deep models** (validation year,
[`deep_tuning_lstm.csv`](results/deep_tuning_lstm.csv),
[`deep_tuning_transformer.csv`](results/deep_tuning_transformer.csv)):

| Setup | LSTM MAE | LSTM pinball | Transformer MAE | Transformer pinball |
|---|---|---|---|---|
| v1: 40 epochs from scratch, one window per day | 5,255 | 1,670 | 4,832 | 1,521 |
| + 24/48/168 h lag inputs on target steps | **4,607** | **1,470** | 4,680 | 1,472 |
| + a window every 3 h (LSTM) / 1 h (Transformer), 10 epochs | 4,651 | 1,471 | 4,736 | 1,487 |
| + fine-tune last month's network 2 epochs | 4,884 | 1,606 | **4,503** | **1,439** |

- **Lag inputs** help both models most clearly (LSTM pinball -12.0%, Transformer -3.2%).
- **Fine-tuning** helps the Transformer but hurts the LSTM.
- The best setup per model went to the test year, where MAE fell 12.8% (LSTM) and 17.9%
  (Transformer) against v1 ([`deep_v1.csv`](results/deep_v1.csv)).

**XGBoost vs LightGBM** (validation year, [`xgb_tuning.csv`](results/xgb_tuning.csv)):

| Setup | MAE | Mean pinball |
|---|---|---|
| LightGBM (reference) | 3,378 | 1,113 |
| XGBoost, 63 leaves (LightGBM-like) | 3,358 | 1,104 |
| XGBoost, depth 6 | **3,336** | **1,102** |
| XGBoost, depth 8 | 3,359 | 1,110 |
| XGBoost, 63 leaves, half learning rate, 1,000 trees | 3,338 | 1,105 |

Depth 6 was about 1% better than LightGBM on validation and about 1% worse on the test year
(pinball 1,193 vs 1,184, [`xgb.csv`](results/xgb.csv)): the libraries are within noise of
each other, limited by the same features.

**Ensemble weight** (validation year,
[`ensemble_weights.csv`](results/ensemble_weights.csv)): Transformer weights from 0 to 1 in
steps of 0.05. Pinball loss falls from 1,113 (LightGBM alone) to 1,067 at 0.25, then rises
to 1,439 (Transformer alone). 0.25 was applied once to the test year
([`ensemble.csv`](results/ensemble.csv)).

## Failure analysis

The 20 test days with the highest daily MAE for LightGBM
([`worst_days.csv`](results/worst_days.csv),
[`worst_days_summary.csv`](results/worst_days_summary.csv)):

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
  and Holi are on the list. Each holiday appears only 4-5 times in training.
- **Cool spells:** the worst day, 2023-05-01 (13.8 GW MAE), was 4.25 °C cooler than an
  average May day and demand was 15.9% below the week before; 2023-05-03 looks the same.
- **No heatwaves** among the worst days, matching the extreme-day table.
- On these days the tuned Transformer beats LightGBM 19 times out of 20 and the LSTM 11.
  This is partly selection bias (the days were picked because LightGBM did badly), and it is
  what the ensemble exploits.

## Reserve decision

[`src/optimize/reserve.py`](src/optimize/reserve.py) turns the LightGBM P10/P50/P90 forecast
into a supply commitment for each hour. Demand above the commitment costs `shortfall` per MWh;
unused commitment costs `surplus` per MWh. The **newsvendor** policy commits the forecast
quantile at the critical ratio shortfall / (shortfall + surplus), read from a split normal
through P10/P50/P90. It is compared with fixed margins of 0%, 3% and 5% above P50, and with
the best fixed margin **chosen in hindsight on the test year itself**, which no real operator
could pick in advance.

> **The costs are assumptions, not real tariffs** ([`configs/costs.toml`](configs/costs.toml)).
> Base case: shortfall INR 10,000/MWh (near the Indian power exchange price ceiling), surplus
> INR 2,000/MWh. Results hold only under these assumptions.

Simulated over the test year, from [`results/optimizer.csv`](results/optimizer.csv) (cost in
INR crore, energy in MWh):

| Scenario (shortfall / surplus) | Policy | Total cost | Shortfall hours | Shortfall MWh | Surplus MWh |
|---|---|---|---|---|---|
| Base (10,000 / 2,000) | Newsvendor | 11,815 | 931 | 1,974,884 | 49,202,568 |
| | Fixed 3% | 13,212 | 684 | 1,766,129 | 57,231,233 |
| | Fixed 1.8% (best in hindsight) | 12,038 | 1,522 | 4,054,307 | 39,919,417 |
| Cheap shortfall (4,000 / 2,000) | Newsvendor | 8,549 | 2,341 | 6,044,486 | 30,658,414 |
| | Fixed 0.6% (best in hindsight) | 8,663 | 3,000 | 9,015,988 | 25,281,103 |
| Costly shortfall (20,000 / 1,000) | Newsvendor | 8,715 | 226 | 494,822 | 77,258,048 |
| | Fixed 3.8% (best in hindsight) | 8,884 | 410 | 966,976 | 69,498,743 |

- **Newsvendor beats every fixed margin** whenever costs are asymmetric: 10.6% cheaper than
  fixed 3% in the base case, and 1.31% to 1.90% cheaper than the hindsight-best margin across
  scenarios.
- **Why:** a fixed margin adds the same share every hour. The newsvendor adds reserve where
  the forecast interval is wide and less where it is narrow, so it has fewer shortfall hours
  than the hindsight margin (931 vs 1,522) and pays with 23% more surplus MWh.
- **Symmetric costs:** the critical ratio is 0.5, so the newsvendor commits P50 and equals
  the 0% rule.
- The fixed rules need the right percentage for each cost ratio (0.6% to 3.8% in hindsight);
  the newsvendor adjusts by itself.

## Serving and monitoring

**API** ([`src/serve/app.py`](src/serve/app.py), FastAPI; interactive docs at `/docs`):

```bash
curl localhost:8000/health
curl -X POST localhost:8000/forecast -H "Content-Type: application/json" \
     -d '{"date": "2024-01-15", "scenario": "base"}'
```

- **`POST /forecast`** takes `date` (YYYY-MM-DD) and an optional cost `scenario` from
  `configs/costs.toml` (`base`, `cheap_shortfall`, `costly_shortfall`, `symmetric`). It returns
  the critical ratio and, for each of the 24 hours, `p10`, `p50`, `p90`, the recommended supply
  `commit_mw` and `reserve_mw` (= `commit_mw - p50`), all in MW.
- **`GET /health`** returns the servable date range.
- **Validation:** an unknown scenario, a malformed date or a date outside the range returns
  422.
- **Model:** LightGBM trained once on data before 2023-05-01 and saved to
  `models/lightgbm.pkl` (trained on first start if missing). Servable days are the test year,
  so every served forecast is out of sample; demand features use only data before 10:00 the day
  before.
- **Logging:** every request is logged with its latency.

**Latency** ([`results/latency.json`](results/latency.json)): over 200 requests for random test
days, p50 88.8 ms, p95 103.9 ms, p99 120.8 ms, measured in-process with FastAPI's TestClient
(no network) on a laptop CPU.

**Drift** ([`src/monitor/drift.py`](src/monitor/drift.py),
[`results/drift.csv`](results/drift.csv)): population stability index (PSI) per test month.
Under 0.1 is stable, 0.1 to 0.25 a moderate shift, 0.25 and above drift.

- **Inputs** (temperature, humidity, 48 h and 168 h demand lags) are compared with the same
  month a year earlier, so normal seasons are not flagged. **Forecast error** (absolute P50
  error) is compared with the 90 days before.
- Of 57 checks, 34 are stable, 16 moderate and 7 drift.
- Temperature and humidity drift in August, October and November 2023; October and November
  were about 4.6-4.7% warmer than a year earlier.
- Error drift in December 2023 (error fell 49.5%) and March 2024 (rose 74.9%) follows the
  seasonal error pattern, so a 90-day reference also flags seasonal change.

**Docker:** `docker compose up --build` builds [`docker/Dockerfile`](docker/Dockerfile)
(python:3.13-slim, core dependencies only: no torch, statsmodels or mlflow, non-root user,
health check). It mounts `data/` read-only and `models/` for the model file.

**CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): ruff, pytest and a Docker image
build on every push. Raw data is not in the repository, so tests that need it skip; the rest
run on synthetic data and include leakage checks for every model, backtest smoke tests,
metric and optimizer tests, and API tests.

## How to run

Requires Python 3.13 and `make`; Docker Desktop for the container.

```bash
make setup                      # create .venv, install core + train + dev dependencies
# download raw data into data/raw/ (see data/README.md)
make data                       # fetch weather, write results/data_validation.json
make eda                        # re-run notebooks/01_eda.ipynb
make backtest                   # all models, tuning, ensemble, comparison, reserve optimizer
make test                       # pytest
make lint                       # ruff
make serve                      # API on localhost:8000 (trains models/lightgbm.pkl if missing)
make latency                    # results/latency.json
make monitor                    # results/drift.csv
docker compose up --build       # API in Docker on localhost:8000
```

On Windows without `python` on PATH: `make setup PYTHON="py -3.13"`.

### Repository layout

```
src/
  data/       loaders, validation, weather download
  features/   calendar, demand lags, weather, holidays
  models/     baselines, LightGBM (lgbm.py), XGBoost (xgb.py), LSTM and Transformer (deep.py),
              ensemble
  eval/       backtest.py, metrics.py, compare.py (comparison, worst days, day types), report.py
  optimize/   reserve decision (newsvendor vs fixed margin)
  serve/      FastAPI app, latency measurement, sample response (sample.py)
  monitor/    PSI drift checks
configs/      deep model settings and seeds, cost assumptions
tests/        data, features, leakage, metrics, deep models, reserve and API tests
docker/       API Dockerfile (docker-compose.yml at the root)
notebooks/    exploration only
results/      metrics, predictions, figures, notes (committed)
data/         raw/ and processed/ are git-ignored; README.md has download steps
docs/         PLAN.md, the original build plan
```

## Limitations

- **Observed weather:** the target day's weather is the observed value, standing in for a
  weather forecast. Live forecasts are less accurate, so live error would be higher than the
  numbers here, by an amount not measured.
- **National demand only.** One city per region represents regional weather, and regional
  data ends in March 2024.
- **One test year.** Model rankings with small gaps (LightGBM vs XGBoost, about 1%) are
  within noise.
- **Ensemble intervals are over-wide** (86.0% coverage for 80% nominal) until the blend is
  recalibrated.
- **Reserve costs are assumptions,** not real tariffs or market prices. The policy ranking
  holds across the four cost scenarios tried; the rupee totals mean nothing outside them.
- **The served model is static:** trained once, unlike the backtest, which refits monthly. The
  API serves LightGBM, not the ensemble.
- **Day-type tags** for demand drops and surges use actual demand, so they describe failures
  after the fact and cannot be used as forecast features.

## Next steps

1. **Recalibrate the ensemble:** run the conformal step on the blended forecast to bring
   coverage back to 80%.
2. **Rain and cloud cover features:** cool spells and demand drops are the largest error
   source; rain cools the air and cuts irrigation pumping, and cloud changes rooftop solar.
3. **Richer holiday features:** holiday type, bridge days and each holiday's typical effect.
4. **Forecast-grade weather:** evaluate with archived weather forecasts (or realistic noise on
   observed weather) to measure live accuracy honestly.
5. **Net load:** forecast demand minus solar and wind with the Mendeley Grid-India series.
6. **Regional forecasts** reconciled to the national total.
7. **External benchmark:** compare against an operator's own day-ahead forecast (ENTSO-E on
   the Open Power System Data time series).

## How I would deploy this in production

- **Daily job at D-1 09:30:** pull demand up to 09:00 from Grid-India, pull the day-ahead
  weather forecast for each region, build features with the same code as the backtest, and
  write P10/P50/P90 and the reserve recommendation to a forecast table. A scheduler (cron,
  Airflow or a cloud scheduler) runs it; the API reads the stored forecast instead of
  computing it per request.
- **Fallbacks:** if demand data is late, forecast from the last available hour (the backtest
  already handles missing `lag_24`); if weather is missing, use the no-weather model (3.2%
  higher MAE in the ablation); if everything fails, serve the same hour, last available day
  baseline and flag the response.
- **Monthly retraining with a gate:** retrain on all history, backtest the candidate on the
  last 8 weeks with the same harness, and promote it only if its pinball loss is no worse than
  the live model's. Register models and metrics in MLflow and keep the previous model for
  one-command rollback.
- **Recalibrate intervals** at every retrain with the conformal step, and track rolling 80%
  coverage per hour as a service-level metric.
- **Monitoring:** log every forecast with its inputs; join actuals the next day; run the PSI
  checks weekly with a same-month-last-year error reference; alert on coverage below 75% or
  error drift two weeks in a row.
- **Serving:** the existing Docker image behind a load balancer with two replicas, health
  checks, and request logs shipped to central logging. Inputs stay validated at the API
  boundary.
- **Reserve costs** come from the operator's real settlement prices and are reviewed each
  quarter, since the decision depends directly on them.

## License and attribution

Data: Kaggle dataset by Shubham Vashisht (CC BY 4.0); Mendeley dataset by Mukherjee, Kalita
and Kumar, data from Grid-India (CC BY 4.0); weather data by
[Open-Meteo.com](https://open-meteo.com) (CC BY 4.0).
