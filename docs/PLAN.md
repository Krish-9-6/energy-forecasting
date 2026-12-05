# Project: Day-Ahead Electricity Demand Forecasting + Reserve Decision (India)

Put this file in the repo root. Copy the "CLAUDE.md" block into `CLAUDE.md`. Then paste one phase prompt at a time into Claude Code.

---

## CLAUDE.md (copy into repo root)

```
# Project rules
- Goal: day-ahead hourly electricity demand forecast for India with prediction intervals, plus a reserve-decision optimizer, served as an API.
- Python 3.11, uv or venv. Libraries: pandas, numpy, scikit-learn, lightgbm, pytorch, statsmodels, fastapi, pydantic, pytest, ruff, mlflow.
- NEVER leak the future: all splits are by time. Features may use only data available at forecast time (day D-1, 10:00) for day D.
- Every model is evaluated with the same rolling-origin backtest in src/eval/backtest.py. No ad-hoc evaluation in notebooks.
- Every claim in the README must come from a saved results file in results/. No invented numbers.
- Write tests for data loading, feature leakage and metrics. Run `pytest` and `ruff check` before saying a phase is done.
- Do not commit raw data. Commit data/README.md with download steps and licenses.
- Keep commits small, one per task.
```

---

## Problem statement

Grid operators must forecast next-day demand. Over-forecasting wastes generation and reserve cost, under-forecasting risks shortfalls. Weather swings and renewables add uncertainty, so the best decision depends on the forecast range, not a single number.

Build: (1) a day-ahead hourly forecaster with 10/50/90 percentile outputs, (2) a reserve optimizer that picks reserve margin to minimize expected cost under asymmetric costs, (3) a served API with monitoring.

## Data (check each license before publishing)

| Role | Source | License |
|---|---|---|
| Main: all-India + 5 regional grids, hourly, 2019-01-01 to 2024-04-30 (46,728 rows) | Kaggle: "Hourly Load India - Electrical Load Forecasting" (shubhamvashisht) | CC BY 4.0 |
| Reference + April 2024 correction: all-India demand, solar, wind, hourly, 2024-01-01 to 2025-06-24 | Mendeley Data, DOI 10.17632/y58jknpgs8.2 (Grid-India data) | CC BY 4.0 |
| Weather: hourly temperature + humidity, one city per region | Open-Meteo historical API (archive-api.open-meteo.com) | CC BY 4.0 |
| Baseline vs an operator's own forecast (optional) | Open Power System Data time series (load plus ENTSO-E day-ahead load forecast), data.open-power-system-data.org/time_series | check |
| Comparison with published papers (optional) | PJM hourly energy consumption | check |

Dropped: IEEE DataPort Delhi dataset (needs a paid subscription). Kaggle April 2024 is
corrected with Mendeley values; evidence in `data/README.md`.

If a dataset needs a login, download it manually into `data/raw/` and let Claude Code write the loader.

## Repo structure

```
energy-forecast/
  CLAUDE.md
  PLAN.md
  README.md
  data/ (raw/, processed/, README.md)
  src/
    data/        # loaders, cleaning, validation
    features/    # calendar, lags, rolling, weather, holidays
    models/      # naive, lightgbm, lstm, transformer, quantile heads
    eval/        # backtest.py, metrics.py
    optimize/    # reserve decision
    serve/       # fastapi app, schemas
    monitor/     # drift checks
  tests/
  notebooks/     # exploration only
  results/       # metrics json/csv, figures (committed)
  docker/
  .github/workflows/ci.yml
```

---

## Phase 0: Setup (half a day)

Prompt:
```
Read PLAN.md and CLAUDE.md. Create the repo structure, pyproject.toml, ruff and pytest config, a Makefile (setup, test, lint, backtest), and an empty CI workflow. Do not write model code yet. Show me the tree when done.
```
Done when: `make test` and `make lint` run clean.

## Phase 1: Data and EDA (days 1-3)

Prompt:
```
Write loaders in src/data for the demand and weather files in data/raw/. Validate: hourly continuity, duplicate timestamps, missing values, timezone, units. Report gaps. Write tests. Then create notebooks/01_eda.ipynb with plots for daily and weekly seasonality, yearly trend, load vs temperature, holiday effects, and outliers. Save key figures in results/figures/. Summarize findings in results/eda_notes.md.
```
Done when: gap and outlier handling is documented, tests pass.

## Phase 2: Backtest harness and baselines (days 4-6)

Prompt:
```
Implement src/eval/backtest.py: rolling-origin evaluation. For each test day D, train data ends at D-1, forecast made at D-1 10:00 for the 24 hours of D. Metrics in src/eval/metrics.py: MAE, RMSE, MAPE, pinball loss for quantiles 0.1/0.5/0.9, and 80% interval coverage. Implement baselines: seasonal naive (same hour last week), same hour yesterday, and a simple ETS or SARIMA. Write a leakage test that fails if any feature uses data after the forecast time. Save results to results/baselines.csv.
```
Done when: the leakage test exists and baseline numbers are saved.

## Phase 3: Features and LightGBM (days 7-10)

Prompt:
```
Add src/features: hour, day of week, month, holiday flags (India), lags (24h, 48h, 168h) that respect the forecast time, rolling means, temperature, humidity, and temperature interactions (heat index, cooling degree hours). Train LightGBM for point forecasts and for quantiles 0.1/0.5/0.9. Run it through the same backtest. Add feature importance and error-by-hour and error-by-month plots. Log runs in MLflow. Save results to results/lightgbm.csv.
```
Done when: LightGBM beats seasonal naive in the backtest, and you can explain which features matter.

## Phase 4: Deep models (days 11-15)

Prompt:
```
Implement an LSTM and a small Transformer (or PatchTST-style) in src/models with quantile outputs trained with pinball loss. Use the same features and backtest. Keep training reproducible (seeds, config files). Compare all models in results/model_comparison.csv with MAE, RMSE, MAPE, pinball loss and coverage. Add a failure analysis: the 20 worst days, and what they have in common (heatwave, holiday, outage).
```
Done when: a comparison table exists, including cases where deep models lose.

## Phase 5: Reserve optimizer (days 16-18)

Prompt:
```
In src/optimize implement a reserve decision: given a quantile forecast for each hour, choose a reserve margin that minimizes expected cost with asymmetric costs: shortfall_cost per MWh and surplus_cost per MWh (configurable in config/costs.yaml; assumptions must be labeled as assumptions). Use the newsvendor result (critical ratio) as the baseline and compare to a fixed-percentage margin. Simulate over the whole test period and report total cost, number of shortfall hours, and surplus MWh for each policy in results/optimizer.csv.
```
Done when: the optimizer beats a fixed margin in simulation under stated assumptions.

## Phase 6: Serve, monitor, ship (days 19-24)

Prompt:
```
Build src/serve with FastAPI: POST /forecast takes a date and returns hourly p10/p50/p90 and the recommended reserve. Add input validation, a /health endpoint, and latency logging. Add src/monitor with a drift check (PSI or KS) on key features and forecast error, and a script that flags drift. Add Dockerfile and docker-compose. Add GitHub Actions CI that runs ruff, pytest and a small backtest smoke test. Measure p95 latency and save it in results/latency.json.
```
Done when: `docker compose up` serves the API, CI is green.

## Phase 7: README and resume (days 25-28)

Prompt:
```
Write README.md: problem statement, data sources and licenses, architecture diagram (mermaid), how to run, results tables copied from results/ files only, ablations, failure analysis, limitations (cost assumptions are not real, results are for all-India national demand only), and next steps. Add a short "How I would deploy this in production" section. Do not include any number that is not in results/.
```

---

## Evaluation checklist (must be in README)

- MAE and MAPE vs seasonal naive, rolling backtest over at least 1 full year.
- Pinball loss and 80% interval coverage.
- Error on extreme days (heatwave, major holidays).
- Reserve policy cost vs fixed margin, with assumptions stated.
- p95 API latency.
- Comparison with the ENTSO-E day-ahead forecast on the OPSD data (optional, strong signal).

## Extensions (only after the core is done)

- Add national Grid-India demand, solar and wind: forecast net load (demand minus renewables).
- Hierarchical forecasting: state or region level reconciled to national.
- Conformal prediction for better-calibrated intervals.
- Retraining pipeline with scheduled backtests.

## Resume bullets (fill with real numbers from results/)

- Built a day-ahead **load forecaster** on **46K+ hourly all-India observations** with **LightGBM** and **transformer** models, cutting **MAE by X%** vs **seasonal naive**.
- Produced **quantile forecasts** (P10/P50/P90) with **Z% interval coverage** and a **reserve optimizer** that reduced simulated shortfall and surplus cost by **Y%**.
- Shipped a **FastAPI + Docker** service with **CI**, **drift monitoring** and **p95 latency of N ms**.

## Interview talking points

- Why time-based splits and how leakage was prevented.
- Why quantile forecasts and pinball loss, and what coverage means.
- Where deep models lost to LightGBM, and why.
- How the cost assumptions drive the reserve decision.
- What fails on heatwave days, and what you would do next.