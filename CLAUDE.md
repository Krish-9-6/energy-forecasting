
```
# Project rules
- Goal: day-ahead hourly electricity demand forecast for India with prediction intervals, plus a reserve-decision optimizer, served as an API.
- Python 3.13, uv or venv. Libraries: pandas, numpy, scikit-learn, lightgbm, xgboost, pytorch, statsmodels, fastapi, pydantic, pytest, ruff, mlflow.
- NEVER leak the future: all splits are by time. Features may use only data available at forecast time (day D-1, 10:00) for day D.
- Every model is evaluated with the same rolling-origin backtest in src/eval/backtest.py. No ad-hoc evaluation in notebooks.
- Every claim in the README must come from a saved results file in results/. No invented numbers.
- Write tests for data loading, feature leakage and metrics. Run `pytest` and `ruff check` before saying a phase is done.
- Do not commit raw data. Commit data/README.md with download steps and licenses.
- Keep commits small, one per task.
```