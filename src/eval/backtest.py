"""Rolling-origin backtest: the only evaluation path for every model (CLAUDE.md).

For each test day D the forecast is made at D-1 10:00 IST. A model is a callable

    model(history, exog) -> DataFrame[p10, p50, p90] indexed by D's 24 hours

- history: every column, rows with ts < cutoff (demand known up to D-1 09:00).
- exog: only `exog_cols` (never the target) for D's 24 hours; its index is the target index.

The harness slices the data, so a model cannot see anything after the cutoff unless it holds
its own reference to the full data. `leaks_future` catches that case.

Run `python -m src.eval.backtest` to backtest the baselines into results/baselines.csv.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.eval.metrics import score

FORECAST_HOUR = 10
TARGET = "national"
COLS = ["p10", "p50", "p90"]
# One full year at the end of the data, after the 2020 lockdown.
TEST_START, TEST_END = "2023-05-01", "2024-04-30"
# The year before, for choosing settings; the test year is then run once with the choice.
VAL_START, VAL_END = "2022-05-01", "2023-04-30"

Model = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


def cutoff_for(day: pd.Timestamp) -> pd.Timestamp:
    return day - pd.Timedelta(days=1) + pd.Timedelta(hours=FORECAST_HOUR)


def forecast_day(model: Model, data: pd.DataFrame, day: pd.Timestamp, exog_cols=()):
    cutoff = cutoff_for(day)
    target = pd.date_range(day, periods=24, freq="h")
    out = model(data.loc[data.index < cutoff], data.loc[target, list(exog_cols)])
    if not out.index.equals(target) or list(out.columns) != COLS:
        raise ValueError(f"{day.date()}: model must return {COLS} for the 24 target hours")
    if out.isna().any().any() or (out["p10"] > out["p50"]).any() or (out["p50"] > out["p90"]).any():
        raise ValueError(f"{day.date()}: forecast has NaN or crossing quantiles")
    return out


def run_backtest(model: Model, data: pd.DataFrame, start=TEST_START, end=TEST_END, exog_cols=()):
    """Hourly predictions with the actual `y` for every day in [start, end]."""
    days = pd.date_range(start, end, freq="D", tz=data.index.tz)
    preds = pd.concat([forecast_day(model, data, d, exog_cols) for d in days])
    preds.insert(0, "y", data.loc[preds.index, TARGET])
    return preds


def leaks_future(make_model: Callable[[pd.DataFrame], Model], data, day, exog_cols=()) -> bool:
    """True if the forecast for `day` changes when data after the cutoff is corrupted.

    `make_model(data)` builds the model, so models holding a reference to the data
    (e.g. feature pipelines) see the corrupted copy. Exogenous columns for the target day
    are left intact: they stand for information available at forecast time.
    """
    cutoff = cutoff_for(day)
    corrupted = data.copy()
    future = corrupted.index >= cutoff
    rng = np.random.default_rng(0)
    for col in corrupted.columns:
        if col in exog_cols:
            continue
        corrupted.loc[future, col] = rng.uniform(1, 1e6, future.sum())
    clean = forecast_day(make_model(data), data, day, exog_cols)
    dirty = forecast_day(make_model(corrupted), corrupted, day, exog_cols)
    return not np.allclose(clean.to_numpy(), dirty.to_numpy())


if __name__ == "__main__":
    import warnings

    from src.data.load import RESULTS, load_demand
    from src.models.baselines import BASELINES

    warnings.filterwarnings("ignore")  # statsmodels convergence chatter
    data = load_demand()[[TARGET]]
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, model in BASELINES.items():
        preds = run_backtest(model, data)
        preds.to_csv(RESULTS / "predictions" / f"{name}.csv")
        rows.append({"model": name, **score(preds), "test_start": TEST_START, "test_end": TEST_END})
        print(name, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "baselines.csv", index=False)
