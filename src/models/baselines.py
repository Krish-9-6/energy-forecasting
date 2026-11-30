"""Baseline forecasters. Signature and rules: src/eval/backtest.py."""

import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from src.eval.backtest import COLS, FORECAST_HOUR, TARGET

HOUR = pd.Timedelta(hours=1)


def lagged_naive(lag_hours, window_days: int = 56):
    """Point forecast y[t - lag(hour)]. Interval: empirical quantiles of the same rule's
    errors at that hour over the last `window_days` of history."""

    def model(history: pd.DataFrame, exog: pd.DataFrame) -> pd.DataFrame:
        y = history[TARGET]
        recent = y.iloc[-window_days * 24:]
        rows = []
        for ts in exog.index:
            lag = lag_hours(ts.hour) * HOUR
            past = recent[recent.index.hour == ts.hour]
            err = past - y.reindex(past.index - lag).to_numpy()
            q10, q50, q90 = err.quantile([0.1, 0.5, 0.9])
            point = y[ts - lag]
            rows.append((point + q10, point + q50, point + q90))
        return pd.DataFrame(rows, index=exog.index, columns=COLS)

    return model


def same_hour_last_available(hour: int) -> int:
    """Yesterday's value at `hour` is known at D-1 10:00 only for hours before 10:00."""
    return 24 if hour < FORECAST_HOUR else 48


def ets(window_days: int = 28):
    """Additive-error, additive weekly-seasonal ETS, refit every day on the last `window_days`.
    Interval: the model's analytic 80% prediction interval."""

    def model(history: pd.DataFrame, exog: pd.DataFrame) -> pd.DataFrame:
        y = history[TARGET].iloc[-window_days * 24:]
        steps = int((exog.index[-1] - y.index[-1]) / HOUR)
        fit = ETSModel(y.reset_index(drop=True), error="add", seasonal="add",
                       seasonal_periods=168, initialization_method="heuristic").fit(disp=False)
        sf = fit.get_prediction(start=len(y), end=len(y) + steps - 1).summary_frame(alpha=0.2)
        sf = sf.iloc[-len(exog):]
        return pd.DataFrame({"p10": sf["pi_lower"].to_numpy(), "p50": sf["mean"].to_numpy(),
                             "p90": sf["pi_upper"].to_numpy()}, index=exog.index)

    return model


BASELINES = {
    "seasonal_naive_168h": lagged_naive(lambda h: 168),
    "same_hour_last_available": lagged_naive(same_hour_last_available),
    "ets_weekly": ets(),
}
