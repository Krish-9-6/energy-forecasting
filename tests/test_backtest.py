import numpy as np
import pandas as pd
import pytest

from src.data.load import TZ
from src.eval import metrics
from src.eval.backtest import (
    COLS,
    TARGET,
    cutoff_for,
    forecast_day,
    leaks_future,
    run_backtest,
)
from src.models.baselines import BASELINES, same_hour_last_available


def synthetic(weeks=10, seed=0):
    idx = pd.date_range("2023-01-02", periods=weeks * 168, freq="h", tz=TZ, name="ts")
    t = np.arange(len(idx))
    rng = np.random.default_rng(seed)
    y = 150_000 + 20_000 * np.sin(2 * np.pi * t / 24) + 5_000 * np.sin(2 * np.pi * t / 168)
    return pd.DataFrame({TARGET: y + rng.normal(0, 1_000, len(t)),
                         "temp": 25 + 5 * np.sin(2 * np.pi * t / 24)}, index=idx)


DATA = synthetic()
DAY = pd.Timestamp("2023-03-01", tz=TZ)


# --- metrics --------------------------------------------------------------------------


def test_point_metrics():
    y, p = [100.0, 200.0], [110.0, 180.0]
    assert metrics.mae(y, p) == 15.0
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt((100 + 400) / 2))
    assert metrics.mape(y, p) == pytest.approx((10 + 10) / 2)


def test_pinball_is_asymmetric():
    # under-forecast by 10 at q=0.9 costs 9; over-forecast by 10 costs 1
    assert metrics.pinball([100.0], [90.0], 0.9) == pytest.approx(9.0)
    assert metrics.pinball([100.0], [110.0], 0.9) == pytest.approx(1.0)
    assert metrics.pinball([100.0], [90.0], 0.5) == pytest.approx(5.0)


def test_coverage_counts_inclusive_bounds():
    assert metrics.coverage([1, 5, 10, 11], [1, 1, 1, 1], [10, 10, 10, 10]) == 75.0


# --- leakage --------------------------------------------------------------------------


def test_cutoff_is_10am_previous_day():
    assert cutoff_for(DAY) == pd.Timestamp("2023-02-28 10:00", tz=TZ)


def test_harness_only_passes_past_and_no_target():
    seen = {}

    def spy(history, exog):
        seen["last"], seen["exog_cols"] = history.index.max(), list(exog.columns)
        return pd.DataFrame(1.0, index=exog.index, columns=COLS)

    forecast_day(spy, DATA, DAY, exog_cols=["temp"])
    assert seen["last"] == pd.Timestamp("2023-02-28 09:00", tz=TZ)
    assert seen["exog_cols"] == ["temp"]


def test_leak_check_catches_a_leaky_model():
    def make_leaky(data):
        def model(history, exog):  # reads the target day's actuals from its own reference
            y = data.loc[exog.index, TARGET].to_numpy()
            return pd.DataFrame({"p10": y, "p50": y, "p90": y}, index=exog.index)
        return model

    assert leaks_future(make_leaky, DATA, DAY)


@pytest.mark.parametrize("name", list(BASELINES))
def test_baselines_do_not_leak(name):
    assert not leaks_future(lambda data: BASELINES[name], DATA, DAY)


def test_last_available_lag_respects_forecast_time():
    for hour in range(24):
        lag = same_hour_last_available(hour)
        source = DAY + pd.Timedelta(hours=hour) - pd.Timedelta(hours=lag)
        assert source < cutoff_for(DAY)


# --- harness --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(BASELINES))
def test_baselines_produce_valid_forecasts(name):
    preds = run_backtest(BASELINES[name], DATA, "2023-03-01", "2023-03-03")
    assert len(preds) == 72 and list(preds.columns) == ["y", *COLS]
    s = metrics.score(preds)
    assert s["mape"] < 10  # sanity on smooth synthetic data


def test_harness_rejects_bad_output():
    def wrong_length(history, exog):
        return pd.DataFrame(1.0, index=exog.index[:23], columns=COLS)

    def crossing(history, exog):
        return pd.DataFrame({"p10": 2.0, "p50": 1.0, "p90": 3.0}, index=exog.index)

    for bad in (wrong_length, crossing):
        with pytest.raises(ValueError):
            forecast_day(bad, DATA, DAY)
