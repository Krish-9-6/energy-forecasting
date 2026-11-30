import numpy as np
import pandas as pd
import pytest

from src.data.load import TZ
from src.eval.backtest import TARGET, cutoff_for, leaks_future, run_backtest
from src.features.build import (
    WEATHER_COLS,
    build_features,
    calendar_features,
    demand_features,
    heat_index,
)
from src.models.lgbm import lightgbm


def synthetic(weeks=10, seed=0):
    idx = pd.date_range("2023-01-02", periods=weeks * 168, freq="h", tz=TZ, name="ts")
    t = np.arange(len(idx))
    rng = np.random.default_rng(seed)
    temp = 25 + 5 * np.sin(2 * np.pi * (t - 6) / 24)
    y = 150_000 + 20_000 * np.sin(2 * np.pi * t / 24) + 1_000 * (temp - 25)
    df = pd.DataFrame({TARGET: y + rng.normal(0, 1_000, len(t)), "temp": temp, "rh": 60.0},
                      index=idx)
    for c in WEATHER_COLS[2:]:
        df[c] = temp
    return df


DATA = synthetic()
DAY = pd.Timestamp("2023-03-01", tz=TZ)
TARGET_IDX = pd.date_range(DAY, periods=24, freq="h")


def test_demand_features_ignore_data_after_cutoff():
    y = DATA[TARGET]
    corrupted = y.where(y.index < cutoff_for(DAY), -1.0)
    a, b = demand_features(y, TARGET_IDX), demand_features(corrupted, TARGET_IDX)
    pd.testing.assert_frame_equal(a, b)
    assert a["lag_24"].iloc[:10].notna().all()  # hours 00-09: yesterday is known
    assert a["lag_24"].iloc[10:].isna().all()  # hours 10-23: yesterday not yet known


def test_demand_features_anchor_is_9am_previous_day():
    f = demand_features(DATA[TARGET], TARGET_IDX)
    last = DATA.loc[pd.Timestamp("2023-02-28 09:00", tz=TZ), TARGET]
    assert f["last_obs"].iloc[0] * f["level"].iloc[0] == pytest.approx(last)


def test_calendar_flags_diwali_and_day_after():
    idx = pd.date_range("2023-11-12", periods=72, freq="h", tz=TZ)  # Diwali 2023-11-12
    f = calendar_features(idx)
    assert f["is_diwali"].iloc[:24].all() and not f["is_diwali"].iloc[24:].any()
    assert f["post_diwali"].iloc[24:].all() and not f["post_diwali"].iloc[:24].any()


def test_heat_index():
    assert heat_index(20.0, 50.0) == pytest.approx(19.5, abs=1.0)  # mild: close to air temp
    assert heat_index(35.0, 70.0) > 45  # hot and humid feels much hotter


def test_build_features_has_no_nan_weather():
    f = build_features(DATA[TARGET], TARGET_IDX, DATA[WEATHER_COLS])
    assert f[["temp", "heat_index", "cdh_day"]].notna().all().all()


def test_lightgbm_does_not_leak():
    assert not leaks_future(lambda d: lightgbm(calib_days=7), DATA, DAY, exog_cols=WEATHER_COLS)


def test_lightgbm_beats_noise_on_synthetic():
    args = (DATA, "2023-03-01", "2023-03-03")
    preds = run_backtest(lightgbm(calib_days=7), *args, exog_cols=WEATHER_COLS)
    raw = run_backtest(lightgbm(calib_days=None), *args, exog_cols=WEATHER_COLS)
    assert (preds["y"] - preds["p50"]).abs().mean() < 3_000
    assert (preds["p10"] <= preds["p90"]).all()
    # conformal margin is non-negative here (in-sample quantiles are too tight), so it widens
    assert (preds["p90"] - preds["p10"]).mean() > (raw["p90"] - raw["p10"]).mean()
