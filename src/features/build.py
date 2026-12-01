"""Features for day-ahead forecasting.

For target hour t on day D the forecast is made at D-1 10:00, so the last known demand hour is
D-1 09:00 (the "anchor"). Demand features use only values at or before the anchor; the 24h lag
exists only for hours before 10:00. Weather for D is passed in as exogenous input: it stands in
for a weather forecast (observed values, so results are optimistic; see results/eda_notes.md).

Demand features are divided by `level` (mean of the 168 h up to the anchor) so the model
learns shape, not level: trees cannot extrapolate the ~5%/yr growth.
"""

from datetime import timedelta

import holidays
import numpy as np
import pandas as pd

from src.data.load import REGIONS, load_demand
from src.data.weather import load_weather, national_weather
from src.eval.backtest import FORECAST_HOUR, TARGET

ANCHOR = pd.Timedelta(hours=24 - FORECAST_HOUR + 1)  # D 00:00 - 15h = D-1 09:00
CDH_BASE = 24.0  # deg C; EDA: Northern demand rises above ~25 C
LOCKDOWN = ("2020-03-25", "2020-05-31")
REGION_TEMPS = [f"temp_{r}" for r in REGIONS]
WEATHER_COLS = ["temp", "rh", *REGION_TEMPS]


def load_model_data() -> pd.DataFrame:
    """National demand + demand-weighted national temp/rh + each region's city temperature."""
    demand = load_demand()
    raw = load_weather()
    weather = national_weather(raw, demand).join(raw[REGION_TEMPS])
    return demand[[TARGET]].join(weather, how="left")


def demand_features(y: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Lag and rolling features for target hours `index`. Values of `y` after each row's
    anchor are never read, so `y` may contain the future (training) or not (prediction)."""
    full = y.reindex(y.index.union(index))
    anchor = index.normalize() - ANCHOR
    level = full.rolling(168).mean().reindex(anchor).to_numpy()
    lag = {h: full.shift(h, freq="h").reindex(index).to_numpy() for h in (24, 48, 168)}
    return pd.DataFrame({
        "level": level,
        "lag_24": np.where(index.hour < FORECAST_HOUR, lag[24], np.nan) / level,
        "lag_48": lag[48] / level,
        "lag_168": lag[168] / level,
        "last_obs": full.reindex(anchor).to_numpy() / level,
        "mean_24": full.rolling(24).mean().reindex(anchor).to_numpy() / level,
    }, index=index)


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    years = range(index.year.min() - 1, index.year.max() + 2)
    hol = holidays.India(years=years)
    dates = index.date
    names = pd.Series([hol.get(d, "") for d in dates], index=index)
    diwali = {d for d, n in hol.items() if "Diwali" in n}
    post_diwali = {d + timedelta(days=k) for d in diwali for k in (1, 2)}
    day = index.tz_localize(None).normalize()
    return pd.DataFrame({
        "hour": index.hour,
        "dow": index.day_of_week,
        "month": index.month,
        "doy": index.day_of_year,
        "is_holiday": (names != "").to_numpy().astype(int),
        "is_diwali": names.str.contains("Diwali").to_numpy().astype(int),
        "is_holi": names.str.contains("Holi").to_numpy().astype(int),
        "post_diwali": np.array([d in post_diwali for d in dates], dtype=int),
        "is_lockdown": ((day >= LOCKDOWN[0]) & (day <= LOCKDOWN[1])).astype(int),
    }, index=index)


def heat_index(temp_c, rh):
    """NOAA heat index (Rothfusz regression, Steadman below 80 F), in deg C."""
    t = np.asarray(temp_c) * 9 / 5 + 32
    rh = np.asarray(rh)
    simple = 0.5 * (t + 61 + (t - 68) * 1.2 + rh * 0.094)
    full = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
            - 6.83783e-3 * t**2 - 5.481717e-2 * rh**2 + 1.22874e-3 * t**2 * rh
            + 8.5282e-4 * t * rh**2 - 1.99e-6 * t**2 * rh**2)
    hi_f = np.where((simple + t) / 2 >= 80, full, simple)
    return (hi_f - 32) * 5 / 9


def weather_features(w: pd.DataFrame) -> pd.DataFrame:
    """Hourly weather for the target hours plus same-day aggregates (a day-ahead weather
    forecast covers the whole day)."""
    day = w.index.normalize()
    cdh = (w["temp"] - CDH_BASE).clip(lower=0)
    return pd.DataFrame({
        **{c: w[c] for c in WEATHER_COLS},
        "heat_index": heat_index(w["temp"], w["rh"]),
        "cdh": cdh,
        "cdh_day": cdh.groupby(day).transform("sum"),
        "temp_day_mean": w["temp"].groupby(day).transform("mean"),
        "temp_day_max": w["temp"].groupby(day).transform("max"),
    }, index=w.index)


def build_features(y: pd.Series, index: pd.DatetimeIndex, weather: pd.DataFrame | None):
    """All features for `index`. `weather` must cover `index`; None drops weather features."""
    parts = [demand_features(y, index), calendar_features(index)]
    if weather is not None:
        parts.append(weather_features(weather.loc[index]))
    return pd.concat(parts, axis=1)

