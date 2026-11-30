import numpy as np
import pandas as pd
import pytest

from src.data.load import (
    KAGGLE_COLS,
    KAGGLE_FILE,
    MENDELEY_FILE,
    RAW,
    REGIONS,
    TZ,
    correct_bad_month,
    cross_check,
    load_demand,
    load_kaggle,
    load_mendeley,
    validate,
)
from src.data.weather import load_weather, national_weather


def hourly(start, periods, **cols):
    idx = pd.date_range(start, periods=periods, freq="h", tz=TZ, name="ts")
    return pd.DataFrame(cols, index=idx)


def demand_frame(start="2024-03-31", periods=48, value=100_000.0):
    regions = {r: value / len(REGIONS) for r in REGIONS}
    return hourly(start, periods, national=value, **regions)


# --- loaders on synthetic files -------------------------------------------------------


def test_load_kaggle_renames_and_localizes(tmp_path):
    ts = pd.date_range("2019-01-01", periods=3, freq="h")
    raw = pd.DataFrame({"datetime": ts, **{c: 1.0 for c in KAGGLE_COLS}})
    raw.to_excel(tmp_path / "k.xlsx", index=False)
    df = load_kaggle(tmp_path / "k.xlsx")
    assert list(df.columns) == ["national", *REGIONS]
    assert str(df.index.tz) == TZ
    assert df.index[0] == pd.Timestamp("2019-01-01 00:00", tz=TZ)


def test_load_mendeley_drops_summary_rows(tmp_path):
    rows = [
        ["01-01-2024 00:00:00", 1.0, 2.0, 3.0, 4.0],
        ["01-01-2024 01:00:00", 1.0, 2.0, 3.0, 4.0],
        ["Minimum", 0, 0, 0, 0],
        ["Timestamp", "16-01-2024 17:06:41", "x", "x", "x"],
        ["Average", 1.0, 2.0, 3.0, 4.0],
    ]
    cols = ["Timestamp", "Demand (MW)", "Wind (MW)", "Solar (MW)", "Total Generation (MW)"]
    pd.DataFrame(rows, columns=cols).to_excel(tmp_path / "m.xlsx", index=False)
    df = load_mendeley(tmp_path / "m.xlsx")
    assert len(df) == 2
    assert list(df.columns) == ["national", "wind", "solar", "total_generation"]
    assert df.index[1] == pd.Timestamp("2024-01-01 01:00", tz=TZ)  # day-first parsing


# --- correction ---------------------------------------------------------------------


def test_correct_bad_month_only_touches_april_2024():
    kaggle = demand_frame()  # 2024-03-31 00:00 .. 2024-04-01 23:00
    mendeley = hourly("2024-03-31", 48, national=123_456.0)
    out = correct_bad_month(kaggle, mendeley)
    march, april = out.loc["2024-03"], out.loc["2024-04"]
    assert (march["national"] == 100_000.0).all() and march[REGIONS].notna().all().all()
    assert (april["national"] == 123_456.0).all() and april[REGIONS].isna().all().all()
    assert kaggle.loc["2024-04", "national"].eq(100_000.0).all()  # input not mutated


# --- validation ---------------------------------------------------------------------


def test_validate_clean_frame():
    r = validate(demand_frame())
    assert r["missing_hours"] == 0 and r["duplicate_timestamps"] == 0
    assert r["out_of_range_hours"] == 0 and r["timezone"] == TZ
    assert r["national_minus_regions_max_abs_mw"] < 1e-6


def test_validate_reports_gaps_duplicates_and_range():
    df = demand_frame(periods=10)
    df = df.drop(df.index[[3, 4, 7]])  # gaps: 03-04 and 07
    df = pd.concat([df, df.iloc[[0]]]).sort_index()  # one duplicate
    df.iloc[-1, 0] = 10.0  # implausible MW value
    r = validate(df)
    assert r["missing_hours"] == 3
    assert len(r["gaps"]) == 2
    assert r["duplicate_timestamps"] == 1
    assert r["out_of_range_hours"] == 1


# --- weather ------------------------------------------------------------------------


def test_national_weather_is_weighted_average(tmp_path):
    ts = pd.date_range("2019-01-01", periods=2, freq="h")
    rows = [{"ts": t, "region": r, "temp": 30.0, "rh": 50.0} for t in ts for r in REGIONS]
    pd.DataFrame(rows).to_csv(tmp_path / "w.csv", index=False)
    w = load_weather(tmp_path / "w.csv")
    assert str(w.index.tz) == TZ and "temp_north" in w
    demand = hourly("2019-01-01", 2, **{r: float(i + 1) for i, r in enumerate(REGIONS)})
    nat = national_weather(w, demand)
    assert np.allclose(nat["temp"], 30.0) and np.allclose(nat["rh"], 50.0)


# --- real data (skipped when data/raw is absent, e.g. in CI) ------------------------

needs_raw = pytest.mark.skipif(
    not ((RAW / KAGGLE_FILE).exists() and (RAW / MENDELEY_FILE).exists()),
    reason="raw data not downloaded; see data/README.md",
)


@needs_raw
def test_real_demand_is_complete_and_consistent():
    r = validate(load_demand())
    assert r["missing_hours"] == 0 and r["duplicate_timestamps"] == 0
    assert r["missing_values"]["national"] == 0
    assert r["out_of_range_hours"] == 0
    assert r["national_minus_regions_max_abs_mw"] < 1.0


@needs_raw
def test_real_sources_agree_and_april_matches_official():
    c = cross_check(load_kaggle(), load_mendeley())
    assert c["jan_mar_2024_corr"] > 0.99
    # Official April 2024 energy: 144.25 BU (Ministry of Power, via news reports)
    assert abs(c["apr_2024_energy_bu_mendeley"] / 144.25 - 1) < 0.01
