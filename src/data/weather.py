"""Hourly weather from the Open-Meteo historical archive (CC BY 4.0), one city per grid region.

Run `python -m src.data.weather` once to download data/raw/weather_open_meteo.csv.
These are observed values (reanalysis). At forecast time only a weather *forecast* for day D
exists, so using these as features is an optimistic proxy; see results/eda_notes.md.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from src.data.load import RAW, REGIONS, TZ

WEATHER_FILE = RAW / "weather_open_meteo.csv"
URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "relative_humidity_2m"]
# ponytail: one city per region; average several cities per region if the signal is weak.
CITIES = {
    "north": ("Delhi", 28.61, 77.21),
    "west": ("Mumbai", 19.08, 72.88),
    "east": ("Kolkata", 22.57, 88.36),
    "south": ("Chennai", 13.08, 80.27),
    "northeast": ("Guwahati", 26.14, 91.74),
}


def fetch_weather(start: str, end: str, out: Path = WEATHER_FILE) -> None:
    query = urllib.parse.urlencode({
        "latitude": ",".join(str(CITIES[r][1]) for r in REGIONS),
        "longitude": ",".join(str(CITIES[r][2]) for r in REGIONS),
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(VARS),
        "timezone": TZ,
    })
    with urllib.request.urlopen(f"{URL}?{query}", timeout=120) as resp:
        locations = json.load(resp)  # one object per location, same order as REGIONS
    frames = []
    for region, loc in zip(REGIONS, locations, strict=True):
        h = loc["hourly"]
        frames.append(pd.DataFrame({
            "ts": h["time"], "region": region, "temp": h["temperature_2m"],
            "rh": h["relative_humidity_2m"],
        }))
    pd.concat(frames).to_csv(out, index=False)


def load_weather(path: Path = WEATHER_FILE) -> pd.DataFrame:
    """Wide frame: temp_<region> (deg C), rh_<region> (%), IST index."""
    df = pd.read_csv(path, parse_dates=["ts"]).pivot(index="ts", columns="region")
    df.columns = [f"{var}_{region}" for var, region in df.columns]
    df.index = df.index.tz_localize(TZ)
    return df


def national_weather(weather: pd.DataFrame, demand: pd.DataFrame, year: str = "2019"):
    """Demand-weighted national temp and rh. Weights are regional shares of demand in `year`,
    fixed in advance so later data never feeds back into them."""
    share = demand.loc[year, REGIONS].mean()
    w = share / share.sum()
    return pd.DataFrame({
        var: sum(weather[f"{var}_{r}"] * w[r] for r in REGIONS) for var in ["temp", "rh"]
    })


if __name__ == "__main__":
    fetch_weather("2019-01-01", "2025-06-30")
    print(f"wrote {WEATHER_FILE}")
