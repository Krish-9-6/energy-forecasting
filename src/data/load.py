"""Loaders and validation for Indian grid demand data.

All timestamps are IST (Asia/Kolkata, UTC+5:30, no daylight saving). Demand is in MW.
Run `python -m src.data.load` to write the validation report to results/data_validation.json.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
KAGGLE_FILE = "hourlyLoadDataIndia.xlsx"
MENDELEY_FILE = "Electricity Demand, Solar and Wind Generation Data/January 2024- June 2025.xlsx"
TZ = "Asia/Kolkata"
REGIONS = ["north", "west", "east", "south", "northeast"]
KAGGLE_COLS = {
    "National Hourly Demand": "national",
    "Northen Region Hourly Demand": "north",
    "Western Region Hourly Demand": "west",
    "Eastern Region Hourly Demand": "east",
    "Southern Region Hourly Demand": "south",
    "North-Eastern Region Hourly Demand": "northeast",
}
MENDELEY_COLS = {
    "Demand (MW)": "national",
    "Wind (MW)": "wind",
    "Solar (MW)": "solar",
    "Total Generation (MW)": "total_generation",
}
# Kaggle April 2024 is ~7% below the official monthly total; Mendeley matches it.
# See data/README.md, "Corrections".
BAD_KAGGLE_MONTH = "2024-04"


def load_kaggle(path: Path = RAW / KAGGLE_FILE) -> pd.DataFrame:
    """National + 5 regional grids, hourly, Jan 2019 - Apr 2024, uncorrected."""
    df = pd.read_excel(path).rename(columns=KAGGLE_COLS)
    df.index = pd.DatetimeIndex(df.pop("datetime"), name="ts").tz_localize(TZ)
    return df[["national", *REGIONS]].astype(float)


def load_mendeley(path: Path = RAW / MENDELEY_FILE) -> pd.DataFrame:
    """National demand, wind, solar, hourly, Jan 2024 - Jun 2025."""
    df = pd.read_excel(path)
    ts = pd.to_datetime(df.pop("Timestamp"), format="%d-%m-%Y %H:%M:%S", errors="coerce")
    df = df[ts.notna()].rename(columns=MENDELEY_COLS).astype(float)  # drops summary rows
    df.index = pd.DatetimeIndex(ts[ts.notna()], name="ts").tz_localize(TZ)
    return df


def correct_bad_month(kaggle: pd.DataFrame, mendeley: pd.DataFrame) -> pd.DataFrame:
    """Replace Kaggle's April 2024 national demand with Mendeley's; set its regions to NaN."""
    df = kaggle.copy()
    bad = df.index.strftime("%Y-%m") == BAD_KAGGLE_MONTH
    df.loc[bad, REGIONS] = float("nan")
    df.loc[bad, "national"] = mendeley["national"].reindex(df.index[bad]).to_numpy()
    return df


def load_demand(raw_dir: Path = RAW) -> pd.DataFrame:
    """Corrected national + regional hourly demand (MW). This is the dataset every model uses."""
    return correct_bad_month(
        load_kaggle(raw_dir / KAGGLE_FILE), load_mendeley(raw_dir / MENDELEY_FILE)
    )


def _runs(ts: pd.DatetimeIndex) -> list[list[str]]:
    """Group consecutive hourly timestamps into [first, last] runs."""
    s = ts.to_series()
    ids = (s.diff() != pd.Timedelta("1h")).cumsum()
    return [[str(g.iloc[0]), str(g.iloc[-1])] for _, g in s.groupby(ids)]


def validate(df: pd.DataFrame, col: str = "national", lo: float = 50_000, hi: float = 400_000):
    """Continuity, duplicates, missing values, timezone and unit range for an hourly frame.

    lo/hi are plausibility bounds for all-India demand in MW (observed range is ~95-240 GW).
    """
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz=df.index.tz)
    missing = full.difference(df.index)
    report = {
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "rows": len(df),
        "timezone": str(df.index.tz),
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "missing_hours": len(missing),
        "gaps": _runs(missing) if len(missing) else [],
        "missing_values": {c: int(n) for c, n in df.isna().sum().items()},
        "out_of_range_hours": int(((df[col] < lo) | (df[col] > hi)).sum()),
    }
    if set(REGIONS) <= set(df.columns):
        regions_sum = df[REGIONS].sum(axis=1, min_count=len(REGIONS))
        report["national_minus_regions_max_abs_mw"] = float((df[col] - regions_sum).abs().max())
    return report


def cross_check(kaggle: pd.DataFrame, mendeley: pd.DataFrame) -> dict:
    """Agreement of the two sources where they overlap, and April 2024 energy (BU = TWh)."""
    k, m = kaggle["national"], mendeley["national"]
    ok = slice("2024-01-01", "2024-03-31 23:00")
    both = pd.concat([k[ok], m[ok]], axis=1, join="inner")
    pct = (both.iloc[:, 0] - both.iloc[:, 1]) / both.iloc[:, 1] * 100
    apr = slice("2024-04-01", "2024-04-30 23:00")
    return {
        "jan_mar_2024_overlap_hours": len(both),
        "jan_mar_2024_corr": round(float(both.corr().iloc[0, 1]), 4),
        "jan_mar_2024_median_pct_diff_kaggle_vs_mendeley": round(float(pct.median()), 2),
        "apr_2024_energy_bu_kaggle_raw": round(float(k[apr].sum() / 1e6), 2),
        "apr_2024_energy_bu_mendeley": round(float(m[apr].sum() / 1e6), 2),
        "apr_2024_peak_gw_kaggle_raw": round(float(k[apr].max() / 1e3), 2),
        "apr_2024_peak_gw_mendeley": round(float(m[apr].max() / 1e3), 2),
        "apr_2024_official_energy_bu": "144.25-144.89 (Ministry of Power via news; data/README.md)",
        "apr_2024_official_peak_gw": "224.18 (Ministry of Power via news; data/README.md)",
    }


if __name__ == "__main__":
    kaggle, mendeley = load_kaggle(), load_mendeley()
    report = {
        "demand_corrected": validate(correct_bad_month(kaggle, mendeley)),
        "kaggle_raw": validate(kaggle),
        "mendeley": validate(mendeley),
        "cross_check": cross_check(kaggle, mendeley),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
