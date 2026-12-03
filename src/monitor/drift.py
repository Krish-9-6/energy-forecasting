"""Drift checks with the population stability index (PSI), one row per test month.

- Inputs: key model features in the month vs the same calendar month a year earlier, so normal
  seasonal change is not flagged.
- Forecast error: absolute p50 error of LightGBM in the month vs the 90 days before it
  (months without 90 days of earlier test predictions are skipped).

PSI < 0.1 stable, 0.1-0.25 moderate shift, >= 0.25 drift (common rule of thumb).
Writes results/drift.csv and prints the flagged rows. Run: python -m src.monitor.drift
"""

import numpy as np
import pandas as pd

from src.eval.backtest import TARGET, TEST_END, TEST_START

# Hourly features only: daily ones (temp_day_max, last_obs) have ~30 distinct values a month,
# too few for stable PSI.
FEATURES = ["temp", "rh", "lag_48", "lag_168"]
MODERATE, DRIFT = 0.1, 0.25


def psi(ref, cur, bins: int = 10) -> float:
    """PSI of `cur` against `ref`, with bins at the deciles of `ref`."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(value: float) -> str:
    return "drift" if value >= DRIFT else "moderate" if value >= MODERATE else "stable"


def row(month, name, ref, cur) -> dict:
    """`mean_change_pct` gives the direction: for abs_error, > 0 means the model got worse."""
    return {"month": str(month), "check": name, "psi": psi(ref, cur),
            "mean_change_pct": 100 * (np.nanmean(cur) / np.nanmean(ref) - 1)}


def check(features: pd.DataFrame, abs_error: pd.Series) -> pd.DataFrame:
    rows = []
    for month in pd.period_range(TEST_START, TEST_END, freq="M"):
        cur = features.index.to_period("M") == month
        ref = features.index.to_period("M") == month - 12
        for col in FEATURES:
            rows.append(row(month, col, features.loc[ref, col], features.loc[cur, col]))
        start = month.start_time.tz_localize(abs_error.index.tz)
        prior = abs_error[(abs_error.index < start)
                          & (abs_error.index >= start - pd.Timedelta(days=90))]
        if len(prior) >= 90 * 24:
            now = abs_error[abs_error.index.to_period("M") == month]
            rows.append(row(month, "abs_error", prior, now))
    out = pd.DataFrame(rows)
    out["status"] = out["psi"].map(status)
    return out


if __name__ == "__main__":
    import warnings

    from src.data.load import RESULTS
    from src.eval.report import load_predictions
    from src.features.build import WEATHER_COLS, build_features, load_model_data

    warnings.filterwarnings("ignore", category=UserWarning)  # tz dropped by to_period
    data = load_model_data()
    idx = data.index[data.index >= pd.Timestamp(TEST_START, tz=data.index.tz) - pd.DateOffset(
        years=1)]
    features = build_features(data[TARGET], idx, data[WEATHER_COLS])
    preds = load_predictions(["lightgbm_quantile"])["lightgbm_quantile"]
    table = check(features, (preds["y"] - preds["p50"]).abs())
    table.round(4).to_csv(RESULTS / "drift.csv", index=False)
    flagged = table[table["status"] != "stable"]
    print(flagged.round(3).to_string(index=False) if len(flagged) else "no drift flagged")
    print(table["status"].value_counts().to_string())
