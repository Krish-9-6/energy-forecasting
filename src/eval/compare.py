"""Compare every backtested model and analyse the worst forecast days.

Reads results/{baselines,lightgbm,deep}.csv and results/predictions/*.csv, writes:
- results/model_comparison.csv: all models, sorted by mean pinball loss
- results/model_comparison_by_month_gw.csv (+ figure): MAE per month, best tree vs deep models
- results/worst_days.csv: the 20 days with the highest daily MAE for the best model, tagged
- results/worst_days_summary.csv: how often each tag appears in the worst 20 vs all test days

Tags are simple rules on data known after the fact (thresholds below), meant to group the
failures, not to explain each one.
"""

from datetime import timedelta

import holidays
import pandas as pd

from src.data.load import RESULTS
from src.eval.report import error_by, load_predictions
from src.features.build import load_model_data

N_WORST = 20
HEAT, COOL = 2.0, -2.0  # deg C: daily mean temp minus the mean for that calendar month
SHOCK = 0.08  # |actual / same weekday last week - 1| above this = demand shock
DEEP = ["lstm", "transformer"]
COLUMNS = ["model", "mae", "rmse", "mape", "pinball_mean", "coverage_80", "width_80"]


def comparison() -> pd.DataFrame:
    table = pd.concat([pd.read_csv(RESULTS / f) for f in ("baselines.csv", "lightgbm.csv",
                                                          "deep.csv")])
    return table[COLUMNS].sort_values("pinball_mean").reset_index(drop=True)


def daily_mae(preds: pd.DataFrame) -> pd.Series:
    err = (preds["y"] - preds["p50"]).abs()
    return err.groupby(err.index.date).mean() / 1e3


def tag_days(dates, data: pd.DataFrame) -> pd.DataFrame:
    """One row per date: holiday name, temperature anomaly, week-on-week demand change, tags."""
    temp = data["temp"].groupby(data.index.date).mean()
    demand = data["national"].groupby(data.index.date).mean()
    month_mean = temp.groupby(pd.to_datetime(temp.index).month).mean()
    hol = holidays.India(years=range(2019, 2026))
    rows = []
    for d in dates:
        anomaly = temp[d] - month_mean[d.month]
        week = demand[d] / demand[d - timedelta(days=7)] - 1
        name = hol.get(d, "")
        near = [hol[x] for x in (d - timedelta(days=1), d + timedelta(days=1)) if x in hol]
        tags = [t for t, hit in [("holiday", bool(name)), ("near_holiday", bool(near)),
                                 ("heat", anomaly >= HEAT), ("cool", anomaly <= COOL),
                                 ("demand_drop", week <= -SHOCK),
                                 ("demand_surge", week >= SHOCK)] if hit]
        rows.append({"date": d, "weekday": d.strftime("%a"), "holiday": name or "; ".join(near),
                     "temp_mean_c": temp[d], "temp_anomaly_c": anomaly,
                     "demand_vs_last_week_pct": 100 * week, "tags": ",".join(tags) or "none"})
    return pd.DataFrame(rows).set_index("date")


def worst_days(preds: dict[str, pd.DataFrame], best: str, data: pd.DataFrame):
    mae = pd.DataFrame({n: daily_mae(p) for n, p in preds.items()})
    p = preds[best]
    bias = (p["p50"] - p["y"]).groupby(p.index.date).mean() / 1e3
    worst = mae[best].nlargest(N_WORST).index
    table = pd.DataFrame({f"mae_gw_{n}": mae.loc[worst, n] for n in mae.columns})
    table.insert(1, f"bias_gw_{best}", bias[worst])  # > 0: over-forecast
    table = table.join(tag_days(worst, data))
    everyday = tag_days(mae.index, data)

    def share(t):
        return t["tags"].str.split(",").explode().value_counts() / len(t) * 100

    summary = pd.DataFrame({"pct_of_worst_20": share(table), "pct_of_all_days": share(everyday)})
    return table.rename_axis("date"), summary.fillna(0).rename_axis("tag")


if __name__ == "__main__":
    table = comparison()
    table.round(4).to_csv(RESULTS / "model_comparison.csv", index=False)
    print(table.round(2).to_string())

    best = "lightgbm_quantile"  # main model; same p50 as the global-margin variant
    names = [best, *DEEP, "ets_weekly"]
    preds = load_predictions(names)
    trio = {n: preds[n] for n in [best, *DEEP]}
    by_month = error_by(trio, "month", "model_comparison_by_month.png")
    by_month.round(3).to_csv(RESULTS / "model_comparison_by_month_gw.csv")

    worst, summary = worst_days(preds, best, load_model_data())
    worst.round(2).to_csv(RESULTS / "worst_days.csv")
    summary.round(1).to_csv(RESULTS / "worst_days_summary.csv")
    print(worst.round(2).to_string())
    print(summary.round(1).to_string())
