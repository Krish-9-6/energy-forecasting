"""LightGBM day-ahead forecasters (point and quantile). Signature: src/eval/backtest.py.

Target is demand / level (see src/features/build.py); predictions are scaled back.
Models are refit at the first forecast of each month on all history before that cutoff,
then reused for the rest of the month with fresh features each day.

Intervals use split conformalized quantile regression (CQR, Romano et al. 2019): p10/p90
models are trained on history minus the last `calib_days`; their errors on those held-out days
set a margin q per hour of day, and the interval is [p10 - q, p90 + q]. Raw quantile models
fit too tightly in-sample (54.4% coverage for a nominal 80%). One margin for all hours gave
81.4% overall but 72.7-77.3% for hours 11-16, so margins are computed per hour (56 held-out
days = 56 scores per hour).

`learner="xgboost"` swaps only the tree library (XGBoost quantile regression, settings in
XGB_PARAMS); features, target, refit and conformal margins stay the same. See src/models/xgb.py.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.eval.backtest import COLS, TARGET
from src.features.build import WEATHER_COLS, build_features

PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
# XGBoost set up like PARAMS: leaf-wise growth with 63 leaves. Its quantile objective uses unit
# hessians, so min_child_weight counts rows like min_child_samples.
XGB_PARAMS = dict(n_estimators=500, learning_rate=0.05, tree_method="hist",
                  grow_policy="lossguide", max_depth=0, max_leaves=63, min_child_weight=50,
                  subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=8)
QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
ALPHA = 0.2  # target miscoverage of the p10-p90 interval


def conformal_margin(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Split-conformal quantile of nonconformity scores, with finite-sample correction."""
    level = min(1.0, (1 - alpha) * (1 + 1 / len(scores)))
    return float(np.quantile(scores, level, method="higher"))


def fit(history: pd.DataFrame, median: str = "quantile", weather: bool = True,
        calib_days: int | None = 56, per_hour: bool = True, learner: str = "lightgbm",
        params: dict | None = None) -> dict:
    """Train p10/p50/p90 models on `history`. median="quantile": p50 from a 0.5-quantile model;
    "l2": p50 from a squared-error model. p10/p90 are widened by CQR unless calib_days is None;
    per_hour=False uses one margin for all hours. `params` override the learner's defaults."""
    w = history[WEATHER_COLS] if weather else None
    idx = history.index[24 * 8:]  # need 168 h of lags + a day of anchor offset
    X = build_features(history[TARGET], idx, w)
    y = history.loc[idx, TARGET] / X.pop("level")
    ok = y.notna() & X[["lag_168", "last_obs"]].notna().all(axis=1)
    if w is not None:
        ok &= X["temp"].notna()
    X, y = X[ok], y[ok]

    def train(col, rows):
        l2 = col == "p50" and median == "l2"
        if learner == "xgboost":
            from xgboost import XGBRegressor  # "train" extra only; the API serves LightGBM

            obj = dict(objective="reg:squarederror") if l2 else \
                dict(objective="reg:quantileerror", quantile_alpha=QUANTILES[col])
            return XGBRegressor(**{**XGB_PARAMS, **(params or {})}, **obj).fit(X[rows], y[rows])
        obj = dict(objective="regression") if l2 else \
            dict(objective="quantile", alpha=QUANTILES[col])
        return LGBMRegressor(**{**PARAMS, **(params or {})}, **obj).fit(X[rows], y[rows])

    everything = np.ones(len(X), dtype=bool)
    models = {"p50": train("p50", everything)}
    margin = np.zeros(24)
    if calib_days:
        calib = X.index >= X.index[-1] - pd.Timedelta(days=calib_days)
        for col in ("p10", "p90"):
            models[col] = train(col, ~calib)
        lo, hi = models["p10"].predict(X[calib]), models["p90"].predict(X[calib])
        scores = np.maximum(lo - y[calib].to_numpy(), y[calib].to_numpy() - hi)
        hours = X.index[calib].hour
        if per_hour:
            margin = np.array([conformal_margin(scores[hours == h]) for h in range(24)])
        else:
            margin = np.full(24, conformal_margin(scores))
    else:
        for col in ("p10", "p90"):
            models[col] = train(col, everything)
    return {"models": models, "margin": margin, "weather": weather}


def predict(fitted: dict, history: pd.DataFrame, exog: pd.DataFrame) -> pd.DataFrame:
    """p10/p50/p90 in MW for the hours of `exog`, from demand in `history` (before the cutoff)."""
    w = exog[WEATHER_COLS] if fitted["weather"] else None
    X = build_features(history[TARGET], exog.index, w)
    level = X.pop("level").to_numpy()
    raw = np.column_stack([fitted["models"][c].predict(X) for c in COLS])
    m = fitted["margin"][exog.index.hour]
    raw[:, 0] -= m
    raw[:, 2] += m
    raw *= level[:, None]
    return pd.DataFrame(np.sort(raw, axis=1), index=exog.index, columns=COLS)


def lightgbm(median: str = "quantile", weather: bool = True, calib_days: int | None = 56,
             per_hour: bool = True, importance: list | None = None, **learner):
    """Backtest model: refit with `fit` at the first forecast of each month.
    `learner` passes learner= / params= on to `fit`.
    If `importance` is a list, each refit's gain importance of the p50 model is appended."""
    state = {}

    def model(history: pd.DataFrame, exog: pd.DataFrame) -> pd.DataFrame:
        month = exog.index[0].strftime("%Y-%m")
        if state.get("month") != month:
            state["fitted"] = fit(history, median, weather, calib_days, per_hour, **learner)
            state["month"] = month
            if importance is not None:
                p50 = state["fitted"]["models"]["p50"]
                importance.append(pd.Series(p50.booster_.feature_importance("gain"),
                                            index=p50.feature_name_))
        return predict(state["fitted"], history, exog)

    return model


def variants(importance: list | None = None) -> dict:
    return {
        "lightgbm_quantile": lightgbm("quantile", importance=importance),
        "lightgbm_l2_median": lightgbm("l2"),
        "lightgbm_quantile_no_weather": lightgbm("quantile", weather=False),
        "lightgbm_quantile_uncalibrated": lightgbm("quantile", calib_days=None),
        "lightgbm_quantile_global_margin": lightgbm("quantile", per_hour=False),
    }


if __name__ == "__main__":
    import warnings

    import mlflow

    from src.data.load import RESULTS
    from src.eval.backtest import TEST_END, TEST_START, run_backtest
    from src.eval.metrics import score
    from src.eval.report import error_by, importance_plot, load_predictions
    from src.features.build import load_model_data

    warnings.filterwarnings("ignore", category=UserWarning)
    data = load_model_data()
    importance = []
    mlflow.set_experiment("day-ahead-lightgbm")
    rows = []
    for name, model in variants(importance).items():
        preds = run_backtest(model, data, exog_cols=WEATHER_COLS)
        preds.to_csv(RESULTS / "predictions" / f"{name}.csv")
        metrics = score(preds)
        rows.append({"model": name, **metrics, "test_start": TEST_START, "test_end": TEST_END})
        with mlflow.start_run(run_name=name):
            mlflow.log_params({**PARAMS, "variant": name, "refit": "monthly",
                               "test_start": TEST_START, "test_end": TEST_END})
            mlflow.log_metrics(metrics)
        print(name, {k: round(v, 3) for k, v in metrics.items()})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "lightgbm.csv", index=False)

    imp = pd.concat(importance, axis=1).mean(axis=1)
    imp = (imp / imp.sum() * 100).sort_values(ascending=False).round(2)
    imp.rename("gain_pct").rename_axis("feature").to_csv(RESULTS / "lightgbm_importance.csv")
    importance_plot(imp, "lightgbm_importance.png")

    preds = load_predictions(["seasonal_naive_168h", "ets_weekly", "lightgbm_quantile",
                              "lightgbm_quantile_no_weather"])
    by_hour = error_by(preds, "hour", "error_by_hour.png")
    by_month = error_by(preds, "month", "error_by_month.png")
    by_hour.round(3).to_csv(RESULTS / "error_by_hour_gw.csv")
    by_month.round(3).to_csv(RESULTS / "error_by_month_gw.csv")

    cov = {}
    for name in ["ets_weekly", "lightgbm_quantile", "lightgbm_quantile_global_margin",
                 "lightgbm_quantile_uncalibrated"]:
        p = load_predictions([name])[name]
        inside = (p["y"] >= p["p10"]) & (p["y"] <= p["p90"])
        cov[name] = inside.groupby(p.index.hour).mean() * 100
    pd.DataFrame(cov).rename_axis("hour").round(2).to_csv(RESULTS / "coverage_by_hour.csv")
