"""XGBoost quantile models: LightGBM's pipeline (src/models/lgbm.py) with XGBoost as the learner.

Same features, target, monthly refit and per-hour conformal margins; only the trees differ.

    python -m src.models.xgb tune   # validation year -> results/xgb_tuning.csv
    python -m src.models.xgb        # test year, setup with the lowest validation pinball loss
                                    # -> results/xgb.csv, results/predictions/xgboost_quantile.csv

Tuning also backtests LightGBM on the validation year as a reference, and saves both models'
validation predictions under results/predictions/validation/ (used by src/models/ensemble.py).
"""

import pandas as pd

from src.models.lgbm import lightgbm

GRID = {
    "leaves63": {},  # XGB_PARAMS: grown like LightGBM
    "depth6": dict(grow_policy="depthwise", max_depth=6, max_leaves=0),
    "depth8": dict(grow_policy="depthwise", max_depth=8, max_leaves=0),
    "leaves63_slow": dict(learning_rate=0.025, n_estimators=1000),
}
NAME = "xgboost_quantile"


def xgboost(setup: str):
    return lightgbm("quantile", learner="xgboost", params=GRID[setup])


if __name__ == "__main__":
    import sys
    import warnings

    import mlflow

    from src.data.load import RESULTS
    from src.eval.backtest import TEST_END, TEST_START, VAL_END, VAL_START, run_backtest
    from src.eval.metrics import score
    from src.features.build import WEATHER_COLS, load_model_data

    warnings.filterwarnings("ignore", category=UserWarning)
    data = load_model_data()
    tuning = RESULTS / "xgb_tuning.csv"
    val_dir = RESULTS / "predictions" / "validation"

    if sys.argv[1:] == ["tune"]:
        val_dir.mkdir(exist_ok=True)
        rows = pd.read_csv(tuning).to_dict("records") if tuning.exists() else []
        done = {r["setup"] for r in rows}  # resume: skip setups already saved
        setups = {"lightgbm_reference": lightgbm("quantile")} | {s: xgboost(s) for s in GRID}
        for name, model in setups.items():
            if name in done:
                continue
            preds = run_backtest(model, data, VAL_START, VAL_END, exog_cols=WEATHER_COLS)
            if name == "lightgbm_reference":
                preds.to_csv(val_dir / "lightgbm_quantile.csv")
            rows.append({"setup": name, **score(preds), "val_start": VAL_START,
                         "val_end": VAL_END})
            pd.DataFrame(rows).round(4).to_csv(tuning, index=False)
            print(name, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)})
        sys.exit()

    table = pd.read_csv(tuning)
    best = table[table["setup"].isin(GRID)].sort_values("pinball_mean")["setup"].iloc[0]
    print("validation winner:", best)
    preds = run_backtest(xgboost(best), data, exog_cols=WEATHER_COLS)
    preds.to_csv(RESULTS / "predictions" / f"{NAME}.csv")
    metrics = score(preds)
    pd.DataFrame([{"model": NAME, **metrics, "setup": best, "test_start": TEST_START,
                   "test_end": TEST_END}]).round(4).to_csv(RESULTS / "xgb.csv", index=False)
    mlflow.set_experiment("day-ahead-xgboost")
    with mlflow.start_run(run_name=NAME):
        mlflow.log_params({"setup": best, **GRID[best], "refit": "monthly"})
        mlflow.log_metrics(metrics)
    print(NAME, {k: round(v, 3) for k, v in metrics.items()})
