"""Ensemble of LightGBM and the tuned Transformer: a weighted average of each quantile.

    blend = (1 - w) * lightgbm + w * transformer   (for p10, p50 and p90 separately)

The Transformer weight w is chosen on the validation year (lowest mean pinball loss), then
applied once to the test year. Averaging two ordered quantile sets keeps them ordered.

Needs results/predictions/validation/lightgbm_quantile.csv (python -m src.models.xgb tune) and
the test predictions of both models. The Transformer's validation predictions are backtested
here on first run (with configs/deep.toml) and saved.

    python -m src.models.ensemble
    -> results/ensemble_weights.csv, results/ensemble.csv, results/predictions/ensemble.csv
"""

import numpy as np
import pandas as pd

from src.eval.backtest import COLS

WEIGHTS = np.round(np.arange(0, 1.0001, 0.05), 2)
NAME = "ensemble_lightgbm_transformer"


def blend(a: pd.DataFrame, b: pd.DataFrame, w: float) -> pd.DataFrame:
    out = a.copy()
    out[COLS] = (1 - w) * a[COLS] + w * b.loc[a.index, COLS]
    return out


if __name__ == "__main__":
    import warnings

    from src.data.load import RESULTS
    from src.eval.backtest import TEST_END, TEST_START, VAL_END, VAL_START, run_backtest
    from src.eval.metrics import score
    from src.eval.report import load_predictions
    from src.features.build import WEATHER_COLS, load_model_data

    warnings.filterwarnings("ignore", category=UserWarning)
    val_dir = RESULTS / "predictions" / "validation"
    tf_file = val_dir / "transformer.csv"
    if not tf_file.exists():
        import torch

        from src.models.deep import deep

        torch.set_num_threads(8)
        run_backtest(deep("transformer"), load_model_data(), VAL_START, VAL_END,
                     exog_cols=WEATHER_COLS).to_csv(tf_file)
    val = load_predictions(["validation/lightgbm_quantile", "validation/transformer"])
    lgb_val, tf_val = val.values()

    table = pd.DataFrame([{"transformer_weight": w, **score(blend(lgb_val, tf_val, w))}
                          for w in WEIGHTS])
    table.round(4).to_csv(RESULTS / "ensemble_weights.csv", index=False)
    w = float(table.sort_values("pinball_mean")["transformer_weight"].iloc[0])
    print(table[["transformer_weight", "mae", "pinball_mean", "coverage_80"]].round(2)
          .to_string(index=False))
    print("validation weight:", w)

    test = load_predictions(["lightgbm_quantile", "transformer"])
    preds = blend(test["lightgbm_quantile"], test["transformer"], w)
    preds.to_csv(RESULTS / "predictions" / f"{NAME}.csv")
    metrics = score(preds)
    pd.DataFrame([{"model": NAME, **metrics, "transformer_weight": w, "test_start": TEST_START,
                   "test_end": TEST_END}]).round(4).to_csv(RESULTS / "ensemble.csv", index=False)
    print(NAME, {k: round(v, 3) for k, v in metrics.items()})
