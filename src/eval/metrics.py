"""Forecast metrics. Inputs are array-likes of equal length; demand in MW."""

import numpy as np
import pandas as pd


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p) -> float:
    """Percent. Demand never approaches zero here (min ~95 GW), so no epsilon guard."""
    y = np.asarray(y)
    return float(np.mean(np.abs((y - np.asarray(p)) / y)) * 100)


def pinball(y, p, q: float) -> float:
    """Quantile (pinball) loss for quantile level q."""
    diff = np.asarray(y) - np.asarray(p)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def coverage(y, lo, hi) -> float:
    """Percent of actuals inside [lo, hi]."""
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))) * 100)


def score(preds: pd.DataFrame) -> dict:
    """All metrics for a backtest frame with columns y, p10, p50, p90."""
    y = preds["y"]
    losses = {f"pinball_p{int(q * 100)}": pinball(y, preds[f"p{int(q * 100)}"], q)
              for q in (0.1, 0.5, 0.9)}
    return {
        "mae": mae(y, preds["p50"]),
        "rmse": rmse(y, preds["p50"]),
        "mape": mape(y, preds["p50"]),
        **losses,
        "pinball_mean": float(np.mean(list(losses.values()))),
        "coverage_80": coverage(y, preds["p10"], preds["p90"]),
        "width_80": float(np.mean(preds["p90"] - preds["p10"])),
        "n_hours": len(preds),
    }
