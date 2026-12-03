import numpy as np
import pytest

from src.eval.backtest import leaks_future
from src.features.build import WEATHER_COLS
from src.models.deep import HORIZON, deep, windows
from tests.test_features import DATA, DAY

TINY = dict(epochs=2, d_model=8, layers=1, heads=2, calib_days=7)


@pytest.mark.parametrize("kind", ["lstm", "transformer"])
@pytest.mark.parametrize("extra", [{}, dict(lags=True, stride_hours=5, update_epochs=1)])
def test_deep_does_not_leak(kind, extra):
    make = lambda d: deep(kind, **TINY, **extra)  # noqa: E731
    assert not leaks_future(make, DATA, DAY, exog_cols=WEATHER_COLS)


def test_lag_channels_hide_hours_after_anchor():
    y = np.arange(400, dtype=float) + 1
    steps = np.zeros((400, 1), dtype=np.float32)
    start = 300
    X, _, level = windows(steps, y, np.array([start]), lags=True)
    lag24 = X[0, -HORIZON:, -3] * level[0]
    assert np.allclose(lag24[:10], y[start - 24:start - 14])  # up to the anchor (start - 15)
    assert (lag24[10:] == 0).all()  # after the anchor: unknown at forecast time

