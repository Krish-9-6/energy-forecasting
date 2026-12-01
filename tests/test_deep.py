import pytest

from src.eval.backtest import leaks_future
from src.features.build import WEATHER_COLS
from src.models.deep import deep
from tests.test_features import DATA, DAY

TINY = dict(epochs=2, d_model=8, layers=1, heads=2, calib_days=7)


@pytest.mark.parametrize("kind", ["lstm", "transformer"])
def test_deep_does_not_leak(kind):
    assert not leaks_future(lambda d: deep(kind, **TINY), DATA, DAY, exog_cols=WEATHER_COLS)

