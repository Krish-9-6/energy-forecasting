import numpy as np
import pandas as pd
import pytest

from src.optimize.reserve import critical_ratio, forecast_quantile, outcome, simulate


def forecast(n=5000, seed=0):
    """Heteroscedastic normal demand with correct p10/p50/p90."""
    rng = np.random.default_rng(seed)
    mu, sd = 150_000.0, rng.uniform(1_000, 8_000, n)
    half = 1.2816 * sd
    return pd.DataFrame({"y": rng.normal(mu, sd), "p10": mu - half, "p50": mu, "p90": mu + half})


def test_forecast_quantile_passes_through_inputs():
    f = pd.DataFrame({"p10": [90.0], "p50": [100.0], "p90": [120.0]})
    for tau, want in [(0.1, 90), (0.5, 100), (0.9, 120)]:
        assert forecast_quantile(f, tau).iloc[0] == pytest.approx(want)


def test_outcome_counts_costs():
    r = outcome([100, 100], [90, 110], shortfall=5, surplus=1)
    assert r["shortfall_mwh"] == 10 and r["surplus_mwh"] == 10 and r["shortfall_hours"] == 1
    assert r["total_cost_inr_crore"] == pytest.approx(60 / 1e7)


def test_newsvendor_beats_fixed_margins_when_uncertainty_varies():
    costs = {"scenarios": {"s": {"shortfall": 9, "surplus": 1}}, "fixed": {"pct": [0, 3]}}
    assert critical_ratio(9, 1) == pytest.approx(0.9)
    t = simulate(forecast(), costs).set_index("policy")
    assert (t.drop("newsvendor")["total_cost_inr_crore"] > t.loc["newsvendor",
                                                                  "total_cost_inr_crore"]).all()
