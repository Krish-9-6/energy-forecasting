import numpy as np
from fastapi.testclient import TestClient

from src.eval.backtest import cutoff_for
from src.models.lgbm import fit
from src.monitor.drift import psi
from src.serve.app import create_app
from tests.test_features import DATA, DAY

FITTED = fit(DATA.loc[DATA.index < cutoff_for(DAY)], calib_days=7)


def client():
    return TestClient(create_app(DATA, FITTED, first_day=str(DAY.date())))


def test_forecast_returns_24_ordered_hours_with_reserve():
    with client() as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/forecast", json={"date": "2023-03-02"})
        assert r.status_code == 200
        hours = r.json()["hours"]
        assert len(hours) == 24
        assert all(h["p10"] <= h["p50"] <= h["p90"] for h in hours)
        assert all(h["reserve_mw"] > 0 for h in hours)  # base costs: shortfall > surplus


def test_forecast_rejects_bad_input():
    with client() as c:
        assert c.post("/forecast", json={"date": "2023-01-01"}).status_code == 422  # too early
        assert c.post("/forecast", json={"date": "2030-01-01"}).status_code == 422  # no data
        assert c.post("/forecast", json={"date": "not a date"}).status_code == 422
        bad = {"date": "2023-03-02", "scenario": "nope"}
        assert c.post("/forecast", json=bad).status_code == 422


def test_psi_flags_shift_only():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.1
    assert psi(ref, rng.normal(1, 1, 5000)) > 0.25
