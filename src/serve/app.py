"""FastAPI service: POST /forecast and GET /health.

Model: LightGBM with per-hour conformal intervals (src/models/lgbm.py), trained once on all
data before the first servable day and saved to models/lightgbm.pkl (trained on first start if
missing). Servable days run from TEST_START to the last full day of stored data, so every
forecast is out of sample. For day D, demand features use only data before D-1 10:00, the
same rule as the backtest. Weather for D is the stored observed weather, standing in for a
weather forecast. In production the model would be retrained monthly on live data.

Run: uvicorn src.serve.app:app
"""

import logging
import pickle
import time
from contextlib import asynccontextmanager
from datetime import date as Date
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from src.data.load import ROOT, TZ
from src.eval.backtest import TARGET, TEST_START, cutoff_for
from src.features.build import WEATHER_COLS, load_model_data
from src.models.lgbm import fit, predict
from src.optimize.reserve import COSTS, critical_ratio, forecast_quantile

ARTIFACT = ROOT / "models" / "lightgbm.pkl"
log = logging.getLogger("uvicorn.error")


class ForecastRequest(BaseModel):
    date: Date
    scenario: str = "base"  # cost scenario in configs/costs.toml


class Hour(BaseModel):
    ts: datetime
    p10: float
    p50: float
    p90: float
    commit_mw: float  # recommended supply: newsvendor quantile of the forecast
    reserve_mw: float  # commit_mw - p50


class ForecastResponse(BaseModel):
    date: Date
    scenario: str
    critical_ratio: float
    hours: list[Hour]


def load_or_train(data: pd.DataFrame, first_day: pd.Timestamp) -> dict:
    if ARTIFACT.exists():
        return pickle.loads(ARTIFACT.read_bytes())
    log.info("no model artifact, training on data before %s", cutoff_for(first_day))
    fitted = fit(data.loc[data.index < cutoff_for(first_day)])
    ARTIFACT.parent.mkdir(exist_ok=True)
    ARTIFACT.write_bytes(pickle.dumps(fitted))
    return fitted


def create_app(data: pd.DataFrame | None = None, fitted: dict | None = None,
               first_day: str = TEST_START) -> FastAPI:
    """`data` and `fitted` default to the stored data and the saved model (tests pass both)."""
    state = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["data"] = load_model_data() if data is None else data
        state["first"] = pd.Timestamp(first_day, tz=TZ)
        last = state["data"][TARGET].last_valid_index()
        state["last"] = (last + pd.Timedelta(hours=1)).normalize() - pd.Timedelta(days=1)
        state["fitted"] = load_or_train(state["data"], state["first"]) if fitted is None \
            else fitted
        yield

    app = FastAPI(title="Day-ahead demand forecast (India)", lifespan=lifespan)

    @app.middleware("http")
    async def latency_log(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        log.info("%s %s %d %.1f ms", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - start) * 1e3)
        return response

    @app.get("/health")
    def health():
        return {"status": "ok", "first_day": state["first"].date(),
                "last_day": state["last"].date()}

    @app.post("/forecast", response_model=ForecastResponse)
    def forecast(req: ForecastRequest):
        if req.scenario not in COSTS["scenarios"]:
            raise HTTPException(422, f"unknown scenario; use one of {list(COSTS['scenarios'])}")
        day = pd.Timestamp(req.date, tz=TZ)
        if not state["first"] <= day <= state["last"]:
            raise HTTPException(422, f"date must be between {state['first'].date()} and "
                                     f"{state['last'].date()}")
        data = state["data"]
        target = pd.date_range(day, periods=24, freq="h")
        f = predict(state["fitted"], data.loc[data.index < cutoff_for(day)],
                    data.loc[target, WEATHER_COLS])
        costs = COSTS["scenarios"][req.scenario]
        tau = critical_ratio(costs["shortfall"], costs["surplus"])
        commit = forecast_quantile(f, tau)
        hours = [Hour(ts=ts, p10=r.p10, p50=r.p50, p90=r.p90, commit_mw=c, reserve_mw=c - r.p50)
                 for (ts, r), c in zip(f.iterrows(), commit, strict=True)]
        return ForecastResponse(date=req.date, scenario=req.scenario, critical_ratio=tau,
                                hours=hours)

    return app


app = create_app()
