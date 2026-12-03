"""Measure /forecast latency in-process (FastAPI TestClient, no network) into results/latency.json.

Run: python -m src.serve.latency
"""

import json
import platform
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.data.load import RESULTS
from src.serve.app import app

N, WARMUP = 200, 5

if __name__ == "__main__":
    with TestClient(app) as client:
        health = client.get("/health").json()
        days = pd.date_range(health["first_day"], health["last_day"], freq="D")
        rng = np.random.default_rng(0)
        picks = rng.choice(days, N + WARMUP)
        ms = []
        for i, d in enumerate(picks):
            start = time.perf_counter()
            r = client.post("/forecast", json={"date": str(pd.Timestamp(d).date())})
            r.raise_for_status()
            if i >= WARMUP:
                ms.append((time.perf_counter() - start) * 1e3)
    out = {"requests": N, "p50_ms": np.percentile(ms, 50), "p95_ms": np.percentile(ms, 95),
           "p99_ms": np.percentile(ms, 99), "max_ms": max(ms),
           "setup": f"in-process TestClient, no network; {platform.platform()}, "
                    f"{platform.processor()}"}
    out = {k: round(v, 1) if isinstance(v, float) else v for k, v in out.items()}
    (RESULTS / "latency.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)
