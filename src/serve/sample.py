"""Save one real /forecast response (used at the top of the README) to results/sample_forecast.json.

Run: python -m src.serve.sample
"""

import json

from fastapi.testclient import TestClient

from src.data.load import RESULTS
from src.serve.app import app

REQUEST = {"date": "2024-01-15", "scenario": "base"}

if __name__ == "__main__":
    with TestClient(app) as client:
        r = client.post("/forecast", json=REQUEST)
        r.raise_for_status()
    out = {"request": REQUEST, "response": r.json()}
    (RESULTS / "sample_forecast.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["response"]["hours"][:3], indent=2))
