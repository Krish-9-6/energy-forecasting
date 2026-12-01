"""Reserve decision from a quantile forecast, under asymmetric costs.

For each hour the operator commits supply C = p50 + reserve. Cost is
    shortfall * max(y - C, 0) + surplus * max(C - y, 0)        (INR, y and C in MW for 1 h)
Expected cost is minimized by the newsvendor quantile: C = F^-1(tau) with the critical ratio
tau = shortfall / (shortfall + surplus). F is built per hour from p10/p50/p90 as a split normal
(one scale below p50, one above), so any tau maps to a quantile; tau outside [0.1, 0.9] is an
extrapolation.

Compared policies: newsvendor, fixed percentages of p50 (configs/costs.toml), and the fixed
percentage that turns out best on the test year itself (tuned in hindsight, so an upper bound
for any fixed rule). Costs are assumptions; see configs/costs.toml.
"""

import tomllib
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.data.load import ROOT

COSTS = tomllib.loads((ROOT / "configs" / "costs.toml").read_text())
Z90 = NormalDist().inv_cdf(0.9)
HINDSIGHT_GRID = np.arange(0, 15.01, 0.1)  # percent


def critical_ratio(shortfall: float, surplus: float) -> float:
    return shortfall / (shortfall + surplus)


def forecast_quantile(f: pd.DataFrame, tau: float) -> pd.Series:
    """Quantile tau of the split normal through f's p10/p50/p90 (exact at 0.1, 0.5, 0.9)."""
    z = NormalDist().inv_cdf(tau)
    half = f["p90"] - f["p50"] if z >= 0 else f["p50"] - f["p10"]
    return f["p50"] + z * half / Z90


def outcome(y, commit, shortfall: float, surplus: float) -> dict:
    short = np.clip(np.asarray(y) - np.asarray(commit), 0, None)
    over = np.clip(np.asarray(commit) - np.asarray(y), 0, None)
    return {"total_cost_inr_crore": float((shortfall * short + surplus * over).sum()) / 1e7,
            "shortfall_hours": int((short > 0).sum()), "shortfall_mwh": float(short.sum()),
            "surplus_mwh": float(over.sum()),
            "mean_reserve_mw": float(np.mean(np.asarray(commit)))}


def simulate(preds: pd.DataFrame, costs: dict = COSTS) -> pd.DataFrame:
    """One row per (scenario, policy). preds: y, p10, p50, p90 per hour."""
    y, p50 = preds["y"], preds["p50"]
    rows = []
    for name, c in costs["scenarios"].items():
        s, o = c["shortfall"], c["surplus"]
        tau = critical_ratio(s, o)
        fixed = {pct: p50 * (1 + pct / 100) for pct in HINDSIGHT_GRID}
        best = min(fixed, key=lambda pct: outcome(y, fixed[pct], s, o)["total_cost_inr_crore"])
        policies = {"newsvendor": forecast_quantile(preds, tau),
                    **{f"fixed_{p}pct": p50 * (1 + p / 100) for p in costs["fixed"]["pct"]},
                    f"fixed_hindsight_{best:.1f}pct": fixed[best]}
        for policy, commit in policies.items():
            r = outcome(y, commit, s, o)
            r["mean_reserve_mw"] -= float(p50.mean())
            rows.append({"scenario": name, "shortfall_inr_mwh": s, "surplus_inr_mwh": o,
                         "critical_ratio": tau, "policy": policy, **r})
    out = pd.DataFrame(rows)
    hindsight = out[out["policy"].str.startswith("fixed_hindsight")].set_index("scenario")
    out["cost_vs_hindsight_fixed_pct"] = 100 * (
        out["total_cost_inr_crore"] / out["scenario"].map(hindsight["total_cost_inr_crore"]) - 1)
    return out


if __name__ == "__main__":
    from src.data.load import RESULTS
    from src.eval.report import load_predictions

    preds = load_predictions(["lightgbm_quantile"])["lightgbm_quantile"]
    table = simulate(preds)
    table.round(3).to_csv(RESULTS / "optimizer.csv", index=False)
    print(table.round(2).to_string())
