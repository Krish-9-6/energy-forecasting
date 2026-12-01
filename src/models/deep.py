"""LSTM and Transformer day-ahead forecasters with quantile outputs, trained with pinball loss.

One sample per forecast day D: a 192-step sequence made of the 168 known hours up to the
anchor (D-1 09:00) followed by D's 24 target hours. Every step carries calendar and hourly
weather features from src/features/build.py. Past steps also carry demand / level; target
steps carry 0 there and a flag. Level = mean of the 168 known hours, the same normalization as
LightGBM. The net outputs p10/p50/p90 of demand / level for the 24 target steps, built as
p50 -/+ softplus so quantiles never cross.

The LSTM reads the 192 hourly steps. The Transformer is PatchTST-style: each day-long patch
of 24 steps is one token (7 past days + the target day); hourly tokens were ~2x slower than
the LSTM on CPU. Both see the whole sequence (bidirectional LSTM, unmasked attention). That is
safe: inputs hold only known demand and target-day exogenous data, never target demand.

Intervals get the same per-hour split-CQR margins as LightGBM. To keep training time down
there is one net per refit, trained on history minus the last `calib_days` (LightGBM also
trains its p50 on those days). Refit monthly. Settings and seeds: configs/deep.toml.
"""

import tomllib

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data.load import ROOT
from src.eval.backtest import COLS, TARGET
from src.features.build import ANCHOR, WEATHER_COLS, calendar_features, weather_features
from src.models.lgbm import QUANTILES, conformal_margin

CONFIG = tomllib.loads((ROOT / "configs" / "deep.toml").read_text())
PAST, HORIZON = 168, 24
GAP = int(ANCHOR / pd.Timedelta(hours=1))  # anchor is 15 h before D 00:00
CYCLES = [("hour", 24), ("dow", 7), ("doy", 366)]
FLAGS = ["is_holiday", "is_diwali", "is_holi", "post_diwali", "is_lockdown"]
STEP_WEATHER = [*WEATHER_COLS, "heat_index", "cdh"]  # standardized; the rest are in [-1, 1]


def step_features(frame: pd.DataFrame) -> np.ndarray:
    cal = calendar_features(frame.index)
    cyc = [f(2 * np.pi * cal[c] / p) for c, p in CYCLES for f in (np.sin, np.cos)]
    w = weather_features(frame[WEATHER_COLS])[STEP_WEATHER]
    return np.column_stack([*cyc, cal[FLAGS], w]).astype(np.float32)


def windows(steps: np.ndarray, y: np.ndarray, starts: np.ndarray):
    """Inputs (n, 192, F + 2), normalized targets (n, 24) and level (n,) for days starting at
    row positions `starts` (D 00:00) of an hourly frame."""
    past = starts[:, None] - GAP - PAST + 1 + np.arange(PAST)
    target = starts[:, None] + np.arange(HORIZON)
    yp = y[past]
    level = yp.mean(axis=1)
    n = len(starts)
    xp = np.concatenate([steps[past], (yp / level[:, None])[..., None],
                         np.zeros((n, PAST, 1))], axis=-1)
    xt = np.concatenate([steps[target], np.zeros((n, HORIZON, 1)),
                         np.ones((n, HORIZON, 1))], axis=-1)
    X = np.concatenate([xp, xt], axis=1).astype(np.float32)
    return X, (y[target] / level[:, None]).astype(np.float32), level


class Net(nn.Module):
    def __init__(self, kind: str, n_in: int, d_model: int, layers: int, dropout: float,
                 heads: int = 4):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.inp = nn.Linear(n_in, d_model)
            self.body = nn.LSTM(d_model, d_model, layers, batch_first=True, bidirectional=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Linear(2 * d_model, 3)
        else:  # PatchTST-style: one token per 24 h patch, 7 past days + the target day
            self.inp = nn.Linear(HORIZON * n_in, d_model)
            self.pos = nn.Parameter(torch.zeros(1, (PAST + HORIZON) // HORIZON, d_model))
            layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                               batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Linear(d_model, HORIZON * 3)

    def forward(self, x):
        if self.kind == "lstm":
            o = self.head(self.body(self.inp(x))[0][:, -HORIZON:])
        else:
            patches = x.reshape(len(x), -1, HORIZON * x.shape[-1])
            h = self.body(self.inp(patches) + self.pos)
            o = self.head(h[:, -1]).reshape(len(x), HORIZON, 3)
        mid = 1 + o[..., 1]  # demand / level is close to 1
        softplus = nn.functional.softplus
        return torch.stack([mid - softplus(o[..., 0]), mid, mid + softplus(o[..., 2])], -1)


def train(kind: str, X: np.ndarray, Y: np.ndarray, cfg: dict) -> Net:
    torch.manual_seed(cfg["seed"])
    net = Net(kind, X.shape[-1], cfg["d_model"], cfg["layers"], cfg["dropout"],
              cfg.get("heads", 4))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    q = torch.tensor(list(QUANTILES.values()))
    X, Y = torch.from_numpy(X), torch.from_numpy(Y)
    gen = torch.Generator().manual_seed(cfg["seed"])
    net.train()
    for _ in range(cfg["epochs"]):
        for b in torch.randperm(len(X), generator=gen).split(cfg["batch_size"]):
            e = Y[b, :, None] - net(X[b])
            loss = torch.maximum(q * e, (q - 1) * e).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return net.eval()


def deep(kind: str, **overrides):
    """kind: "lstm" or "transformer". `overrides` replace config values (used by tests)."""
    cfg = {**CONFIG["train"], **CONFIG[kind], **overrides}
    n_w = len(STEP_WEATHER)
    state = {}

    def steps_for(frame):
        s = step_features(frame)
        s[:, -n_w:] = (s[:, -n_w:] - state["mean"]) / state["std"]
        return np.nan_to_num(s)

    def fit(history: pd.DataFrame):
        frame = history[[TARGET, *WEATHER_COLS]].asfreq("h")
        raw = step_features(frame)[:, -n_w:]
        state["mean"], state["std"] = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0) + 1e-6
        steps, y = steps_for(frame), frame[TARGET].to_numpy(float)
        starts = np.flatnonzero(frame.index.hour == 0)
        starts = starts[(starts >= GAP + PAST - 1) & (starts + HORIZON <= len(frame))]
        X, Y, _ = windows(steps, y, starts)
        ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(Y).all(axis=1)
        X, Y = X[ok], Y[ok]
        k = cfg["calib_days"]
        state["net"] = train(kind, X[:-k], Y[:-k], cfg)
        with torch.no_grad():
            p = state["net"](torch.from_numpy(X[-k:])).numpy()
        scores = np.maximum(p[..., 0] - Y[-k:], Y[-k:] - p[..., 2])  # (k, 24): one column/hour
        state["margin"] = np.array([conformal_margin(scores[:, h]) for h in range(HORIZON)])

    def model(history: pd.DataFrame, exog: pd.DataFrame) -> pd.DataFrame:
        month = exog.index[0].strftime("%Y-%m")
        if state.get("month") != month:
            fit(history)
            state["month"] = month
        first = exog.index[0] - ANCHOR - pd.Timedelta(hours=PAST - 1)
        recent = history.loc[history.index >= first, [TARGET, *WEATHER_COLS]]
        frame = pd.concat([recent, exog[WEATHER_COLS]]).asfreq("h")
        X, _, level = windows(steps_for(frame), frame[TARGET].to_numpy(float),
                              np.array([len(frame) - HORIZON]))
        with torch.no_grad():
            p = state["net"](torch.from_numpy(X)).numpy()[0]
        p[:, 0] -= state["margin"]
        p[:, 2] += state["margin"]
        return pd.DataFrame(np.sort(p * level[0], axis=1), index=exog.index, columns=COLS)

    return model


if __name__ == "__main__":
    import mlflow

    from src.data.load import RESULTS
    from src.eval.backtest import TEST_END, TEST_START, run_backtest
    from src.eval.metrics import score
    from src.features.build import load_model_data

    torch.set_num_threads(8)
    data = load_model_data()
    mlflow.set_experiment("day-ahead-deep")
    rows = []
    for kind in ("lstm", "transformer"):
        preds = run_backtest(deep(kind), data, exog_cols=WEATHER_COLS)
        preds.to_csv(RESULTS / "predictions" / f"{kind}.csv")
        metrics = score(preds)
        rows.append({"model": kind, **metrics, "test_start": TEST_START, "test_end": TEST_END})
        with mlflow.start_run(run_name=kind):
            mlflow.log_params({**CONFIG["train"], **CONFIG[kind], "refit": "monthly"})
            mlflow.log_metrics(metrics)
        print(kind, {k: round(v, 3) for k, v in metrics.items()})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "deep.csv", index=False)
