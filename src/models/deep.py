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
LAGS = (24, 48, 168)


def step_features(frame: pd.DataFrame) -> np.ndarray:
    cal = calendar_features(frame.index)
    cyc = [f(2 * np.pi * cal[c] / p) for c, p in CYCLES for f in (np.sin, np.cos)]
    w = weather_features(frame[WEATHER_COLS])[STEP_WEATHER]
    return np.column_stack([*cyc, cal[FLAGS], w]).astype(np.float32)


def windows(steps: np.ndarray, y: np.ndarray, starts: np.ndarray, lags: bool = False):
    """Inputs (n, 192, F + 2 [+ 3]), normalized targets (n, 24) and level (n,) for 24-hour
    targets starting at row positions `starts` of an hourly frame. The anchor is always GAP
    hours before the start. With `lags`, target steps also carry demand / level 24, 48 and
    168 h earlier (LightGBM's top features), 0 where that hour is after the anchor (the 24 h
    lag for target hours 10-23); past steps carry 0 in those channels."""
    past = starts[:, None] - GAP - PAST + 1 + np.arange(PAST)
    target = starts[:, None] + np.arange(HORIZON)
    yp = y[past]
    level = yp.mean(axis=1)
    n, f32 = len(starts), np.float32  # float32 throughout: windows are large with stride 1
    extra = 3 if lags else 0
    xp = np.concatenate([steps[past], (yp / level[:, None]).astype(f32)[..., None],
                         np.zeros((n, PAST, 1 + extra), f32)], axis=-1)
    tail = [np.zeros((n, HORIZON, 1), f32), np.ones((n, HORIZON, 1), f32)]
    if lags:
        anchor = starts[:, None] - GAP
        for lag in LAGS:
            known = target - lag <= anchor
            lagged = np.where(known, y[target - lag] / level[:, None], 0.0)
            tail.append(lagged.astype(f32)[..., None])
    xt = np.concatenate([steps[target], *tail], axis=-1)
    X = np.concatenate([xp, xt], axis=1)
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


def train(kind: str, X: np.ndarray, Y: np.ndarray, cfg: dict, net: Net | None = None,
          epochs: int | None = None) -> Net:
    """Train a new net, or continue training `net` (warm start) for `epochs`."""
    torch.manual_seed(cfg["seed"])
    if net is None:
        net = Net(kind, X.shape[-1], cfg["d_model"], cfg["layers"], cfg["dropout"],
                  cfg.get("heads", 4))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    q = torch.tensor(list(QUANTILES.values()))
    X, Y = torch.from_numpy(X), torch.from_numpy(Y)
    gen = torch.Generator().manual_seed(cfg["seed"])
    net.train()
    for _ in range(epochs or cfg["epochs"]):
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
        warm = cfg["update_epochs"] > 0 and "net" in state
        if not warm:  # warm starts keep the first fit's scaling so inputs mean the same thing
            raw = step_features(frame)[:, -n_w:]
            state["mean"], state["std"] = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0) + 1e-6
        steps, y = steps_for(frame), frame[TARGET].to_numpy(float)
        lo, hi = GAP + PAST - 1, len(frame) - HORIZON

        def usable(starts):
            starts = starts[(starts >= lo) & (starts <= hi)]
            X, Y, _ = windows(steps, y, starts, cfg["lags"])
            ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(Y).all(axis=1)
            return starts[ok], X[ok], Y[ok]

        # calibration: the last calib_days forecast days (00:00 starts), never trained on
        days, Xc, Yc = usable(np.flatnonzero(frame.index.hour == 0))
        k = cfg["calib_days"]
        Xc, Yc, first_calib = Xc[-k:], Yc[-k:], days[-k]
        # training: day starts only, or every `stride_hours` hours (same task, more samples)
        step = cfg["stride_hours"]
        cand = np.arange(lo, hi + 1, step) if step else days
        _, X, Y = usable(cand[cand + HORIZON <= first_calib])
        if warm:
            state["net"] = train(kind, X, Y, cfg, state["net"], cfg["update_epochs"])
        else:
            state["net"] = train(kind, X, Y, cfg)
        with torch.no_grad():
            p = state["net"](torch.from_numpy(Xc)).numpy()
        scores = np.maximum(p[..., 0] - Yc, Yc - p[..., 2])  # (k, 24): one column per hour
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
                              np.array([len(frame) - HORIZON]), cfg["lags"])
        with torch.no_grad():
            p = state["net"](torch.from_numpy(X)).numpy()[0]
        p[:, 0] -= state["margin"]
        p[:, 2] += state["margin"]
        return pd.DataFrame(np.sort(p * level[0], axis=1), index=exog.index, columns=COLS)

    return model


# Tuning runs on a validation year before the test year; the test year is run once with the
# chosen settings in configs/deep.toml. Each step adds one change to the previous one.
VAL_START, VAL_END = "2022-05-01", "2023-04-30"
STRIDE = {"lstm": 3, "transformer": 1}  # LSTM at stride 1 is ~60 s/epoch on CPU


def tuning_grid(kind: str) -> dict:
    """Setups are explicit, so the grid does not change when deep.toml takes a winner."""
    v1 = dict(lags=False, stride_hours=0, epochs=40, update_epochs=0)
    stride = {**v1, "lags": True, "stride_hours": STRIDE[kind], "epochs": 10}
    return {"v1": v1, "lags": {**v1, "lags": True}, "lags_stride": stride,
            "lags_stride_finetune": {**stride, "update_epochs": 2}}


if __name__ == "__main__":
    import sys

    import mlflow

    from src.data.load import RESULTS
    from src.eval.backtest import TEST_END, TEST_START, run_backtest
    from src.eval.metrics import score
    from src.features.build import load_model_data

    torch.set_num_threads(8)
    data = load_model_data()
    if len(sys.argv) > 2 and sys.argv[1] == "tune":  # python -m src.models.deep tune lstm
        kind = sys.argv[2]
        out = RESULTS / f"deep_tuning_{kind}.csv"
        rows = pd.read_csv(out).to_dict("records") if out.exists() else []
        done = {r["setup"] for r in rows}  # resume: skip setups already saved
        for name, overrides in tuning_grid(kind).items():
            if name in done:
                continue
            preds = run_backtest(deep(kind, **overrides), data, VAL_START, VAL_END,
                                 exog_cols=WEATHER_COLS)
            rows.append({"model": kind, "setup": name, **overrides, **score(preds),
                         "val_start": VAL_START, "val_end": VAL_END})
            pd.DataFrame(rows).round(4).to_csv(out, index=False)
            print(name, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)})
        sys.exit()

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
