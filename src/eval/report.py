"""Error breakdown plots from saved backtest predictions (results/predictions/*.csv)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.load import RESULTS  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK2, GRID, SURFACE = "#52514e", "#e4e3df", "#fcfcfb"
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "axes.titlelocation": "left", "font.size": 10,
}


def load_predictions(names: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for n in names:
        df = pd.read_csv(RESULTS / "predictions" / f"{n}.csv", index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("Asia/Kolkata")
        out[n] = df
    return out


def error_by(preds: dict[str, pd.DataFrame], by: str, fname: str):
    """MAE (GW) per hour of day or per month, one line per model. Returns the table."""
    table = pd.DataFrame({
        n: (p["y"] - p["p50"]).abs().groupby(getattr(p.index, by)).mean() / 1e3
        for n, p in preds.items()
    })
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for color, n in zip(SERIES, table.columns, strict=False):
            ax.plot(table.index, table[n], color=color, label=n, marker="o", markersize=4)
        label = {"hour": "Hour of day (IST)", "month": "Month"}[by]
        ax.set(title=f"Backtest MAE by {by}", xlabel=label, ylabel="MAE (GW)")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / fname, dpi=150)
        plt.close(fig)
    return table


def importance_plot(imp: pd.Series, fname: str, top: int = 20):
    imp = imp.sort_values().tail(top)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(imp.index, imp.values, color=SERIES[0], height=0.7)
        ax.set(title="LightGBM (p50) feature importance", xlabel="Share of total gain (%)")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / fname, dpi=150)
        plt.close(fig)
