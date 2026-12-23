"""Quick-look figures for the DB1 inventory (diagnostics), in the common style."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .db1 import ANALYTICAL_WINDOWS, REGIME_CHANGE_H, TECHNIQUES  # noqa: E402
from . import style  # noqa: E402
from .paths import FIGURES  # noqa: E402

DB1_FIGURES = FIGURES / "DB1"


def _marks(ax, events: pd.DataFrame | None):
    """Doc events (thin lines), analytical windows (grey) and the 15,100 h regime change."""
    for a, b in ANALYTICAL_WINDOWS:
        ax.axvspan(a, b, color="0.85", lw=0, zorder=0)
    if events is not None:
        for t, kind in zip(events["time_h"], events["kind"]):
            ax.axvline(t, color="tab:red" if kind == "unplanned" else "0.6", lw=0.5, alpha=0.6, zorder=1)
    ax.axvline(REGIME_CHANGE_H, color="k", ls="--", lw=0.8, zorder=1)


def overview(pol: pd.DataFrame, hold: pd.DataFrame, hfr: pd.DataFrame, temp_hourly: pd.DataFrame,
             events: pd.DataFrame | None = None, path: Path | str | None = None):
    """Four panels against time: hold current at 2 V, Ecell at 1 and 3 A/cm2, HFR, temperature."""
    style.apply(strict=False)
    fig, axes = plt.subplots(4, 1, figsize=(174 * style.MM, 200 * style.MM), sharex=True)

    ax = axes[0]
    ax.plot(hold["time_h"], hold["j_A_cm2"], ".", ms=1.5, color="tab:blue")
    ax.set_ylabel("j at 2 V\n(A cm$^{-2}$)")
    ax.set_title("DB1 overview: stress holds, polarisation curves, HFR, temperature")

    ax = axes[1]
    for tq, mk in ((3, "o"), (5, "s")):
        for jset, col in ((1.0, "tab:green"), (3.0, "tab:purple")):
            s = pol[(pol["technique"] == tq) & (pol["cycle"] == 2) & np.isclose(pol["j_set"], jset)]
            ax.plot(s["time_h"], s["voltage_V"], mk, ms=2, mfc="none", color=col,
                    label=f"{jset:g} A cm$^{{-2}}$, T{tq}")
    ax.set_ylabel("Ecell (V)\n3rd curve")
    ax.legend(ncol=4, loc="upper left", frameon=False)

    ax = axes[2]
    s = hfr[hfr["technique"] == 2] if len(hfr) else hfr
    if len(s):
        ax.plot(s["time_h"], s["hfr_mohm_cm2"], ".", ms=1.5, color="tab:orange")
        lo, hi = np.nanpercentile(s["hfr_mohm_cm2"], [1, 99])
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    ax.set_ylabel("HFR at 2 V\n(mΩ cm$^2$)")

    ax = axes[3]
    ax.plot(temp_hourly["hour"], temp_hourly["temp_C"], "-", lw=0.5, color="tab:red")
    ax.set_ylabel("T (°C)\nhourly median")
    ax.set_xlabel("time (h)")

    for ax in axes:
        _marks(ax, events)
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def one_loop(df: pd.DataFrame, loop: int, path: Path | str | None = None):
    """Voltage and current density of one loop, coloured by technique (EIS rows left out)."""
    d = df[(df["loop"] == loop) & (df["freq_Hz"] == 0)]
    style.apply(strict=False)
    fig, axes = plt.subplots(2, 1, figsize=(174 * style.MM, 105 * style.MM), sharex=True)
    for tq, g in d.groupby("technique"):
        lab = f"T{tq}: {TECHNIQUES.get(int(tq), '')}"
        axes[0].plot(g["time_h"], g["voltage_V"], ".", ms=1, label=lab)
        axes[1].plot(g["time_h"], g["j_A_cm2"], ".", ms=1)
    axes[0].set_ylabel("voltage (V)")
    axes[1].set_ylabel("j (A cm$^{-2}$)")
    axes[1].set_xlabel("time (h)")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, markerscale=8, frameon=False, ncol=2, loc="upper center",
                   bbox_to_anchor=(0.5, -0.28))  # below the panels, off the data
    axes[0].set_title(f"DB1, loop {loop}")
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig
