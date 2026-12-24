"""Figure of the retrospective active-learning search on DA1. Style from hydrogen_ml.style.

Readable in black and white: strategies differ by line style and marker shape (filled or open); colour is only a
second cue. No transparency (EPS has none): the interquartile ranges are opaque fills of one light grey drawn under
every line (band="fill", default), so where two ranges overlap the grey shows their union; or vertical bars at the
marker positions (band="bars", offset a few calculations per strategy).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from . import style
from .da1_active import STRATEGIES, band, expected_random_hits
from .paths import FIGURES

# strategy: (line style, marker, filled, colour, legend name)
STRATEGY_LOOK = {
    "random": ("-", "o", False, style.COLORS["black"], "random picking"),
    "greedy": ("--", "s", False, style.COLORS["orange"], "greedy (RF mean nearest the centre)"),
    "RF + P(window)": ("-", "^", True, style.COLORS["blue"], "random forest, P(in window)"),
    "GP + P(window)": ("-.", "D", True, style.COLORS["green"], "Gaussian process, P(in window)"),
}
MARK_EVERY = 50  # calculations between markers (and interquartile bars)
BAND_GREY = "0.86"  # opaque light grey of the interquartile fills


def _panel(ax, cv: pd.DataFrame, col: str, K: int, N: int, strategies, budget: int, band_style: str):
    """One panel: median curve + interquartile range per strategy, the exact random expectation, the ceiling K."""
    n = np.arange(budget + 1)
    drawn = {}
    q_all = band(cv[cv.n_calc <= budget], col)
    marks = np.arange(MARK_EVERY, budget + 1, MARK_EVERY)
    # bars of the strategies side by side, a few calculations apart (our pick); no offset with fills
    offsets = np.linspace(-6, 6, len(strategies)) if band_style == "bars" else np.zeros(len(strategies))
    if band_style == "fill":
        for s in strategies:
            q = q_all[q_all.strategy == s].sort_values("n_calc")
            ax.fill_between(q.n_calc, q.q25, q.q75, color=BAND_GREY, lw=0, zorder=1)
    for i, s in enumerate(strategies):
        ls, mk, filled, colr, _ = STRATEGY_LOOK[s]
        q = q_all[q_all.strategy == s].sort_values("n_calc")
        med = q["median"].to_numpy(float)
        ax.plot(q.n_calc, med, ls=ls, color=colr, lw=1.0, zorder=3)
        at = q.set_index("n_calc").loc[marks]
        x = marks + offsets[i]
        if band_style == "bars":
            ax.errorbar(x, at["median"], yerr=[at["median"] - at.q25, at.q75 - at["median"]], fmt="none",
                        ecolor=colr, elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=3)
        ax.plot(x, at["median"], ls="none", marker=mk, ms=3.2, mew=0.7, color=colr,
                mfc=colr if filled else "white", zorder=4)
        drawn[s] = {"median_at_budget": float(med[-1]), "q25_at_budget": float(q.q25.iloc[-1]),
                    "q75_at_budget": float(q.q75.iloc[-1])}
    ax.plot(n, expected_random_hits(n, K, N), ls=":", color="0.35", lw=0.9, zorder=2)
    ax.axhline(K, color="0.35", ls=(0, (6, 2)), lw=0.7, zorder=2)
    ax.text(0.03, K, f"all {K:,} in the pool", transform=ax.get_yaxis_transform(), ha="left", va="bottom")
    ax.set_xlim(0, budget * 1.03)
    ax.set_ylim(0, K * 1.12)
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.xaxis.set_minor_locator(MultipleLocator(MARK_EVERY))
    ax.set_xlabel("Calculations (alloys computed)")
    return drawn


def figure_active_learning(cv: pd.DataFrame, K: int, N: int, K_cheap: int | None = None, strategies=STRATEGIES,
                           budget: int = 300, band_style: str = "fill", height_mm: float = 68.0,
                           name: str = "da1_active_learning", folder: Path | str = FIGURES, strict: bool = True,
                           save: bool = True):
    """Figure (117 mm wide): hits found vs calculations in a retrospective search of the DA1 alloy pool.

    a all hits (E_N in the optimum window); b, when K_cheap is given, the cheap hits (no platinum-group metal, Re, Au
    or Ag). Median over the starts (line, markers every MARK_EVERY calculations) and interquartile range (grey fill, or
    bars with band_style="bars"); dotted line, expected hits of random picking (n K / N, exact); dashed line, all
    hits in the pool (the ceiling).

    cv: long table from `da1_active.curves` (columns strategy, start, n_calc, hits, cheap_hits). K, K_cheap: hits and
    cheap hits among the N candidates. Returns (figure, saved paths); fig.drawn holds the numbers drawn.
    """
    if band_style not in ("bars", "fill"):
        raise ValueError("band_style is 'bars' or 'fill'")
    style.apply(strict=strict)
    strategies = [s for s in strategies if s in set(cv.strategy)]
    two = K_cheap is not None
    fig = style.figure("full", height_mm)
    H = height_mm
    top_mm, bottom_mm = 15.0, 10.5  # legend above, x label below
    left, right, gap = 0.085, 0.985, 0.095
    w = (right - left - (gap if two else 0)) / (2 if two else 1)
    axes, drawn = [], {}
    specs = [("hits", K, "Hits found ($\\mathit{E}_\\mathrm{N}$ in the window)")]
    if two:
        specs.append(("cheap_hits", K_cheap, "Hits without precious metals"))  # no platinum-group metal, Re, Au or Ag
    for i, (col, k, ylab) in enumerate(specs):
        ax = fig.add_axes([left + i * (w + gap), bottom_mm / H, w, 1 - (top_mm + bottom_mm) / H])
        drawn[col] = _panel(ax, cv, col, k, N, strategies, budget, band_style)
        ax.set_ylabel(ylab)
        if two:
            style.panel_label(ax, "ab"[i], x=-0.13, y=1.015)
        axes.append(ax)
    handles, labels = [], []
    for s in strategies:
        ls, mk, filled, colr, lab = STRATEGY_LOOK[s]
        handles.append(Line2D([], [], ls=ls, marker=mk, ms=3.2, mew=0.7, lw=1.0, color=colr,
                              mfc=colr if filled else "white"))
        labels.append(lab)
    handles.append(Line2D([], [], ls=":", color="0.35", lw=0.9))
    labels.append("random picking, expected")
    handles.append(Line2D([], [], ls=(0, (6, 2)), color="0.35", lw=0.7))
    labels.append("all hits in the pool")
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0), handlelength=2.6,
               handletextpad=0.5, columnspacing=1.6, labelspacing=0.3, frameon=False)
    fig.drawn = {"K": K, "K_cheap": K_cheap, "N": N, "budget": budget, "drawn": drawn}
    paths = style.save(fig, name, folder=folder) if save else []
    if not save:
        w_mm, h_mm = style.printed_size_mm(fig)
        print(f"{name}: printed size {w_mm:.1f} x {h_mm:.1f} mm (not saved)")
    return fig, paths
