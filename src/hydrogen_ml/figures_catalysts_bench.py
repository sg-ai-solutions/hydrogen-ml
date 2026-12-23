"""Figures of the DA1 benchmark (parity and learning curves; MAE by model and split). Style from hydrogen_ml.style.

Readable in black and white: splits differ by marker shape (MAE figure) or by line style and open/filled markers
(learning curves), models by marker shape (learning curves); colour is only a second cue. No transparency (EPS has none): light points are opaque grey.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from . import style
from .da1_bench import DFT_FLOOR, MODEL_ORDER, SPLIT_ORDER
from .paths import FIGURES

TARGET_LABEL = {"H": r"$\mathit{E}_\mathrm{H}$", "N": r"$\mathit{E}_\mathrm{N}$", "NH": r"$\mathit{E}_\mathrm{NH}$"}
MODEL_TICK = {"mean": "mean", "1-NN": "1-NN", "element avg.": "element\naverage", "comp. interp.": "comp.\ninterp.",
              "ridge": "ridge", "random forest": "random\nforest", "gradient boosting": "gradient\nboosting",
              "N scaling": "scaling\nfrom $\\mathit{E}_\\mathrm{N}$"}


def model_name(m: str) -> str:
    """Model name on one line, as on the MAE tick labels (one name per model across both figures)."""
    return MODEL_TICK.get(m, m).replace("\n", " ")


SPLIT_LOOK = {  # marker, colour, short legend name
    "random": ("o", style.COLORS["black"], "random"),
    "grouped (pair)": ("s", style.COLORS["blue"], "grouped by pair"),
    "leave one element out": ("^", style.COLORS["orange"], "leave one element out"),
    "LOCO (k-means)": ("D", style.COLORS["green"], "LOCO, k = 2–10"),
    "value range": ("v", style.COLORS["red"], "value range, 5 % tails"),
    # DA3 (OC20) splits that DA1 does not have (random and leave one element out keep the DA1 look)
    "grouped (bulk)": ("p", style.COLORS["purple"], "grouped by bulk"),
    "grouped (composition)": ("H", "0.5", "grouped by composition"),
    "grouped (element set)": ("h", style.COLORS["sky"], "grouped by element set"),
    "OC20 val, in domain": ("X", style.COLORS["grey"], "OC20 in domain"),
    "OC20 val, out of domain": ("P", style.COLORS["yellow"], "OC20 out of domain"),
}
LC_MODEL_MARKER = ["o", "s", "^", "D", "v"]
_LOG_TICKS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]


def _log_axis(ax, which="y", ticks=_LOG_TICKS):
    axis = ax.yaxis if which == "y" else ax.xaxis
    (ax.set_yscale if which == "y" else ax.set_xscale)("log")
    axis.set_major_locator(LogLocator(base=10, subs=None, numticks=20))
    lim = ax.get_ylim() if which == "y" else ax.get_xlim()
    axis.set_ticks([t for t in ticks if lim[0] <= t <= lim[1]])
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


BAND = 1.0  # eV, dashed guide lines of the parity panels: errors beyond them are counted in the text (our pick)


def figure_parity_learning(pred: pd.DataFrame, parity_models: list, lc: pd.DataFrame, lc_models: list, target: str = "N",
                           mean_mae: dict | None = None, floor: float = DFT_FLOOR, band: float = BAND,
                           name: str = "da1_parity_learning",
                           folder: Path | str = FIGURES, strict: bool = True, save: bool = True):
    """Figure (117 mm wide): a parity plots of three models under the grouped split for one target, with dashed
    guide lines at +/- `band` around the diagonal; b learning curves, random vs grouped, with the DFT reproduction MAE
    (`floor`) as a dash-dot line.

    pred: one test prediction per alloy (columns model, y, yhat), e.g. seed 0 of the grouped split. An optional boolean
    column `doubtful` (label replaced by a weaker site, or no hollow site stored) draws those alloys as filled squares.
    lc: one row per fold (columns split, model, n_train_alloys, MAE); median and interquartile range over folds and
    seeds are drawn. mean_mae: {split: MAE of the mean model at the largest size}, drawn as a reference line.
    """
    style.apply(strict=strict)
    H = 104.0
    fig = style.figure("full", H)
    # (a) three square parity panels on the top row
    w, gap, left = 0.245, 0.07, 0.095
    lab = TARGET_LABEL.get(target, target)
    sub = pred[pred.model.isin(parity_models)]
    lo = np.floor(min(sub.y.min(), sub.yhat.min()) - 0.2)
    hi = np.ceil(max(sub.y.max(), sub.yhat.max()) + 0.2)
    maes = {m: float(np.abs(pred[pred.model == m].yhat - pred[pred.model == m].y).mean()) for m in parity_models}
    # two decimals, or three where two decimals would print the same MAE for two models
    nd = 2 if len({f"{v:.2f}" for v in maes.values()}) == len(maes) else 3
    axes = []
    for i, m in enumerate(parity_models):
        ax = fig.add_axes([left + i * (w + gap), 1 - 44.0 / H, w, 33.0 / H])
        g = pred[pred.model == m]
        for d in (-band, band):
            ax.plot([lo, hi], [lo + d, hi + d], ls=(0, (4, 3)), color="0.35", lw=0.5, zorder=2)
        ax.plot([lo, hi], [lo, hi], "-", color="0.3", lw=0.6, zorder=2)
        odd = g.doubtful.to_numpy(bool) if "doubtful" in g else np.zeros(len(g), bool)
        ax.plot(g.y[~odd], g.yhat[~odd], "o", ms=1.5, mfc="none", mew=0.35, color="0.35", zorder=3)
        ax.plot(g.y[odd], g.yhat[odd], "s", ms=1.4, mew=0, color=style.COLORS["red"], zorder=4)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ticks = np.arange(np.ceil(lo / 2) * 2, hi + 1e-9, 2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        mae = maes[m]
        ax.set_title(model_name(m), pad=3)
        # top left, far from the diagonal where no point lies; clear of the inward ticks (x = 0.06)
        ax.text(0.06, 0.95, f"MAE {mae:.{nd}f} eV", transform=ax.transAxes, ha="left", va="top")
        ax.set_xlabel(f"DFT {lab} (eV)")
        if i == 0:
            ax.set_ylabel(f"Predicted {lab} (eV)")
        else:
            ax.set_yticklabels([])
        axes.append(ax)
    style.panel_label(axes[0], "a", x=-0.30, y=1.06)

    # (b) learning curves
    ax = fig.add_axes([left, 11.0 / H, 0.97 - left, 40.0 / H])
    splits = [s for s in ("random", "grouped (pair)") if s in set(lc.split)]
    g = lc[lc.model.isin(lc_models) & lc.split.isin(splits)]
    stat = g.groupby(["model", "split", "n_train_alloys"]).MAE.quantile([0.25, 0.5, 0.75]).unstack().reset_index()
    handles, labels = [], []
    for j, m in enumerate(lc_models):
        mk = LC_MODEL_MARKER[j % len(LC_MODEL_MARKER)]
        for s in splits:
            q = stat[(stat.model == m) & (stat.split == s)].sort_values("n_train_alloys")
            x = q.n_train_alloys.to_numpy(float) * (1.0 if s == "random" else 1.06)  # small offset: bars not on top
            filled = s == "random"
            ax.errorbar(x, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]], fmt=mk + ("-" if filled else "--"),
                        ms=2.6, mew=0.6, lw=0.8, elinewidth=0.5, capsize=1.2, color="k",
                        mfc="k" if filled else "white", zorder=3)
        handles.append(Line2D([], [], ls="none", marker=mk, ms=2.6, mew=0.6, color="k"))
        labels.append(model_name(m))
    for s in splits:
        handles.append(Line2D([], [], ls="-" if s == "random" else "--", marker="o", ms=2.6, mew=0.6, lw=0.8,
                              color="k", mfc="k" if s == "random" else "white"))
        labels.append("random split" if s == "random" else "grouped by pair")
    if mean_mae:
        v = float(np.mean(list(mean_mae.values())))
        ax.axhline(v, color="0.35", ls=":", lw=0.8, zorder=1)
        handles.append(Line2D([], [], color="0.35", ls=":", lw=0.8))
        labels.append("mean model")
    ax.axhline(floor, color="0.35", ls="-.", lw=0.7, zorder=1)
    handles.append(Line2D([], [], color="0.35", ls="-.", lw=0.7))
    labels.append(f"DFT reproduction {floor:.2f} eV")
    xs = np.sort(g.n_train_alloys.unique())
    ax.set_xscale("log")
    ax.set_xlim(xs.min() / 1.35, xs.max() * 1.35)
    ax.set_xticks(xs)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ymax = max(float(stat[0.75].max()), v if mean_mae else 0) * 1.6
    ax.set_ylim(floor / 1.4, ymax)
    _log_axis(ax, "y")
    ax.set_xlabel("Training alloys (plus the pure metals)")
    ax.set_ylabel(f"MAE of {lab} (eV)")
    # key inside, in the empty band between the floor line and the lowest curve
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 0.115), ncol=3, handlelength=1.9,
              handletextpad=0.5, labelspacing=0.3, columnspacing=0.7, borderaxespad=0.4)
    style.panel_label(ax, "b", x=-0.09, y=1.0)
    paths = style.save(fig, name, folder=folder) if save else []
    return fig, paths


def _mae_panel(ax, fm: pd.DataFrame, models: list, splits: list, floor: float | None, offsets: np.ndarray, ylim):
    """Per-fold MAE (small opaque grey points) and the median per split (large marker) for each model slot.
    floor: height of the dash-dot line, None for no line.

    A model slot with no result in this panel is marked "n.a." so that it does not read as an empty result."""
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        if not (fm.model == m).any():
            ax.text(i, np.sqrt(ylim[0] * ylim[1]), "n.a.", ha="center", va="center", color="0.35")
            continue
        for s, dx in zip(splits, offsets):
            v = fm[(fm.model == m) & (fm.split == s)].MAE.to_numpy(float)
            if len(v) == 0:
                continue
            x = i + dx + rng.uniform(-0.035, 0.035, len(v))
            ax.plot(x, v, "o", ms=1.1, mew=0, color="0.72", zorder=2)
            mk, col, _ = SPLIT_LOOK[s]
            ax.plot([i + dx], [np.median(v)], mk, ms=3.6, mew=0.6, mec="k", color=col, zorder=4)
    for i in range(1, len(models)):
        ax.axvline(i - 0.5, color="0.88", lw=0.5, zorder=0)
    if floor is not None:
        ax.axhline(floor, color="0.35", ls="-.", lw=0.7, zorder=1)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(*ylim)
    _log_axis(ax, "y")
    ax.set_xticks(range(len(models)))
    ax.tick_params(axis="x", which="both", length=0)


def figure_split_benchmark(fm: pd.DataFrame, targets=("H", "N", "NH"), models: list | None = None, splits: list | None = None,
                           floor: float = DFT_FLOOR, da3: pd.DataFrame | None = None, da3_models: list | None = None,
                           da3_splits: list | None = None, da3_label: str = r"MAE of $\mathit{E}_\mathrm{N}$ (eV)",
                           da3_tag: str = "OC20",
                           name: str = "da1_mae_model_split", folder: Path | str = FIGURES,
                           strict: bool = True, save: bool = True):
    """Figure (117 mm wide): MAE per model x split type, one panel per target (E_H, E_N, E_NH on DA1).

    fm: fold metrics with columns target, split, model, MAE (one row per fold x seed). The mean model is the baseline
    on the same axes; the dash-dot line is the DFT reproduction MAE of DA1 (not drawn on DA3, another code and
    functional). da3: optional fold metrics of the same benchmark
    on DA3 (OC20), drawn as an extra bottom panel on the same model slots and the same axis (columns split, model,
    MAE; one target); its splits that DA1 does not have are added to the legend (looks in SPLIT_LOOK, else a default
    look). da3_label: y-axis label of that panel; da3_tag: data set name written in its upper right corner.
    """
    style.apply(strict=strict)
    models = models or [m for m in MODEL_ORDER if m in set(fm.model)]
    splits = splits or [s for s in SPLIT_ORDER if s in set(fm.split)]
    n_rows = len(targets) + (da3 is not None)
    d_splits = []
    if da3 is not None:
        d_models = da3_models or models  # same slots as DA1: one tick row serves every panel
        d_splits = da3_splits or [s for s in dict.fromkeys(da3.split)]
        for s in d_splits:
            SPLIT_LOOK.setdefault(s, ("P", "0.5", s))
    legend_splits = splits + [s for s in d_splits if s not in splits]
    legend_rows = int(np.ceil((len(legend_splits) + 1) / 3))
    row_h = 30.0
    top_mm, bottom_mm, gap_mm = 10.0 + 3.6 * max(0, legend_rows - 2), 11.0, 3.5
    H = top_mm + bottom_mm + n_rows * row_h + (n_rows - 1) * gap_mm
    fig = style.figure("full", H)
    offsets = np.linspace(-0.3, 0.3, len(splits))
    v = fm.MAE.to_numpy(float)
    if da3 is not None:
        v = np.r_[v, da3.MAE.to_numpy(float)]
    ylim = (min(floor, np.nanmin(v)) / 2.1, np.nanmax(v) * 1.4)  # room under the floor line for its label
    axes = []
    for r, t in enumerate(targets):
        y0 = bottom_mm + (n_rows - 1 - r) * (row_h + gap_mm)
        ax = fig.add_axes([0.105, y0 / H, 0.885, row_h / H])
        _mae_panel(ax, fm[fm.target == t], models, splits, floor, offsets, ylim)
        ax.set_ylabel(f"MAE of {TARGET_LABEL.get(t, t)} (eV)")
        ax.set_xticklabels([MODEL_TICK.get(m, m) for m in models] if r == n_rows - 1 else [])
        style.panel_label(ax, "abcdefg"[r], x=-0.085, y=0.93)
        axes.append(ax)
    if da3 is not None:
        ax = fig.add_axes([0.105, bottom_mm / H, 0.885, row_h / H])
        _mae_panel(ax, da3, d_models, d_splits, None, np.linspace(-0.3, 0.3, len(d_splits)), ylim)
        ax.set_ylabel(da3_label)
        ax.text(0.985, 0.93, da3_tag, transform=ax.transAxes, ha="right", va="top")
        ax.set_xticklabels([MODEL_TICK.get(m, m) for m in d_models])
        style.panel_label(ax, "abcdefg"[len(targets)], x=-0.085, y=0.93)
        axes.append(ax)
    handles = [Line2D([], [], ls="none", marker=SPLIT_LOOK[s][0], ms=3.6, mew=0.6, mec="k", color=SPLIT_LOOK[s][1])
               for s in legend_splits]
    labels = [SPLIT_LOOK[s][2] for s in legend_splits]
    handles += [Line2D([], [], ls="none", marker="o", ms=1.6, mew=0, color="0.72")]
    labels += ["one fold (or seed)"]
    # the floor line is named in the top panel, just under it at the left (no fold lies that low)
    axes[0].text(0.02, floor / 1.07, f"DFT reproduction {floor:.2f} eV", transform=axes[0].get_yaxis_transform(),
                 ha="left", va="top", bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.545, 1.0), handlelength=1.6,
               handletextpad=0.3, columnspacing=1.0, labelspacing=0.3, frameon=False)
    paths = style.save(fig, name, folder=folder) if save else []
    return fig, paths
