"""Figures of the electrolyser monitoring analyses (signal to features, detection, forecast, unseen cells). Style from hydrogen_ml.style."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MultipleLocator, NullFormatter

from . import style
from .db1 import ANALYTICAL_WINDOWS, REGIME_CHANGE_H
from .db1_health import BREAK_IN_H
from .paths import FIGURES

BLOCK_NAMES = {1: "conditioning", 2: "stress at 2 V", 3: "curves", 4: "start-stop", 5: "curves"}
BLOCK_COLORS = {1: "#f2f2f2", 2: "#ddeaf6", 3: "#fdebd3", 4: "#dff1e9", 5: "#fdebd3"}


def _sci(label: str, x: float) -> str:
    """'label = 2.3 × 10^-7' in mathtext (same font as the rest)."""
    if not np.isfinite(x) or x <= 0:
        return f"{label} = n/a"
    e = int(np.floor(np.log10(x)))
    return rf"{label} = {x / 10**e:.1f} $\times$ 10$^{{{e}}}$"


def figure_signal_to_features(curves_ind: pd.DataFrame, loop_rows: pd.DataFrame, loop_id: int, one_curve: pd.DataFrame,
                              one_fit: dict, holds: pd.DataFrame, envelope: pd.DataFrame, trend_lines: list,
                              events: pd.DataFrame, transition: tuple = (13608.0, 15136.0),
                              name: str = "db1_signal_to_features"):
    """Figure (117 mm wide): a whole record, b one loop segmented, c one curve with its fit, d health indicator.

    Readable in black and white: open vs filled markers and long vs short event ticks (a), circles vs squares and
    dashed vs solid fit (c), circles vs triangles, open markers for loops not fitted (d).

    curves_ind: curve table with V_3 and `use`, third curve after stress (technique 3, cycle 2).
    loop_rows: raw rows of one loop (EIS rows removed). one_curve: j_set, voltage_V, hfr_ohm_cm2.
    holds: cleaned holds with j_80 and `use`. envelope: reversible_split output (start/end).
    trend_lines: list of (t, y) of the piecewise fits on the envelope (one per regime).
    """
    style.apply()
    fig = style.figure("full", 120)  # full text width, 117 mm
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.42, left=0.115, right=0.985, top=0.955, bottom=0.075)

    # (a) whole record: Ecell at 3 A/cm2
    ax = fig.add_subplot(gs[0, 0])
    s = curves_ind[(curves_ind["technique"] == 3) & (curves_ind["cycle"] == 2)]
    u = s[s["use"]]
    x = s[~s["use"]]
    ax.plot(x["time_h"] / 1000, x["V_3"], "o", ms=1.8, mfc="none", mew=0.5, color="0.55", label="masked")
    ax.plot(u["time_h"] / 1000, u["V_3"], "o", ms=1.6, mew=0, color=style.COLORS["blue"], label="used")
    ev = events.assign(time_h=events["time_h"] / 1000)
    ax.axvspan(transition[0] / 1000, transition[1] / 1000, color="0.88", lw=0, zorder=0)  # as in d
    for a, b in ANALYTICAL_WINDOWS:
        ax.axvspan(a / 1000, b / 1000, color="0.88", lw=0, zorder=0)
    ax.axvline(REGIME_CHANGE_H / 1000, color="0.3", ls="--", lw=0.6, zorder=1)
    for t, kind in zip(ev["time_h"], ev["kind"]):  # unplanned: long thick black tick; planned: short thin grey tick
        unplanned = kind == "unplanned"
        ax.plot([t, t], [0.94 if unplanned else 0.975, 1.0], transform=ax.get_xaxis_transform(),
                lw=0.9 if unplanned else 0.6, color="k" if unplanned else "0.45", clip_on=False, zorder=3)
    lo, hi = np.nanpercentile(u["V_3"], [0.5, 99.5])
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.25 * (hi - lo))
    ax.yaxis.set_major_locator(MultipleLocator(0.04))  # 2 decimals, like the other panels
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel(r"Time (10$^3$ h)")
    ax.set_ylabel(r"Cell voltage at 3 A cm$^{-2}$ (V)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.94), handletextpad=0.2, borderaxespad=0.2)  # under the event ticks
    style.panel_label(ax, "a")

    # (b) one loop segmented
    ax = fig.add_subplot(gs[0, 1])
    d = loop_rows.sort_values("time_h")
    t0 = d["time_h"].min()
    blocks = list(d.groupby((d["technique"] != d["technique"].shift()).cumsum()))
    span = d["time_h"].max() - t0
    for i, (_, g) in enumerate(blocks):
        tech = int(g["technique"].iloc[0])
        a, b = g["time_h"].min() - t0, g["time_h"].max() - t0
        ax.axvspan(a, b, color=BLOCK_COLORS.get(tech, "0.95"), lw=0, zorder=0)
        # wide blocks: name across the top; narrow blocks (the curves): name written vertically
        block_name = BLOCK_NAMES.get(tech, str(tech))
        if (b - a) / span > 0.25:
            ax.text((a + b) / 2, 0.98, block_name, transform=ax.get_xaxis_transform(), ha="center", va="top")
        else:
            # centred at 1/3 of the height: below the curves (1.4-2 V) and between the 0.5 V and 1.0 V ticks,
            # so the label in the last, narrow block does not touch the inward ticks of the right axis
            ax.text((a + b) / 2, 0.333, block_name, transform=ax.get_xaxis_transform(), ha="center", va="center",
                    rotation=90)
    # one thin line per block (dots made the start-stop cycles look like noise)
    step = max(1, len(d) // 40000)
    for _, g in blocks:
        g = g.iloc[::step]
        ax.plot(g["time_h"] - t0, g["voltage_V"], "-", lw=0.3, color="k")
    ax.set_xlim(0, span)  # the loop fills the frame: the first and last blocks end at the axes
    ax.set_ylim(-0.05, 2.35)
    ax.set_xlabel(f"Time in loop {loop_id} (h)")
    ax.set_ylabel("Cell voltage (V)")
    style.panel_label(ax, "b")

    # (c) one polarisation curve with its fit
    ax = fig.add_subplot(gs[1, 0])
    c = one_curve.sort_values("j_set")
    j = c["j_set"].to_numpy()
    v = c["voltage_V"].to_numpy()
    r = c["hfr_ohm_cm2"].to_numpy()
    jj = np.logspace(np.log10(j.min()), np.log10(j.max()), 200)
    tafel = one_fit["tafel_intercept_V"] + one_fit["tafel_mV_dec"] / 1000 * np.log10(jj)
    r_i = np.interp(jj, j, r)
    ax.plot(j, v, "o", ms=2.4, mfc="none", mew=0.6, color=style.COLORS["blue"], label="measured")
    ax.plot(j, v - r * j, "s", ms=2.0, mfc="none", mew=0.6, color=style.COLORS["orange"], label="iR-free")
    ax.plot(jj, tafel, "--", lw=0.8, color=style.COLORS["orange"], label="Tafel fit")
    ax.plot(jj, tafel + r_i * jj, "-", lw=0.8, color=style.COLORS["blue"], label=r"Tafel + HFR·$\mathit{j}$")
    # log current axis: the Tafel range (0.01-0.1 A/cm2) is visible and the Tafel line is straight
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Current density (A cm$^{-2}$)")
    ax.set_ylabel("Cell voltage (V)")
    ax.set_ylim(1.20, ax.get_ylim()[1])  # room for the legend under the curves
    # borderaxespad 0.6 (4.8 pt) clears the 3.5 pt inward ticks of the right axis
    # two short rows under the curves (the lowest point is about 1.43 V at 0.01 A/cm2)
    ax.legend(loc="lower right", ncol=2, handlelength=1.3, handletextpad=0.4, columnspacing=0.7, borderaxespad=0.6)
    # x = 0.05 (about 2 mm): clear of the 3.5 pt inward ticks of the left axis
    ax.text(0.05, 0.97, rf"$\mathit{{b}}$ = {one_fit['tafel_mV_dec']:.0f} mV dec$^{{-1}}$" + "\n"
                        + _sci(r"$\mathit{j}_0$", one_fit['j0_A_cm2']) + r" A cm$^{-2}$" + "\n"
                        + rf"$\mathit{{E}}_\mathrm{{rev}}$ = {one_fit['e_rev_V']:.2f} V", transform=ax.transAxes, va="top")
    style.panel_label(ax, "c")

    # (d) health indicator: j at 2 V, reversible vs irreversible
    ax = fig.add_subplot(gs[1, 1])
    h = holds[holds["use"]]
    ax.plot(h["time_h"] / 1000, h["j_80"], ".", ms=0.8, mew=0, color="0.7", label="all holds")
    # loops of the break-in (first 150 h) and of the transition are not fitted: open grey markers
    t_s = envelope["time_start_h"]
    out = (t_s < BREAK_IN_H) | ((t_s >= transition[0]) & (t_s < transition[1]))
    e_in, e_out = envelope[~out], envelope[out]
    ax.plot(e_in["time_start_h"] / 1000, e_in["start"], "o", ms=1.6, mew=0,
            color=style.COLORS["blue"], label="loop start")
    ax.plot(e_in["time_end_h"] / 1000, e_in["end"], "^", ms=1.8, mew=0,
            color=style.COLORS["orange"], label="loop end")
    ax.plot(np.r_[e_out["time_start_h"], e_out["time_end_h"]] / 1000, np.r_[e_out["start"], e_out["end"]],
            "o", ms=1.8, mfc="none", mew=0.4, color="0.45", label="not fitted")
    for i, (tl, yl) in enumerate(trend_lines):
        ax.plot(np.asarray(tl) / 1000, yl, "-", lw=0.9, color="k", label="trend" if i == 0 else None)
    ax.set_xlabel(r"Time (10$^3$ h)")
    ax.set_ylabel(r"$\mathit{j}$ at 2 V and $\mathit{T}_\mathrm{ref}$ (A cm$^{-2}$)")
    # legend in the empty upper right corner; the transition band and the dashed line stop just under it
    leg = ax.legend(loc="upper right", markerscale=2, handlelength=1.4, handletextpad=0.4, borderaxespad=0.6)
    leg.legend_handles[0].set_markersize(3.0)  # the tiny "all holds" dot, made visible in the legend
    fig.canvas.draw()
    top = ax.transAxes.inverted().transform(leg.get_window_extent())[0, 1] - 0.02  # legend bottom, axes fraction
    ax.axvspan(transition[0] / 1000, transition[1] / 1000, ymax=top, color="0.88", lw=0, zorder=0)
    ax.axvline(REGIME_CHANGE_H / 1000, ymax=top, color="0.3", ls="--", lw=0.6)
    style.panel_label(ax, "d")

    paths = style.save(fig, name)
    return fig, paths


# forecast figure -----------------------------------------------------------------------------------------
# one look per model, readable in black and white (marker + line style), colour as a second cue
MODEL_LOOK = {
    "persistence": dict(marker="o", ls=":", color="0.35", mfc="none"),
    "linear": dict(marker="s", ls="-", color=style.COLORS["blue"], mfc="none"),
    "linear (last 2,000 h)": dict(marker="s", ls="--", color=style.COLORS["sky"], mfc=None),
    "Kalman (linear state)": dict(marker="^", ls="-", color=style.COLORS["orange"], mfc=None),
    "Gaussian process": dict(marker="D", ls="--", color=style.COLORS["green"], mfc="none"),
    "particle filter (linear)": dict(marker="v", ls="-.", color=style.COLORS["purple"], mfc=None),
    "particle filter (exponential)": dict(marker="v", ls="-.", color=style.COLORS["purple"], mfc="none"),
    "particle filter (logarithmic)": dict(marker="<", ls="-.", color=style.COLORS["purple"], mfc="none"),
    "quantile boosting": dict(marker="X", ls="-", color=style.COLORS["red"], mfc=None),
}


BAND_BLUE = "#cfe5f4"  # opaque light blue of the 90 % bands (EPS has no transparency)


def _look(name, ms=2.6):
    lk = dict(MODEL_LOOK.get(name, dict(marker="o", ls="-", color="k", mfc=None)))
    mfc = lk.pop("mfc")
    return dict(lk, ms=ms, mew=0.6, lw=0.8, **({"mfc": mfc} if mfc else {}))


def figure_forecast(series: pd.DataFrame, fan: pd.DataFrame, scores: pd.DataFrame, coverage: pd.DataFrame,
                    rul: pd.DataFrame, models: list, thresholds=(25.0, 50.0, 75.0), rul_threshold: float = 75.0,
                    rul_models: tuple = ("linear", "Kalman (linear state)"), transition: tuple = (13608.0, 15136.0),
                    ylim_top: float = 130.0, name: str = "db1_forecast", folder=FIGURES, strict: bool = True):
    """Figure (117 mm wide): forecasts on DB1 and what they mean for a maintenance date.

    a forecasts of one model from a few origins (fan: origin_h, time_h, q05, q50, q95) over the observed series;
    b predicted date of reaching `rul_threshold`, against the date of the forecast: median and 90 % band of
    rul_models[0], median of rul_models[1] (markers at the top edge: predicted later than the axis, or never);
    c error vs horizon (score() output); d interval coverage (coverage_curve() output).
    series: health_series output. rul: rul_table output.
    """
    style.apply(strict=strict)
    H = 122.0
    fig = style.figure("full", H)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0), hspace=0.40, wspace=0.40,
                          left=0.095, right=0.985, top=1 - 4.5 / H, bottom=25.0 / H)

    # (a) forecasts from several origins
    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(transition[0] / 1000, transition[1] / 1000, color="0.88", lw=0, zorder=0)
    ax.axvline(REGIME_CHANGE_H / 1000, color="0.3", ls="--", lw=0.6, zorder=1)
    ax.plot(series["time_h"] / 1000, series["dv_mV"], "o", ms=1.2, mew=0, color="0.45", zorder=2)
    for t0, g in fan.groupby("origin_h"):
        x = g["time_h"] / 1000
        # opaque light blue (EPS has no transparency); the fans of the chosen origins do not overlap
        ax.fill_between(x, g["q05"], g["q95"], color=BAND_BLUE, lw=0, zorder=1)
        ax.plot(x, g["q50"], "-", lw=0.9, color=style.COLORS["blue"], zorder=3)
        ax.plot([t0 / 1000], [g["q50"].iloc[0]], "|", ms=5, mew=0.9, color="k", zorder=4)
    for thr in thresholds:
        ax.axhline(thr, color="0.25", ls=(0, (1, 2)), lw=0.6, zorder=1)
        # labels under the lines at the right end, clear of the indicator
        ax.text(0.985, thr - 1.5, f"+{thr:.0f} mV", transform=ax.get_yaxis_transform(), ha="right", va="top")
    ax.set_xlim(0, np.ceil(series["time_h"].max() / 1000))
    ax.set_ylim(-10, ylim_top)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel(r"Time (10$^3$ h)")
    ax.set_ylabel(r"$\Delta\mathit{V}$ at 3 A cm$^{-2}$ (mV)")
    style.panel_label(ax, "a")

    # (b) predicted date of reaching the threshold, against the date of the forecast
    ax = fig.add_subplot(gs[0, 1])
    r = rul[rul["threshold_mV"] == rul_threshold].drop_duplicates(["model", "origin_h"]).sort_values("origin_h")
    eol = float(r["true_eol_h"].iloc[0]) / 1000
    top = 20.0
    g = r[r["model"] == rul_models[0]]
    t0 = g["origin_h"].to_numpy() / 1000
    lo, mid, hi = (np.minimum(t0 + g[c].to_numpy(float) / 1000, top)
                   for c in ("pred_rul_early_h", "pred_rul_h", "pred_rul_late_h"))
    ax.fill_between(t0, lo, hi, color=BAND_BLUE, lw=0, zorder=1)
    ax.plot(t0, mid, **dict(_look(rul_models[0], ms=2.2), mfc="white"), zorder=4)
    k = r[r["model"] == rul_models[1]]
    tk = k["origin_h"].to_numpy() / 1000
    yk = tk + k["pred_rul_h"].to_numpy(float) / 1000
    late = ~(yk < top)
    lk = dict(_look(rul_models[1], ms=2.6), ls="none")
    ax.plot(tk[~late], yk[~late], **lk, zorder=3)
    ax.plot(tk[late], np.full(late.sum(), top - 0.55), **dict(lk, mfc="white"), zorder=3)
    ax.axhline(eol, color="k", lw=0.8, zorder=2)
    ax.text(np.ceil(eol) - 0.05, eol + 1.0, f"+{rul_threshold:.0f} mV reached", ha="right", va="bottom")
    ax.plot([0, eol], [0, eol], color="0.35", ls=(0, (4, 2)), lw=0.7, zorder=2)
    ax.text(8.3, 6.6, "date of the\nforecast", ha="left", va="center", linespacing=1.05)
    ax.set_xlim(0, np.ceil(eol) + 0.2)
    ax.set_ylim(2, top)
    ax.xaxis.set_major_locator(MultipleLocator(4))
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.set_xlabel(r"Date of the forecast (10$^3$ h)")
    ax.set_ylabel(r"Predicted date (10$^3$ h)")
    style.panel_label(ax, "b")

    # (c) error vs horizon
    ax = fig.add_subplot(gs[1, 0])
    for m in models:
        g = scores[scores["model"] == m].sort_values("horizon_h")
        ax.plot(g["horizon_h"], g["mae_mV"], label=m, **_look(m))
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 500, 2000])  # 1,000 and 2,000 would touch
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Forecast horizon (h)")
    ax.set_ylabel("Mean absolute error (mV)")
    ax.set_ylim(0, None)
    ax.yaxis.set_major_locator(MultipleLocator(4))
    style.panel_label(ax, "c")
    handles, labels = ax.get_legend_handles_labels()

    # (d) interval coverage
    ax = fig.add_subplot(gs[1, 1])
    ax.plot([40, 100], [40, 100], "-", lw=0.6, color="0.6", zorder=0)
    for m in models:
        g = coverage[coverage["model"] == m].sort_values("nominal")
        ax.plot(g["nominal"] * 100, g["observed"] * 100, **_look(m))
    ax.set_xlim(45, 95)
    ax.set_ylim(0, 100)
    ax.set_xticks([50, 80, 90])
    ax.set_xlabel("Nominal interval (%)")
    ax.set_ylabel("Observed coverage (%)")
    style.panel_label(ax, "d")
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.54, 0.0), handlelength=2.2,
               handletextpad=0.4, columnspacing=1.0, labelspacing=0.35, frameon=False)
    paths = style.save(fig, name, folder=folder)
    return fig, paths


def _unseen_forecast(ax, u: dict):
    """Panels c and d of figure_unseen_cells: an unseen cell's rise and forecasts from one origin; returns the handles of their key.

    u: series (time_h, dv_mV), origin_h, own_fan and db1_fan (time_h, q05, q50, q95: Kalman fitted on the cell's
    past / Kalman with DB1's noise variances), gbm (time_h, q50: boosting trained on DB1 only), labels (dict
    with keys own, db1, gbm for the legend); optional title, xlabel, ylabel, xmax, xstep. Filled points were
    seen by the models, open points were not.
    """
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    ser, t0 = u["series"], u["origin_h"]
    seen = ser["time_h"] <= t0
    grey = "0.35"
    ax.plot(ser.loc[~seen, "time_h"], ser.loc[~seen, "dv_mV"], "o", ms=2.2, mew=0.6, mfc="white", color=grey, zorder=4)
    ax.plot(ser.loc[seen, "time_h"], ser.loc[seen, "dv_mV"], "o", ms=2.2, mew=0, color=grey, zorder=4)
    own, db1 = u["own_fan"], u["db1_fan"]
    blue, orange = style.COLORS["blue"], style.COLORS["orange"]
    ax.fill_between(own["time_h"], own["q05"], own["q95"], color=BAND_BLUE, lw=0, zorder=1)
    ax.plot(own["time_h"], own["q50"], "-", lw=0.9, color=blue, zorder=3)
    ax.plot(db1["time_h"], db1["q50"], "--", lw=0.9, color=orange, zorder=3)
    for q in ("q05", "q95"):
        ax.plot(db1["time_h"], db1[q], ":", lw=0.7, color=orange, zorder=3)
    g = u["gbm"]
    ax.plot(g["time_h"], g["q50"], "X", ms=3.2, mew=0.4, color=style.COLORS["red"], zorder=5)
    ax.axvline(t0, color="k", lw=0.6, ls="-", zorder=2)
    ax.text(t0, 0.04, " origin", transform=ax.get_xaxis_transform(), ha="left", va="bottom")
    ax.set_xlim(0, u.get("xmax", 1450))  # the last tick label stays inside the 117 mm width
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))  # 1,000 as in panel b
    ax.xaxis.set_major_locator(MultipleLocator(u.get("xstep", 200)))
    ylo = min(-20.0, float(np.nanmin(ser["dv_mV"])) - 5.0)
    ax.set_ylim(ylo, None)
    ax.set_xlabel(u["xlabel"])
    ax.set_ylabel(u.get("ylabel", r"$\Delta\mathit{V}$ at 3 A cm$^{-2}$ (mV)"))
    ax.set_title(u["title"], loc="left", pad=3)
    handles = [
        (Line2D([], [], ls="none", marker="o", ms=2.2, mew=0, color=grey),
         Line2D([], [], ls="none", marker="o", ms=2.2, mew=0.6, mfc="white", color=grey)),
        (Line2D([], [], color=blue, lw=0.9), Patch(color=BAND_BLUE, lw=0)),
        (Line2D([], [], color=orange, ls="--", lw=0.9), Line2D([], [], color=orange, ls=":", lw=0.7)),
        Line2D([], [], ls="none", marker="X", ms=3.2, mew=0.4, color=style.COLORS["red"]),
    ]
    labels = ["observed (filled: before the origin)", u["labels"]["own"] + " (median, 90 %)",
              u["labels"]["db1"] + " (median, 90 %)", u["labels"]["gbm"] + " (median)"]
    return handles, labels, {tuple: HandlerTuple(ndivide=None, pad=0.3)}


DETECTOR_LOOK = {
    "z-score (residuals)": dict(marker="o", ls="-", color=style.COLORS["blue"], mfc=None),
    "PCA T2/SPE (residuals)": dict(marker="s", ls="--", color=style.COLORS["green"], mfc="none"),
    "Isolation Forest (residuals)": dict(marker="D", ls="-.", color=style.COLORS["purple"], mfc="none"),
    "data-gap check": dict(marker="^", ls=":", color=style.COLORS["orange"], mfc=None),
    "z-score (residuals) + data-gap check": dict(marker="v", ls="-", color="k", mfc=None),
    "PCA T2/SPE (raw channels)": dict(marker="X", ls="-", color=style.COLORS["red"], mfc=None),
    "z-score (raw channels)": dict(marker="P", ls="--", color=style.COLORS["red"], mfc="none"),
    "Isolation Forest (raw channels)": dict(marker="d", ls="-.", color=style.COLORS["red"], mfc="none"),
}

LEGEND_NAME = {"PCA T2/SPE (residuals)": r"PCA $\mathit{T}^2$/SPE (residuals)",
               "PCA T2/SPE (raw channels)": r"PCA $\mathit{T}^2$/SPE (raw channels)",
               "z-score (residuals) + data-gap check": "z-score + data-gap check"}


def _dlook(name, ms=2.6):
    lk = dict(DETECTOR_LOOK.get(name, dict(marker="o", ls="-", color="k", mfc=None)))
    mfc = lk.pop("mfc")
    return dict(lk, ms=ms, mew=0.6, lw=0.8, **({"mfc": mfc} if mfc else {}))


def figure_detection(timeline: pd.DataFrame, events: pd.DataFrame, sweep: pd.DataFrame, age: pd.DataFrame,
                     sweep_detectors: list, age_detectors: list, score_label: str = "z-score / threshold",
                     name: str = "db1_detection", folder=FIGURES, strict: bool = True):
    """Figure (117 mm wide): fault detection on DB1 (a score timeline, b detections vs false alarms, c age).

    timeline: time_h, ratio (score / threshold of one detector, alarm when > 1), in_window (row inside an event
    window), gap_alarm (the data-gap check fires on that row). events: typed events with win_a, win_b, unplanned.
    sweep: detector, q, detection_rate, false_alarms_per_1000h (one mode). age: detector, mode, mid_h,
    normal_rows_flagged. The unseen cells are in figure_unseen_cells.
    """
    from matplotlib.lines import Line2D

    style.apply(strict=strict)
    fig = style.figure("full", 130)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0), hspace=0.42, wspace=0.36,
                          left=0.10, right=0.985, top=0.89, bottom=0.25)

    # (a) score timeline of one detector, with the documented events
    ax = fig.add_subplot(gs[0, :])
    for _, e in events.iterrows():
        if e["win_b"] - e["win_a"] > 150:  # long windows drawn as bands (heater failures, characterisations)
            ax.axvspan(e["win_a"] / 1000, e["win_b"] / 1000, color="0.88", lw=0, zorder=0)
    r = timeline.sort_values("time_h")
    lo = 10 ** (np.floor(np.log10(max(np.nanmin(r["ratio"]), 1e-4)) * 2) / 2)  # half-decade floor, nothing clipped
    y = np.clip(r["ratio"].to_numpy(float), lo, None)
    w = r["in_window"].to_numpy(bool)
    x = r["time_h"].to_numpy(float) / 1000
    ax.plot(x[~w], y[~w], "o", ms=1.0, mew=0, color="0.65", zorder=2, label="normal operation")
    ax.plot(x[w], y[w], "o", ms=1.5, mew=0, color="k", zorder=3, label="inside an event window")
    ax.axhline(1.0, color=style.COLORS["blue"], lw=0.8, zorder=4, label="alarm threshold")
    ax.set_yscale("log")
    ymax = 10 ** np.ceil(np.log10(max(np.nanmax(y), 10)))
    ax.set_ylim(lo, ymax * 20)
    ax.set_yticks([v for v in 10.0 ** np.arange(-4, 5) if lo <= v <= ymax])  # no ticks in the marker strip
    top = ymax * 6
    g = r["gap_alarm"].to_numpy(bool)  # strip above the scores, under the event markers
    ax.plot(x[g], np.full(g.sum(), ymax * 1.9), "|", ms=4, mew=0.8, color=style.COLORS["orange"], zorder=4,
            label="data-gap alarm")
    for unpl, lab in ((True, "unplanned event"), (False, "planned event")):
        e = events[events["unplanned"] == unpl]
        ax.plot(e["time_h"] / 1000, np.full(len(e), top), "v", ms=3.2, mew=0.6, color="k",
                mfc="k" if unpl else "white", zorder=5, label=lab)
    ax.set_xlim(0, np.ceil(r["time_h"].max() / 1000))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel(r"Time (10$^3$ h)")
    ax.set_ylabel(score_label)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    leg = ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0.0, 1.01), handlelength=1.2, handletextpad=0.3,
                    columnspacing=1.2, borderaxespad=0.0)
    for h in leg.legend_handles[:2]:
        h.set_markersize(3.0)
    style.panel_label(ax, "a")

    # (b) detection rate vs false alarms, threshold swept
    ax = fig.add_subplot(gs[1, 0])
    for dname in sweep_detectors:
        g = sweep[sweep["detector"] == dname].sort_values("q")
        ax.plot(g["false_alarms_per_1000h"], 100 * g["detection_rate"], label=LEGEND_NAME.get(dname, dname),
                **_dlook(dname))
    ax.set_xlabel("False-alarm episodes per 1,000 h")
    ax.set_ylabel("Unplanned events detected (%)")
    xmax = sweep.loc[sweep["detector"].isin(sweep_detectors), "false_alarms_per_1000h"].max()
    ax.set_xlim(0, np.ceil(xmax / 5) * 5 + 1)
    ax.set_ylim(0, 105)
    style.panel_label(ax, "b")

    # (c) false alarms vs cell age, frozen vs recalibrated
    ax = fig.add_subplot(gs[1, 1])
    for dname in age_detectors:
        for mode, ls, mfc in (("frozen", "-", None), ("rebaselined", "--", "white")):
            g = age[(age["detector"] == dname) & (age["mode"] == mode)].sort_values("mid_h")
            lk = _dlook(dname)
            lk.update(ls=ls, **({"mfc": mfc} if mfc else {}))
            ax.plot(g["mid_h"] / 1000, 100 * g["normal_rows_flagged"], **lk)
    ax.set_xlabel(r"Cell age (10$^3$ h)")
    ax.set_ylabel("Normal holds flagged (%)")
    ax.set_ylim(-4, 105)
    ax.set_xlim(0, np.ceil(age["mid_h"].max() / 1000 + 1))
    style.panel_label(ax, "c")

    # shared key: detectors (b, c), then the two modes (c)
    handles, labels = fig.axes[1].get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", ls="-", marker="o", ms=2.6, lw=0.8),
                Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=2.6, mew=0.6, lw=0.8)]
    labels += ["frozen (fitted at 150\u20132,300 h)", "recalibrated every 1,000 h"]
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.0), handlelength=2.2,
               handletextpad=0.4, columnspacing=2.0, frameon=False)
    paths = style.save(fig, name, folder=folder)
    return fig, paths


EVENT_LOOK = {"unplanned": ("v", "k", "test interruption"), "undocumented": ("v", "white", "undocumented step"),
              "characterisation": ("D", "k", "characterisation"), "logging pause": ("D", "white", "logging pause")}


def _unseen_scores(ax, u: dict, ylim: tuple):
    """Panels a and b of figure_unseen_cells: score / threshold of the frozen DB1 detector and of the recalibrated one.

    u: frozen and recal (time_h, ratio, event_id), events (time_h, kind: a key of EVENT_LOOK), calib_h, title, xlabel,
    xmax, xstep, ms (marker size); mark_margins: write the highest recalibrated ratio inside the window of each
    test interruption next to its point (event_id of the scores = event_id of the events).
    """
    ax.axvspan(0, u["calib_h"], color="0.88", lw=0, zorder=0)
    fr, rc = u["frozen"].sort_values("time_h"), u["recal"].sort_values("time_h")
    lo, ymax = ylim
    ms = u.get("ms", 2.0)
    ax.plot(fr["time_h"], np.clip(fr["ratio"], lo, None), "o", ms=ms, mew=0.5, mfc="white", color="0.4", zorder=3)
    ax.plot(rc["time_h"], np.clip(rc["ratio"], lo, None), "s", ms=ms * 0.9, mew=0, color="k", zorder=4)
    ax.axhline(1.0, color=style.COLORS["blue"], lw=0.8, zorder=2)  # same threshold line as in B4a
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.6, ymax * 8)  # scores at or below the floor are drawn on it, clear of the axis line
    ax.set_yticks([v for v in 10.0 ** np.arange(-3, 5) if lo <= v <= ymax])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ev = u["events"]
    for kind, (mk, mfc, _) in EVENT_LOOK.items():
        e = ev[ev["kind"] == kind]
        if len(e):  # pauses a row lower: some fall within a day of a stop
            ax.plot(e["time_h"], np.full(len(e), ymax * (1.25 if kind == "logging pause" else 3.0)), mk,
                    ms=3.2 if mk == "v" else 2.6, mew=0.6, color="k", mfc=mfc, zorder=5)
    if u.get("mark_margins"):
        for _, e in ev[ev["kind"] == "unplanned"].iterrows():
            w = rc[rc["event_id"] == e["event_id"]]
            top = w.loc[w["ratio"].idxmax()]
            ax.annotate(f"{top['ratio']:.2f}", (top["time_h"], top["ratio"]), xytext=(top["time_h"], lo * 3.0),
                        ha="center", va="center", zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color="k", shrinkA=1, shrinkB=2))
    ax.set_xlim(0, u["xmax"])  # the last tick label stays inside the 117 mm width
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_major_locator(MultipleLocator(u["xstep"]))
    ax.set_xlabel(u["xlabel"])
    ax.set_title(u["title"], loc="left", pad=3)


def _scores_ylim(us: list) -> tuple:
    """Log limits that hold every score of the given panels (shared by a and b)."""
    vals = np.concatenate([np.r_[u["frozen"]["ratio"].to_numpy(float), u["recal"]["ratio"].to_numpy(float)] for u in us])
    lo = 10 ** np.floor(np.log10(max(np.nanmin(vals), 1e-3)))
    ymax = 10 ** np.ceil(np.log10(max(np.nanmax(vals), 10)))
    return lo, ymax


def figure_unseen_cells(scores: list, forecasts: list, name: str = "unseen_cells", folder=FIGURES, strict: bool = True):
    """Figure (117 mm wide): the DB1 detector (a, b) and forecasts (c, d) on two cells they never saw.

    scores: [DB7, DB2] dictionaries of _unseen_scores. forecasts: [DB7, DB2] dictionaries of _unseen_forecast.
    Each row has one key, above its panels.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    style.apply(strict=strict)
    H = 123.0
    fig = style.figure("full", H)
    lefts, w = (0.105, 0.60), 0.385
    # row 1: detector
    yl = _scores_ylim(scores)
    axes = []
    for k, u in enumerate(scores):
        ax = fig.add_axes([lefts[k], 70.5 / H, w, 34.0 / H])
        _unseen_scores(ax, u, yl)
        axes.append(ax)
    axes[0].set_ylabel("z-score / threshold")
    lab = scores[0]["labels"]
    hh = [Line2D([], [], ls="none", marker="o", ms=2.2, mew=0.5, mfc="white", color="0.4"),
          Line2D([], [], ls="none", marker="s", ms=2.0, mew=0, color="k"), Patch(color="0.88", lw=0)]
    ll = [lab["frozen"], lab["recal"], lab["band"]]
    for mk, mfc, text in EVENT_LOOK.values():
        hh.append(Line2D([], [], ls="none", marker=mk, ms=3.2 if mk == "v" else 2.6, mew=0.6, color="k", mfc=mfc))
        ll.append(text)
    fig.legend(hh, ll, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), handlelength=1.2, handletextpad=0.3,
               columnspacing=1.0, labelspacing=0.35, borderaxespad=0.0, frameon=False)
    # row 2: forecasts
    for k, u in enumerate(forecasts):
        ax = fig.add_axes([lefts[k], 10.5 / H, w, 37.0 / H])
        key = _unseen_forecast(ax, u)
        axes.append(ax)
    fig.legend(key[0], key[1], handler_map=key[2], loc="lower center", ncol=2, bbox_to_anchor=(0.53, 50.0 / H),
               handlelength=2.2, handletextpad=0.4, columnspacing=1.2, labelspacing=0.35, borderaxespad=0.0,
               frameon=False)
    for ax, letter in zip(axes, "abcd"):
        style.panel_label(ax, letter, y=1.05)
    paths = style.save(fig, name, folder=folder)
    return fig, paths
