"""Figures of the electrolyser monitoring analyses (signal to features, detection, forecast). Style from hydrogen_ml.style."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MultipleLocator, NullFormatter

from . import style
from .db1 import ANALYTICAL_WINDOWS, REGIME_CHANGE_H
from .db1_health import BREAK_IN_H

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

    Readable in black and white: open vs filled markers (a), circles vs squares and dashed vs solid fit (c),
    circles vs triangles, open markers for loops not fitted (d).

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
    for t, kind in zip(ev["time_h"], ev["kind"]):
        ax.plot([t, t], [0.955, 1.0], transform=ax.get_xaxis_transform(), lw=0.6,
                color=style.COLORS["red"] if kind == "unplanned" else "0.45", clip_on=False, zorder=3)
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


def _look(name, ms=2.6):
    lk = dict(MODEL_LOOK.get(name, dict(marker="o", ls="-", color="k", mfc=None)))
    mfc = lk.pop("mfc")
    return dict(lk, ms=ms, mew=0.6, lw=0.8, **({"mfc": mfc} if mfc else {}))


def figure_forecast(series: pd.DataFrame, fan: pd.DataFrame, scores: pd.DataFrame, coverage: pd.DataFrame,
                    fan_model: str, models: list, thresholds=(25.0, 50.0, 75.0), transition: tuple = (13608.0, 15136.0),
                    ylim_top: float = 130.0, name: str = "db1_forecast", unseen: dict | None = None,
                    unseen2: dict | None = None):
    """Figure (117 mm wide): panels a-c on DB1; panel d on the unseen cell DB7 when `unseen` is given.

    series: health_series output. fan: forecasts of one model from a few origins on a dense grid
    (origin_h, time_h, q05, q50, q95). scores: score() output. coverage: coverage_curve() output.
    unseen: see _unseen_forecast_panel (DB7 series, fans of the own-past and DB1-noise Kalman filters, DB1-trained boosting).
    unseen2: the same for a second unseen cell (DB2), drawn as panel e beside d.
    """
    style.apply()
    if unseen is None:
        fig = style.figure("full", 118)
        gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0), hspace=0.42, wspace=0.36,
                              left=0.10, right=0.985, top=0.965, bottom=0.215)
    else:
        BOT = 74.0 if unseen2 is None else 80.0  # mm below panels b and c: their key, then d (e) and its key
        H = 92.0 + BOT  # a-c keep their 118 mm layout height
        fig = style.figure("full", H)
        gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0), hspace=0.42, wspace=0.36,
                              left=0.10, right=0.985, top=1 - 4.1 / H, bottom=BOT / H)

    # (a) forecasts from several origins
    ax = fig.add_subplot(gs[0, :])
    ax.axvspan(transition[0] / 1000, transition[1] / 1000, color="0.88", lw=0, zorder=0)
    ax.axvline(REGIME_CHANGE_H / 1000, color="0.3", ls="--", lw=0.6, zorder=1)
    ax.plot(series["time_h"] / 1000, series["dv_mV"], "o", ms=1.4, mew=0, color="0.45", label="observed", zorder=2)
    for i, (t0, g) in enumerate(fan.groupby("origin_h")):
        x = g["time_h"] / 1000
        # opaque light blue (EPS has no transparency); the fans of the chosen origins do not overlap
        ax.fill_between(x, g["q05"], g["q95"], color="#cfe5f4", lw=0, zorder=1,
                        label="90 % interval" if i == 0 else None)
        ax.plot(x, g["q50"], "-", lw=0.9, color=style.COLORS["blue"], zorder=3, label="forecast median" if i == 0 else None)
        ax.plot([t0 / 1000], [g["q50"].iloc[0]], "|", ms=4, mew=0.8, color="k", zorder=4,
                label="forecast origin" if i == 0 else None)
    for thr in thresholds:
        ax.axhline(thr, color="0.25", ls=(0, (1, 2)), lw=0.6, zorder=1)
        # labels at the left end, where the indicator is still far below the lines
        ax.text(0.012, thr, f"+{thr:.0f} mV", transform=ax.get_yaxis_transform(), ha="left", va="bottom")
    ax.set_xlim(0, np.ceil(series["time_h"].max() / 1000))
    ax.set_ylim(-10, ylim_top)
    ax.set_xlabel(r"Time (10$^3$ h)")
    ax.set_ylabel(r"$\Delta\mathit{E}$ at 3 A cm$^{-2}$ (mV)")
    leg = ax.legend(loc="upper left", ncol=2, handlelength=1.4, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.6)
    leg.legend_handles[0].set_markersize(3.0)  # the small "observed" dot, made visible in the legend
    style.panel_label(ax, "a")

    # (b) error vs horizon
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
    style.panel_label(ax, "b")

    # (c) interval coverage
    ax = fig.add_subplot(gs[1, 1])
    ax.plot([0.4, 1.0], [0.4, 1.0], "-", lw=0.6, color="0.6", zorder=0)
    for m in models:
        g = coverage[coverage["model"] == m].sort_values("nominal")
        ax.plot(g["nominal"] * 100, g["observed"] * 100, label=m, **_look(m))
    ax.lines[0].set_data([40, 100], [40, 100])
    ax.set_xlim(45, 95)
    ax.set_ylim(0, 100)
    ax.set_xticks([50, 80, 90])
    ax.set_xlabel("Nominal interval (%)")
    ax.set_ylabel("Observed coverage (%)")
    style.panel_label(ax, "c")

    handles, labels = fig.axes[1].get_legend_handles_labels()
    if unseen is None:
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.54, 0.0), handlelength=2.2,
                   handletextpad=0.4, columnspacing=1.0, frameon=False)
    else:
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.53, (BOT - 9.0) / H),
                   handlelength=2.2, handletextpad=0.4, columnspacing=1.0, frameon=False)
        if unseen2 is None:
            ax = fig.add_axes([0.10, 10.5 / H, 0.885, 30.0 / H])
            h5, l5, hm = _unseen_forecast_panel(ax, unseen)
            ax.legend(h5, l5, handler_map=hm, loc="lower left", ncol=2, bbox_to_anchor=(0.0, 1.01), handlelength=2.2,
                      handletextpad=0.4, columnspacing=1.2, borderaxespad=0.0)
            style.panel_label(ax, "d")
        else:  # d and e side by side, one key above both
            ax = fig.add_axes([0.10, 10.5 / H, 0.375, 30.0 / H])
            h5, l5, hm = _unseen_forecast_panel(ax, unseen)
            style.panel_label(ax, "d", y=1.08)
            ax2 = fig.add_axes([0.61, 10.5 / H, 0.375, 30.0 / H])
            _unseen_forecast_panel(ax2, unseen2, legend=False)
            style.panel_label(ax2, "e", y=1.08)
            fig.legend(h5, l5, handler_map=hm, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 45.5 / H),
                       handlelength=2.2, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.0, frameon=False)
    paths = style.save(fig, name)
    return fig, paths


def _unseen_forecast_panel(ax, u: dict, legend: bool = True):
    """Panel d (and e) of the forecast figure: an unseen cell's rise and forecasts from one origin.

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
    ax.fill_between(own["time_h"], own["q05"], own["q95"], color="#cfe5f4", lw=0, zorder=1)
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
    ax.set_xlabel(u.get("xlabel", "Time on the unseen cell DB7 (h)"))
    ax.set_ylabel(u.get("ylabel", r"$\Delta\mathit{E}$ at 3 A cm$^{-2}$ (mV)"))
    if u.get("title"):
        ax.set_title(u["title"], loc="left", pad=3)
    if not legend:
        return None
    handles = [
        (Line2D([], [], ls="none", marker="o", ms=2.2, mew=0, color=grey),
         Line2D([], [], ls="none", marker="o", ms=2.2, mew=0.6, mfc="white", color=grey)),
        (Patch(color="#cfe5f4", lw=0), Line2D([], [], color=blue, lw=0.9)),
        (Line2D([], [], color=orange, ls=":", lw=0.7), Line2D([], [], color=orange, ls="--", lw=0.9)),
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
                     name: str = "db1_detection", unseen: dict | None = None, unseen2: dict | None = None):
    """Figure (117 mm wide): panels a-c on DB1; panel d (DB1 detector on the unseen cell DB7) when given.

    timeline: time_h, ratio (score / threshold of one detector, alarm when > 1), in_window (row inside an event
    window), gap_alarm (the data-gap check fires on that row). events: typed events with win_a, win_b, unplanned.
    sweep: detector, q, detection_rate, false_alarms_per_1000h (one mode). age: detector, mode, mid_h,
    normal_rows_flagged. unseen: see _unseen_detection_panel. unseen2: a second unseen cell (DB2), drawn as panel e beside d.
    """
    from matplotlib.lines import Line2D

    style.apply()
    if unseen is None:
        fig = style.figure("full", 130)
        gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0), hspace=0.42, wspace=0.36,
                              left=0.10, right=0.985, top=0.89, bottom=0.25)
    else:
        BOT = 74.0 if unseen2 is None else 82.0  # mm below panels b and c: their key, then d (e) and its key
        H = 98.0 + BOT  # a-c keep their 130 mm layout height
        fig = style.figure("full", H)
        gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0), hspace=0.42, wspace=0.36,
                              left=0.10, right=0.985, top=1 - 14.3 / H, bottom=BOT / H)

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

    # (c) false alarms vs cell age, frozen vs re-baselined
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
    labels += ["frozen (fitted at 150-2,300 h)", "re-baselined every 1,000 h"]
    if unseen is None:
        fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.0), handlelength=2.2,
                   handletextpad=0.4, columnspacing=2.0, frameon=False)
    else:
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.54, (BOT - 9.0) / H),
                   handlelength=2.2, handletextpad=0.4, columnspacing=2.0, frameon=False)
        if unseen2 is None:
            ax = fig.add_axes([0.10, 10.5 / H, 0.885, 26.0 / H])
            _unseen_detection_panel(ax, unseen)
            style.panel_label(ax, "d")
        else:  # d and e side by side, same y limits (labels on d only), one key above both
            from matplotlib.lines import Line2D as _L

            yl = unseen_detection_ylim([unseen, unseen2])
            ax = fig.add_axes([0.125, 10.5 / H, 0.41, 26.0 / H])  # y label in line with a
            _unseen_detection_panel(ax, unseen, legend=False, ylim=yl)
            style.panel_label(ax, "d", y=1.08)
            ax2 = fig.add_axes([0.57, 10.5 / H, 0.415, 26.0 / H])
            _unseen_detection_panel(ax2, unseen2, legend=False, ylim=yl)
            ax2.set_ylabel("")
            ax2.tick_params(axis="y", labelleft=False)
            style.panel_label(ax2, "e", y=1.08)
            from matplotlib.patches import Patch as _P

            hh = [_L([], [], ls="none", marker="o", ms=2.0, mew=0.5, mfc="white", color="0.4"),
                  _L([], [], ls="none", marker="s", ms=1.8, mew=0, color="k"), _P(color="0.88", lw=0)]
            ll = [unseen["labels"]["frozen"], unseen["labels"]["recal"], unseen["labels"].get("band", "re-calibration period")]
            for kind, (mk, mfc, lab) in EVENT_LOOK.items():
                if kind == "characterisation":  # DB2's two kinds share the last column
                    hh.append(_L([], [], ls="none"))
                    ll.append("")
                hh.append(_L([], [], ls="none", marker=mk, ms=3.2 if mk == "v" else 2.6, mew=0.6, color="k", mfc=mfc))
                ll.append(lab)
            fig.legend(hh, ll, loc="lower center", ncol=3, bbox_to_anchor=(0.53, 41.5 / H), handlelength=1.2,
                       handletextpad=0.3, columnspacing=1.0, borderaxespad=0.0, frameon=False)
    paths = style.save(fig, name)
    return fig, paths


EVENT_LOOK = {"unplanned": ("v", "k", "test interruption"), "undocumented": ("v", "white", "undocumented step"),
              "characterisation": ("D", "k", "characterisation"), "logging pause": ("D", "white", "logging pause")}


def _unseen_detection_panel(ax, u: dict, legend: bool = True, ylim: tuple | None = None):
    """Panel d (and e) of the detection figure: score / threshold of the frozen DB1 detector and of the re-calibrated one on an
    unseen cell.

    u: frozen and recal (time_h, ratio, event_id), events (time_h, kind: a key of EVENT_LOOK), calib_h, labels
    (frozen, recal); optional title, xlabel, xmax, xstep. ylim: shared limits (then the caller hides labels).
    """
    ax.axvspan(0, u["calib_h"], color="0.88", lw=0, zorder=0)
    if legend:  # a narrow side-by-side panel names the band in the shared key instead
        ax.text(u["calib_h"] / 2, 0.06, "re-calibration\nperiod", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom")
    fr, rc = u["frozen"].sort_values("time_h"), u["recal"].sort_values("time_h")
    if ylim is None:
        ylim = unseen_detection_ylim([u])
    lo, ymax = ylim
    ax.plot(fr["time_h"], np.clip(fr["ratio"], lo, None), "o", ms=u.get("ms", 2.0), mew=0.5, mfc="white", color="0.4",
            zorder=3, label=u["labels"]["frozen"])
    ax.plot(rc["time_h"], np.clip(rc["ratio"], lo, None), "s", ms=u.get("ms", 2.0) * 0.9, mew=0, color="k", zorder=4,
            label=u["labels"]["recal"])
    ax.axhline(1.0, color=style.COLORS["blue"], lw=0.8, zorder=2)  # same threshold line as in a
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.6, ymax * 8)  # scores at or below the floor are drawn on it, clear of the axis line
    ax.set_yticks([v for v in 10.0 ** np.arange(-3, 5) if lo <= v <= ymax])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ev = u["events"]
    for kind, (mk, mfc, lab) in EVENT_LOOK.items():
        e = ev[ev["kind"] == kind]
        if len(e):  # pauses a row lower: some fall within a day of a stop
            ax.plot(e["time_h"], np.full(len(e), ymax * (1.25 if kind == "logging pause" else 3.0)), mk, ms=3.2 if mk == "v" else 2.6, mew=0.6, color="k",
                    mfc=mfc, zorder=5, label=lab)
    ax.set_xlim(0, u.get("xmax", 1450))  # the last tick label stays inside the 117 mm width
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))  # 1,000 as in panel b
    ax.xaxis.set_major_locator(MultipleLocator(u.get("xstep", 200)))
    ax.set_xlabel(u.get("xlabel", "Time on the unseen cell DB7 (h)"))
    ax.set_ylabel("z-score / threshold")
    if u.get("title"):
        ax.set_title(u["title"], loc="left", pad=3)
    if not legend:
        return None
    leg = ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 1.01), handlelength=1.2, handletextpad=0.3,
                    columnspacing=1.6, borderaxespad=0.0)
    return leg


def unseen_detection_ylim(us: list) -> tuple:
    """Log limits that hold every score of the given panels (shared by d and e)."""
    vals = np.concatenate([np.r_[u["frozen"]["ratio"].to_numpy(float), u["recal"]["ratio"].to_numpy(float)] for u in us])
    lo = 10 ** np.floor(np.log10(max(np.nanmin(vals), 1e-3)))
    ymax = 10 ** np.ceil(np.log10(max(np.nanmax(vals), 10)))
    return lo, ymax
