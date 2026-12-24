"""Volcano figure for ammonia decomposition. Style from hydrogen_ml.style.

`figure_volcano_window`: the ammonia-decomposition volcano of Hansgen et al. 2010
(`hansgen_2010_first`) and the DA1 N adsorption energies on one N scale, the DA1 scale (E_N = E(N*) - E(*) -
0.5 E(N2), BEEF-vdW, 1/4 ML). The Hansgen zero-coverage N binding energies Q_N(0) (Table 1, PW91, kcal/mol,
atomic N reference, stronger bond = larger Q) are placed on that scale with the offset of hydrogen_ml.da1_labels
(`n_reference`): E_N = c - Q_N(0) with c fitted on the 8 pure metals present in both (5.312 eV on DA1).

What is data and what is drawn (no invented volcano points):
- exact: the x positions of the Hansgen metals (Table 1 converted with c), the peak position (134 kcal/mol, their
  Fig. 1 caption, converted with c), the window -1.0 to 0.0 eV (the converted peak, -0.50 eV, +/- 0.5 eV,
  our pick: twice the full width of about 0.5 eV that `norskov_2009_computational`, p. 3, gives for methanation;
  rounded to 0.1 eV: da1_bench.OPTIMUM_WINDOW, used by every DA1 analysis), the
  histogram of DA1 lowest-site E_N with moved sites dropped (column E_min_kept of lowest_sites_flags.csv), the
  DA1 pure-metal values of Ru, Co and Fe;
- schematic: the volcano curve. Two straight branches of log(activity) meeting at the peak, drawn only over the
  range of Hansgen's Fig. 1 (Q_N(0) = 100 to 160 kcal/mol). The slopes were chosen by eye to show the asymmetry of
  their Fig. 1 (steeper on the weak-binding side, where NH2 dehydrogenation limits the rate, p. 486); they are not
  digitised values, and the y axis carries no numbers. The Hansgen circles were not digitised: reading
  conversions off a log axis would add a reading error to a model output that the figure does not need.
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, MultipleLocator, NullLocator

from . import style
from .da1_bench import OPTIMUM_WINDOW
from .da1_labels import HANSGEN_PEAK_KCAL, HANSGEN_QN0, KCAL_TO_EV

# Schematic volcano (panel a): slopes of log10(activity) per eV on each side of the peak, chosen by eye to show
# the asymmetry of Hansgen 2010 Fig. 1 (weak-binding side about twice as steep). Not data: no numbers on the axis.
VOLCANO_SLOPE_WEAK = 1.2  # E_N above the peak (weaker N binding, smaller Q_N(0))
VOLCANO_SLOPE_STRONG = 0.5  # E_N below the peak (stronger N binding)
HANSGEN_RANGE_KCAL = (100.0, 160.0)  # x range of Hansgen 2010 Fig. 1, where the curve is drawn

VOLCANO_METALS = ("Ru", "Co", "Ni")  # Hansgen metals marked on the volcano (Rh coincides with Co: not marked)
DA1_MARKED_METALS = ("Fe", "Ru", "Co")  # DA1 pure metals marked above the histogram (Ni12 is missing in DA1)
# Label placement (offset in points from the marker, alignment), checked on the 600 dpi previews.
# Co and Ni sit 0.13 eV apart on the steep branch: their labels go to opposite sides with a leader line.
_LABELS_A = {"Ru": ((0, 3.5), "center", "bottom"), "Co": ((7, 10), "left", "bottom"),
             "Ni": ((-4, -15), "right", "top")}
_LABELS_B = {"Fe": ((0, 3.5), "center", "bottom"), "Ru": ((-4.5, 0), "right", "center"),
             "Co": ((0, 3.5), "center", "bottom"), "Ni": ((0, 3.5), "center", "bottom")}


def to_da1_scale(q_kcal, offset: float):
    """Hansgen Q_N(0) (kcal/mol, larger = stronger) -> DA1 E_N (eV, lower = stronger): E_N = offset - Q_N(0)."""
    return offset - np.asarray(q_kcal, float) * KCAL_TO_EV


def to_hansgen_scale(e_n, offset: float):
    """DA1 E_N (eV) -> Hansgen Q_N(0) (kcal/mol), inverse of `to_da1_scale`."""
    return (offset - np.asarray(e_n, float)) / KCAL_TO_EV


def volcano_schematic(x, peak: float):
    """Schematic log10 activity (peak = 0) at DA1 E_N x: two straight branches (module docstring)."""
    d = np.asarray(x, float) - peak
    return np.where(d >= 0, -VOLCANO_SLOPE_WEAK * d, VOLCANO_SLOPE_STRONG * d)


def window_bins(values, window: tuple = OPTIMUM_WINDOW, bin_width: float = 0.1):
    """Histogram edges aligned on the window edges (each bar is wholly inside or outside the window (lo, hi), whose
    width must be a whole number of bins) and counts."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    lo, hi = window
    n_bins = (hi - lo) / bin_width
    if abs(n_bins - round(n_bins)) > 1e-6:
        raise ValueError(f"window {window} is not a whole number of {bin_width:g} eV bins")
    k0 = int(np.floor((v.min() - lo) / bin_width))
    k1 = int(np.ceil((v.max() - lo) / bin_width))
    if k1 == k0:
        k1 += 1
    edges = lo + bin_width * np.arange(k0, k1 + 1)
    counts, _ = np.histogram(v, bins=edges)
    return edges, counts


def figure_volcano_window(e_n, offset: float, da1_metals: dict, peak_kcal: float = HANSGEN_PEAK_KCAL,
                          qn0: dict | None = None, window: tuple = OPTIMUM_WINDOW, bin_width: float = 0.1,
                          xlim: tuple = (-3.5, 5.75), width="full", height_mm: float = 84.0, strict: bool = True):
    """Panel a: a schematic Hansgen volcano, panel b histogram of DA1 E_N, on the DA1 N scale (module docstring).

    Laid out and checked for the full text width (117 mm, prints about 114 x 80 mm); the 78 mm side width keeps
    the margins but crowds the labels, so check the preview before using it.

    e_n: lowest-site E_N per surface (eV), moved sites dropped (E_min_kept of the N rows); NaN are ignored.
    offset: c of E_N = c - Q_N(0) (eV), from da1_labels.n_reference. da1_metals: DA1 E_N of pure metals,
    {"Ru": ..., "Co": ..., "Fe": ...}. window: grey band (lo, hi) in eV, bounds included in the count, as
    da1_bench.window_pr. The dashed line stays at the exact converted peak. Returns the figure; fig.drawn holds the
    numbers drawn (for tests and checks).
    """
    import matplotlib.pyplot as plt

    style.apply(strict=strict)
    qn0 = HANSGEN_QN0 if qn0 is None else qn0
    peak = float(to_da1_scale(peak_kcal, offset))
    lo, hi = (float(w) for w in window)
    v = np.asarray(e_n, float)
    v = v[np.isfinite(v)]
    edges, counts = window_bins(v, (lo, hi), bin_width)
    inside = (edges[:-1] >= lo - 1e-9) & (edges[1:] <= hi + 1e-9)
    n_in = int(((v >= lo) & (v <= hi)).sum())
    if not (xlim[0] <= v.min() and v.max() <= xlim[1]):
        raise ValueError(f"E_N range {v.min():.2f} to {v.max():.2f} eV is outside xlim {xlim}: no value may be hidden")

    fig = style.figure(width, height_mm)
    w_mm = fig.get_figwidth() / style.MM
    # margins in mm (y label + tick labels on the left, half a tick label on the right), so any width keeps them
    gs = fig.add_gridspec(2, 1, height_ratios=(1.0, 1.35), hspace=0.13, left=10.0 / w_mm, right=1 - 1.8 / w_mm,
                          top=1 - 10.9 / height_mm, bottom=9.7 / height_mm)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1], sharex=ax_a)
    ax_a.set_gid("volcano_panel")
    ax_b.set_gid("histogram_panel")
    band = dict(color="0.88", lw=0, zorder=0)
    dash = dict(color="k", ls=(0, (4, 2)), lw=0.6, zorder=1, gid="peak")
    for ax in (ax_a, ax_b):
        ax.axvspan(lo, hi, gid="window", **band)
    ax_a.axvline(peak, **dash)
    open_m = dict(marker="o", ms=4.2, mfc="white", mec="k", mew=0.7, ls="none", zorder=4)
    filled_m = dict(marker="o", ms=4.2, mfc="k", mec="k", mew=0.7, ls="none", zorder=4)

    # (a) schematic volcano, only over Hansgen's Fig. 1 range
    q0, q1 = HANSGEN_RANGE_KCAL
    xs = np.linspace(to_da1_scale(q1, offset), to_da1_scale(q0, offset), 400)
    xs = np.unique(np.r_[xs, peak])
    ax_a.plot(xs, volcano_schematic(xs, peak), "-", color="k", lw=1.0, zorder=3, gid="volcano")
    pos_a = {}
    for m in VOLCANO_METALS:
        x = float(to_da1_scale(qn0[m], offset))
        y = float(volcano_schematic(x, peak))
        pos_a[m] = x
        ax_a.plot([x], [y], gid=f"hansgen_{m}", **open_m)
        (dx, dy), ha, va = _LABELS_A[m]
        leader = dict(arrowstyle="-", lw=0.5, color="k", shrinkA=0.5, shrinkB=2.6) if m in ("Co", "Ni") else None
        ax_a.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, arrowprops=leader)
    ax_a.set_ylim(-2.05, 0.62)
    ax_a.yaxis.set_major_locator(NullLocator())
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.set_ylabel("Activity (log,\nschematic)")
    ax_a.tick_params(axis="x", which="both", labelbottom=False, top=False)
    ax_a.text(hi + 1.15, 0.47, f"Dashed: optimum,\n{peak_kcal:.0f} kcal mol$^{{-1}}$", ha="left", va="top")
    ax_a.text(0.985, 0.30, "Schematic, after\nHansgen et al. (2010)", transform=ax_a.transAxes, ha="right",
              va="center")
    top = ax_a.secondary_xaxis("top", functions=(lambda e: to_hansgen_scale(e, offset),
                                                 lambda q: to_da1_scale(q, offset)))
    top.xaxis.set_major_locator(FixedLocator([100, 120, 140, 160]))
    top.xaxis.set_minor_locator(FixedLocator(np.arange(100, 161, 10)))
    top.set_xlabel(r"Hansgen $\mathit{Q}_\mathrm{N(0)}$ (kcal mol$^{-1}$)", labelpad=3)
    style.panel_label(ax_a, "a", y=1.0)

    # (b) histogram of DA1 E_N
    colors = np.where(inside, "0.25", "0.62")
    ax_b.bar(edges[:-1], counts, width=bin_width, align="edge", color=colors, lw=0, zorder=2, gid="hist")
    ymax = counts.max()
    y_mark = 1.10 * ymax
    pos_b = {}
    for m in DA1_MARKED_METALS:
        x = float(da1_metals[m])
        pos_b[m] = x
        ax_b.plot([x], [y_mark], gid=f"da1_{m}", **filled_m)
    x_ni = float(to_da1_scale(qn0["Ni"], offset))
    pos_b["Ni"] = x_ni
    ax_b.plot([x_ni], [y_mark], gid="hansgen_Ni_b", **open_m)
    for m, x in pos_b.items():
        (dx, dy), ha, va = _LABELS_B[m]
        ax_b.annotate(m, (x, y_mark), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va)
    ytop = 1.34 * ymax
    ax_b.set_ylim(0, ytop)
    # no tick label in the top 7 % of panel b: the panel letter sits there
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], integer=True).tick_values(0, ytop)
    ax_b.yaxis.set_major_locator(FixedLocator([t for t in ticks if 0 <= t <= 0.93 * ytop]))
    ax_b.axvline(peak, ymax=1.02 * ymax / ytop, **dash)  # stops under the marker row: no line through the labels
    ax_b.set_xlim(*xlim)
    ax_b.xaxis.set_major_locator(MultipleLocator(1.0))
    ax_b.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax_b.set_xlabel(r"N adsorption energy $\mathit{E}_\mathrm{N}$ (eV, alloy-set scale)")
    ax_b.set_ylabel(f"Surfaces per {bin_width:g} eV")
    handles = [Line2D([], [], **filled_m), Line2D([], [], **open_m)]
    leg = ax_b.legend(handles, ["pure metal of the alloy set", "Hansgen et al., converted"], loc="upper right",
                      bbox_to_anchor=(1.0, 0.97), handletextpad=0.3, borderaxespad=0.6, labelspacing=0.35)
    # the count text ends where the longest legend entry ends (clear of the inward ticks of the right axis)
    fig.canvas.draw()
    x_right = max(t.get_window_extent().x1 for t in leg.get_texts())
    x_right = float(ax_b.transAxes.inverted().transform((x_right, 0))[0])
    band_txt = f"Grey band, {lo:.1f} to {hi:.1f} eV:".replace("-", "\u2212")
    ax_b.text(x_right, 0.62, f"{band_txt}\n{n_in:,} of {len(v):,} surfaces (dark bars)", transform=ax_b.transAxes,
              ha="right", va="top")
    style.panel_label(ax_b, "b", y=1.0)

    fig.drawn = {"peak": peak, "window": (lo, hi), "edges": edges, "counts": counts, "in_window": n_in,
              "n": len(v), "volcano_x": pos_a, "marker_x": pos_b}
    return fig
