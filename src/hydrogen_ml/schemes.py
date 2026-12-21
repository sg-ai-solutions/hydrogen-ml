"""Shared drawing helpers for the schematic figures (discovery loop, model families, mechanism-signal map).

Drawn in matplotlib with the common style (one font, 8 pt, vector EPS), so they match the data figures.
Coordinates of the box schematics are in mm on the printed page.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import style

ALARM = style.COLORS["red"]  # reserved for the places where error enters (leakage, label noise)
ALARM_TEXT = "#A84300"  # darker shade of ALARM for text: 4.5:1 contrast on white
BOX_FILL = "0.93"


def canvas(width_mm: float, height_mm: float):
    fig = style.figure(width_mm, height_mm)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_axis_off()
    return fig, ax


def box(ax, x, y, w, h, title, body, fill=BOX_FILL, ec="k", ls="-", lw=0.8, title_color="k"):
    """Rounded box centred on (x, y), bold title over plain body lines."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fill, ec=ec, ls=ls, lw=lw, zorder=2))
    ax.text(x, y + h / 2 - 2.2, title, ha="center", va="top", fontweight="bold", color=title_color, zorder=3)
    ax.text(x, y + h / 2 - 6.2, body, ha="center", va="top", linespacing=1.15, zorder=3)


def arrow(ax, p0, p1, rad=0.0, color="k", lw=1.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=1))


def family_chart(ax, families, band, band_label, xlim, xlabel, ylabel="Physics built in \u2192", mark=None,
                 mark_label=None, right_from=None):
    """Horizontal bars of method families on a log10 data axis, rows going up with the physics built in.

    families: [(label, (lo, hi))] in log10 units, bottom row first. band: (lo, hi) in data units, drawn as a
    grey span labelled band_label above the top row. mark: an optional data value drawn as a short dashed
    mark on the x axis with mark_label, under the bottom row (its bar must end before it). Labels sit above
    their bars, starting at the bar's start, or ending at the bar's end when hi > right_from.
    """
    n = len(families)
    lo_d, hi_d = np.log10(band[0]), np.log10(band[1])
    ax.axvspan(lo_d, hi_d, color="0.88", lw=0, zorder=0)
    ax.text((lo_d + hi_d) / 2, n + 0.05, band_label, ha="center", va="bottom", linespacing=1.1)
    if mark is not None:
        x_m = np.log10(mark)
        ax.plot([x_m, x_m], [-0.5, -0.02], color="0.35", ls=(0, (4, 2)), lw=0.7, zorder=1, clip_on=False)
        ax.text(x_m, 0.02, mark_label, ha="center", va="bottom")
    right_from = xlim[1] - 2.0 if right_from is None else right_from
    for row, (label, (lo, hi)) in enumerate(families):
        ax.add_patch(FancyBboxPatch((lo, row - 0.15), hi - lo, 0.30, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="0.70", ec="k", lw=0.6, mutation_aspect=1 / 3.0, zorder=3))
        right = hi > right_from
        ax.text(hi if right else lo, row + 0.22, label, ha="right" if right else "left", va="bottom", zorder=4)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.5, n + 0.75)
    ticks = range(int(np.ceil(xlim[0])), int(np.floor(xlim[1])) + 1)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([f"$10^{{{k}}}$" for k in ticks])
    ax.set_xlabel(xlabel)
    ax.set_yticks([])
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", which="both", top=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
