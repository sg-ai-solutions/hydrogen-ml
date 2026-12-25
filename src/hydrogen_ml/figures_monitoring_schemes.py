"""Schematic figure for electrolyser and fuel-cell monitoring: which signal and which data method fit a mechanism.

Drawn in matplotlib with the common style (one font, 8 pt, vector EPS), so it matches the data figures.
Every entry is text written here from the cited papers; no data are plotted.
"""

from __future__ import annotations

from pathlib import Path

from . import style
from .paths import FIGURES
from .schemes import canvas

# Mechanism-signal map. Columns: the signal that shows the mechanism. Entries: "K", "O", "M" = kinetic, ohmic or
# mass-transport region of the polarisation curve; "main" = main signal in the cited studies (filled dot);
# "also" = also changes (open dot); "" = not reported there. Rows and entries come from the cited papers:
# feng_2017_proton, suermann_2019_degradation, chatenet_2022_water (Ir); kimmel_2025_investigation,
# stein_2025_ptlcoatings, feng_2017_proton (PTL); becker_2023_impact, feng_2017_proton (cations);
# feng_2017_proton, becker_2023_impact, chatenet_2022_water (PEMWE membrane); marquez_2025_insights,
# kim_2022_cathodic (AWE Ni); borup_2020_developments, ren_2020_degradation (Pt, carbon);
# ren_2020_degradation, zhao_2019_polymer (PEMFC membrane, water management).
MECHANISM_COLUMNS = ["Polarisation\ncurve", "HFR", "EIS arcs\n(Rct, low f)", "Voltage\nor OCV", "Gas, water\nanalysis",
              "CV\n(ECSA)"]
MECHANISM_GROUPS = [
    ("PEM electrolysers", [
        ("Ir catalyst dissolution and\noxidation (partly reversible)", ["K", "", "also", "main", "also", "also"],
         "kinetic term of fitted\ncurves, reversible split"),
        ("Ti PTL passivation", ["O", "main", "", "main", "", ""], "HFR trend, corrected\nfor temperature"),
        ("Cation contamination\n(reversible by acid wash)", ["O, K", "also", "main", "main", "main", ""],
         "water-quality alarm,\nchange point on EIS"),
        ("Membrane thinning,\nchemical attack", ["O", "also", "", "also", "main", ""], "threshold on fluoride\nor H$_2$ in O$_2$"),
    ]),
    ("Alkaline electrolysers", [
        ("Ni electrode oxidation by\nreverse current at shut-down", ["K", "", "main", "main", "also", ""],
         "start-stop count as\ninput, EIS trend"),
    ]),
    ("PEM fuel cells", [
        ("Pt dissolution and\nparticle growth", ["K", "", "also", "main", "", "main"], "performance model\non ECSA"),
        ("Carbon support corrosion", ["M", "", "also", "main", "", ""], "mass-transport term\nof fitted curves"),
        ("Membrane chemical attack\n(open circuit, idling)", ["", "", "", "main", "main", ""],
         "OCV and crossover\ntrend"),
        ("Flooding and drying\n(reversible)", ["O, M", "main", "main", "main", "", ""],
         "fault classifier on\nHFR and EIS"),
    ]),
]


def _lines(ax, x, yc, text, ha="left", pitch=3.0, **kw):
    """Draw text line by line on fixed baselines, centred on yc (mm): even line pitch in every row."""
    lines = text.split("\n")
    for k, line in enumerate(lines):
        ax.text(x, yc + ((len(lines) - 1) / 2 - k) * pitch - 0.95, line, ha=ha, va="baseline", **kw)


def figure_mechanism_signal(name: str = "mechanism_signal_method", folder: Path | str = FIGURES, strict: bool = True,
                            save: bool = True):
    """Figure (117 mm wide): which signal reveals each degradation mechanism, and a data method that fits.
    """
    style.apply(strict=strict)
    W = 116.0
    x_cols = 35.0  # left edge of the signal columns
    cw = 8.0  # signal column width
    x_meth = x_cols + cw * len(MECHANISM_COLUMNS) + 1.5
    head, rh, gh, leg = 17.0, 7.4, 5.0, 6.0
    n_rows = sum(len(rows) for _, rows in MECHANISM_GROUPS)
    H = head + n_rows * rh + len(MECHANISM_GROUPS) * gh + leg + 1.0
    fig, ax = canvas(W, H)
    y = H - 0.5
    # header: rotated signal names, bottom aligned on the header rule
    y_rule = y - head
    ax.text(0.5, y_rule + 1.0, "Mechanism", ha="left", va="bottom", fontweight="bold")
    ax.text(x_meth, y_rule + 1.0, "Data method that fits", ha="left", va="bottom", fontweight="bold")
    for k, col in enumerate(MECHANISM_COLUMNS):
        ax.text(x_cols + (k + 0.5) * cw, y_rule + 1.0, col, rotation=90, ha="center", va="bottom",
                linespacing=1.05)
    ax.plot([0, W], [y_rule, y_rule], color="k", lw=0.8)
    y = y_rule
    for group, rows in MECHANISM_GROUPS:
        ax.text(0.5, y - gh / 2, group, ha="left", va="center", fontweight="bold", fontstyle="italic")
        y -= gh
        for label, cells, method in rows:
            yc = y - rh / 2
            _lines(ax, 0.5, yc, label)
            for k, cell in enumerate(cells):
                xc = x_cols + (k + 0.5) * cw
                if cell == "main":
                    ax.plot(xc, yc, "o", ms=4.2, mfc="k", mec="k", mew=0.6)
                elif cell == "also":
                    ax.plot(xc, yc, "o", ms=4.2, mfc="white", mec="k", mew=0.7)
                elif cell:
                    _lines(ax, xc, yc, cell, ha="center")
            _lines(ax, x_meth, yc, method)
            y -= rh
            ax.plot([0, W], [y, y], color="0.75", lw=0.4)
    ax.plot([0, W], [y, y], color="k", lw=0.8)
    # key
    yk = y - leg / 2 - 0.3
    ax.plot(1.5, yk, "o", ms=4.2, mfc="k", mec="k", mew=0.6)
    ax.text(3.2, yk, "main signal in the cited studies", ha="left", va="center")
    ax.plot(41.5, yk, "o", ms=4.2, mfc="white", mec="k", mew=0.7)
    ax.text(43.2, yk, "also changes", ha="left", va="center")
    ax.text(60.5, yk, "K, O, M: kinetic, ohmic, mass-transport region", ha="left", va="center")
    paths = style.save(fig, name, folder=folder) if save else []
    return fig, paths
