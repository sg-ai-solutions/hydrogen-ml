"""Schematic figures for catalyst discovery: the discovery loop and the model families.

Drawn in matplotlib with the common style (one font, 8 pt, vector EPS), so they match the data figures.
Every box and label is text written here; no data are plotted. Coordinates are in mm on the printed page.
"""

from __future__ import annotations

from pathlib import Path

from . import style
from .paths import FIGURES
from .schemes import ALARM, ALARM_TEXT, family_chart
from .schemes import arrow as _arrow
from .schemes import box as _box
from .schemes import canvas as _canvas


def figure_discovery_loop(name: str = "discovery_loop", folder: Path | str = FIGURES, strict: bool = True,
                          save: bool = True):
    """Figure (117 mm wide): the ML discovery loop for catalysts, and where leakage and label errors enter.

    Four steps in a loop: data, model, candidates, DFT or experiment, back to data. Two dashed boxes in the
    alarm colour mark where error enters: leakage between data and model and label errors between the calculation
    and the data.
    """
    style.apply(strict=strict)
    W, H = 116.0, 84.0  # 116 mm + 2 x 0.5 mm save padding = 117 mm
    fig, ax = _canvas(W, H)
    bw, bh, eh = 40.0, 14.0, 14.5
    xl, xr, ex = 22.5, 93.5, 58.0
    ey_top = H - 1.0 - eh / 2           # leakage box
    yt = ey_top - eh / 2 - 6.0 - bh / 2  # top row
    yb = yt - bh - 14.0                  # bottom row
    ey_bot = 1.0 + eh / 2                # label-noise box
    _box(ax, xl, yt, bw, bh, "Data", "DFT databases,\nexperiments")
    _box(ax, xr, yt, bw, bh, "Model", "features, model ladder,\ngrouped splits")
    _box(ax, xr, yb, bw, bh, "Candidates", "screening,\nactive learning")
    _box(ax, xl, yb, bw, bh, "DFT or experiment", "check the best candidates\n(outside the model)")
    # clockwise loop
    _arrow(ax, (xl + bw / 2, yt), (xr - bw / 2, yt))
    ax.text(ex, yt - 1.2, "train, validate", ha="center", va="top")
    _arrow(ax, (xr, yt - bh / 2), (xr, yb + bh / 2))
    ax.text(xr + 1.5, (yt + yb) / 2, "predict, rank", ha="left", va="center")
    _arrow(ax, (xr - bw / 2, yb), (xl + bw / 2, yb))
    ax.text(ex, yb + 1.2, "choose the best", ha="center", va="bottom")
    _arrow(ax, (xl, yb + bh / 2), (xl, yt - bh / 2))
    ax.text(xl - 1.5, (yt + yb) / 2, "new labels", ha="right", va="center")
    # where error enters (dashed outline in the alarm colour; the dashes and the words carry it without colour)
    dashed = dict(fill="white", ec=ALARM, ls=(0, (3, 2)), title_color=ALARM_TEXT)
    ew = 76.0
    _box(ax, ex, ey_top, ew, eh, "Leakage",
         "near-copies on both sides of the split; inputs that hold\nDFT results of the test system; tuning on the test set",
         **dashed)
    _arrow(ax, (ex, ey_top - eh / 2), (ex, yt + 0.6), color=ALARM, lw=0.8)
    _box(ax, ex, ey_bot, ew, eh, "Label error",
         "functional against experiment, about 0.2 eV; two DFT runs\nof the same data, 0.07 eV; calculations missing not at random",
         **dashed)
    xa = ex - ew / 2 + 4.0
    _arrow(ax, (xa, ey_bot + eh / 2), (xa, yb - bh / 2), color=ALARM, lw=0.8)
    paths = style.save(fig, name, folder=folder) if save else []
    return fig, paths


# Model families: label, training-data range (number of DFT calculations, log10), row from the bottom (more
# physics built in = higher row). The ends of the three upper data-hungry bars are published studies:
# graph networks from about 300 (back_2019_design) to 134 million structures (chanussot_2021_oc20); NequIP from
# about 100 (batzner_2022_e); universal potentials from 188,000 (chen_2022_universal, M3GNet) to about 500 million
# (UMA, yuan_2026_foundation). The other ends and the order are our reading of the reviews (Dunn 2020, Reiser 2022,
# Omranpour 2025).
ADSORPTION_FAMILIES = [
    ("Trees on composition features", (2.0, 5.0)),
    ("Ridge and GPR on descriptors", (1.7, 4.0)),
    ("Graph networks (CGCNN to the OC20 models)", (2.5, 8.1)),
    ("System-specific potentials (NequIP, Allegro)", (2.0, 5.0)),
    ("Universal potentials (M3GNet to UMA)", (5.3, 8.7)),
    ("Scaling relations, d-band descriptors", (1.0, 2.7)),
]
# The only measured numbers of this figure: the sizes of our two E_N targets and of MPtrj
ADSORPTION_OUR_DATA = (1733, 11067)  # E_N labels of the benchmarks on DA1 and on DA3 (da1_bench, da3_bench)
MPTRJ_SIZE = 1.6e6  # MPtrj, training set of MACE-MP-0 (yuan_2026_foundation; batatia_2025_foundation: about 1.5 million)


def figure_model_families(name: str = "model_families", folder: Path | str = FIGURES, strict: bool = True,
                          save: bool = True):
    """Figure (117 mm wide): model families placed by training data needed (x, log) and physics built in (y).

    Each bar spans the training-set sizes of a family (sources above ADSORPTION_FAMILIES); rows go up with the physics
    built in. Grey band: the sizes of our two E_N targets (DA1, DA3); dashed mark on the x axis: MPtrj,
    the training set of MACE-MP-0.
    """
    style.apply(strict=strict)
    fig = style.figure(116.0, 66.0)
    ax = fig.add_axes([0.045, 0.15, 0.945, 0.83])
    family_chart(ax, ADSORPTION_FAMILIES, ADSORPTION_OUR_DATA, "alloy set and OC20\n(this work)", xlim=(0.8, 9.0),
                 xlabel="Training data (DFT calculations)", mark=MPTRJ_SIZE,
                 mark_label="MPtrj (1.6 million)", right_from=6.5)
    paths = style.save(fig, name, folder=folder) if save else []
    return fig, paths
