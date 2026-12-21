"""Tests for hydrogen_ml.figures_catalysts (volcano figure) on synthetic E_N values. Fast; no DA1 file needed.

Font-dependent checks run with style.apply(strict=False) (figure_volcano_window(strict=False)), so they pass on machines
without Times New Roman; run the figure with strict=True to check the real font.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from hydrogen_ml import da1_labels as L  # noqa: E402
from hydrogen_ml.da1_bench import OPTIMUM_WINDOW  # noqa: E402
from hydrogen_ml import figures_catalysts as FA  # noqa: E402
from hydrogen_ml import style  # noqa: E402

OFFSET = 5.3
METALS = {"Ru": -0.65, "Co": -0.41, "Fe": -1.50}


def _values(n=600, seed=0):
    rng = np.random.default_rng(seed)
    v = np.clip(rng.normal(-0.7, 1.4, n), -3.4, 5.6)
    return np.r_[v, np.nan, np.nan]  # NaN (no unflagged site) must be ignored


@pytest.fixture
def fig():
    f = FA.figure_volcano_window(_values(), OFFSET, METALS, strict=False)
    yield f
    plt.close(f)


def _by_gid(fig, gid, kind):
    return [a for ax in fig.axes for a in ax.findobj(kind) if a.get_gid() == gid]


def test_scale_conversion_round_trip_and_peak():
    q = np.array([100.0, 134.0, 160.0])
    e = FA.to_da1_scale(q, OFFSET)
    assert np.all(np.diff(e) < 0)  # stronger binding (larger Q) = lower E_N
    assert FA.to_hansgen_scale(e, OFFSET) == pytest.approx(q)
    assert FA.to_da1_scale(134.0, 5.312) == pytest.approx(-0.499, abs=1e-3)  # DA1 result


def test_volcano_schematic_peaks_at_peak():
    x = np.linspace(-2, 1, 301)
    y = FA.volcano_schematic(x, -0.5)
    assert x[np.argmax(y)] == pytest.approx(-0.5, abs=0.01)
    assert FA.volcano_schematic(-0.5, -0.5) == 0.0
    # steeper on the weak-binding side (E_N above the peak), as in Hansgen 2010 Fig. 1
    assert FA.volcano_schematic(0.0, -0.5) < FA.volcano_schematic(-1.0, -0.5)


def test_window_bins_align_on_window_edges():
    v = _values()
    edges, counts = FA.window_bins(v, (-1.0, 0.0), 0.1)
    assert counts.sum() == np.isfinite(v).sum()
    assert np.min(np.abs(edges - (-1.0))) < 1e-9
    assert np.min(np.abs(edges - 0.0)) < 1e-9
    assert np.diff(edges) == pytest.approx(np.full(len(edges) - 1, 0.1))
    with pytest.raises(ValueError):  # a band that is not a whole number of bins would split a bar
        FA.window_bins(v, (-1.0, 0.05), 0.1)


def test_printed_size_fits_full_width(fig):
    w, h = style.printed_size_mm(fig)
    assert style.WIDTH_MM["full"] * 0.9 <= w <= style.WIDTH_MM["full"] + 0.5
    assert h <= 84.0 + 0.5


def test_side_width_is_honoured():
    f = FA.figure_volcano_window(_values(), OFFSET, METALS, width="side", height_mm=70, strict=False)
    w, _ = style.printed_size_mm(f)
    plt.close(f)
    assert w <= style.WIDTH_MM["side"] + 0.5


def test_histogram_counts_match_input(fig):
    v = _values()
    bars = sorted(_by_gid(fig, "hist", Rectangle), key=lambda r: r.get_x())
    heights = np.array([b.get_height() for b in bars])
    assert heights.sum() == np.isfinite(v).sum()
    edges, counts = FA.window_bins(v, fig.drawn["window"], 0.1)
    assert np.array_equal(heights, counts)
    assert [b.get_x() for b in bars] == pytest.approx(edges[:-1].tolist())
    lo, hi = fig.drawn["window"]
    finite = v[np.isfinite(v)]
    assert fig.drawn["in_window"] == int(((finite >= lo) & (finite <= hi)).sum())
    # bars inside the window are darker than the others (readable in black and white)
    inside = [b for b in bars if b.get_x() >= lo - 1e-9 and b.get_x() + b.get_width() <= hi + 1e-9]
    outside = [b for b in bars if b not in inside]
    assert inside and outside
    assert max(b.get_facecolor()[0] for b in inside) < min(b.get_facecolor()[0] for b in outside)


def test_window_is_the_benchmark_window_and_peak_is_exact(fig):
    # one window everywhere: the band of the volcano figure is da1_bench.OPTIMUM_WINDOW
    assert fig.drawn["window"] == pytest.approx(OPTIMUM_WINDOW)
    peak = OFFSET - L.HANSGEN_PEAK_KCAL * L.KCAL_TO_EV
    assert sum(OPTIMUM_WINDOW) / 2 == pytest.approx(peak, abs=0.05)  # the window is centred on the peak, rounded
    spans = _by_gid(fig, "window", Rectangle)
    assert len(spans) == 2  # one band in each panel
    for r in spans:
        x0, x1 = sorted((r.get_x(), r.get_x() + r.get_width()))
        assert x0 == pytest.approx(OPTIMUM_WINDOW[0])
        assert x1 == pytest.approx(OPTIMUM_WINDOW[1])
    lines = _by_gid(fig, "peak", Line2D)
    assert len(lines) == 2
    assert all(np.allclose(ln.get_xdata(), peak) for ln in lines)


def test_metal_markers_at_converted_positions(fig):
    for m in FA.VOLCANO_METALS:
        (ln,) = _by_gid(fig, f"hansgen_{m}", Line2D)
        assert ln.get_xdata()[0] == pytest.approx(OFFSET - L.HANSGEN_QN0[m] * L.KCAL_TO_EV)
        assert ln.get_markerfacecolor() == "white"  # open = Hansgen Table 1, converted
    for m, x in METALS.items():
        (ln,) = _by_gid(fig, f"da1_{m}", Line2D)
        assert ln.get_xdata()[0] == pytest.approx(x)
        assert ln.get_markerfacecolor() != "white"  # filled = DA1 value
    (ni,) = _by_gid(fig, "hansgen_Ni_b", Line2D)  # Ni is missing in DA1: its Hansgen position, open symbol
    assert ni.get_xdata()[0] == pytest.approx(OFFSET - L.HANSGEN_QN0["Ni"] * L.KCAL_TO_EV)
    assert ni.get_markerfacecolor() == "white"


def test_values_outside_the_axis_are_refused():
    with pytest.raises(ValueError):
        FA.figure_volcano_window(np.r_[_values(), 9.0], OFFSET, METALS, strict=False)


def test_one_font_and_printable_eps(fig, tmp_path):
    # font-dependent: passes with the serif fallback (strict=False); strict=True checks Times New Roman
    assert len(style.used_fonts(fig)) == 1
    paths = style.save(fig, "volcano_test", folder=tmp_path)
    eps = [p for p in paths if p.suffix == ".eps"][0]
    assert b"FontType 3" not in eps.read_bytes()
    assert style.eps_glyph_problems(eps) == []
