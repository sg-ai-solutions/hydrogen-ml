"""Tests for the schematic figures of hydrogen_ml.figures_catalysts_schemes and hydrogen_ml.figures_monitoring_schemes.

They need no data. Font-dependent checks run with style.apply(strict=False); the printed width is checked
only with Times New Roman or its metric twin Liberation Serif, since a fallback font sets wider text.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from hydrogen_ml import figures_catalysts_schemes as SA  # noqa: E402
from hydrogen_ml import figures_monitoring_schemes as SB  # noqa: E402
from hydrogen_ml import style  # noqa: E402

FIGURES = {"discovery_loop": SA.figure_discovery_loop, "model_families": SA.figure_model_families,
           "mechanism_signal": SB.figure_mechanism_signal}
TNR_METRICS = {"Times New Roman", "Liberation Serif"}


@pytest.fixture(params=sorted(FIGURES))
def made(request):
    fig, _ = FIGURES[request.param](strict=False, save=False)
    yield request.param, fig
    plt.close(fig)


def _texts(fig):
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]


def test_one_font_and_printable_eps(made, tmp_path):
    key, fig = made
    assert len(style.used_fonts(fig)) == 1
    paths = style.save(fig, f"{key}_test", folder=tmp_path)
    eps = [p for p in paths if p.suffix == ".eps"][0]
    assert b"FontType 3" not in eps.read_bytes()
    assert style.eps_glyph_problems(eps) == []


def test_printed_width_fits_the_text_width(made):
    _, fig = made
    if not style.used_fonts(fig) <= TNR_METRICS:
        pytest.skip("width depends on the font; needs Times New Roman or Liberation Serif")
    w, h = style.printed_size_mm(fig)
    assert w <= style.WIDTH_MM["full"] + 0.5
    assert h <= 190.0  # fits on one page


def test_discovery_loop_names_both_error_entries():
    fig, _ = SA.figure_discovery_loop(strict=False, save=False)
    texts = _texts(fig)
    plt.close(fig)
    for title in ("Data", "Model", "Candidates", "DFT or experiment", "Leakage",
                  "Label error"):
        assert title in texts


def test_model_families_draws_every_family_the_band_and_the_mark():
    fig, _ = SA.figure_model_families(strict=False, save=False)
    ax = fig.axes[0]
    bars = [p for p in ax.patches if isinstance(p, FancyBboxPatch)]
    assert len(bars) == len(SA.ADSORPTION_FAMILIES)
    x0, x1 = ax.get_xlim()
    for bar, (label, (lo, hi)) in zip(bars, SA.ADSORPTION_FAMILIES):
        assert bar.get_x() == pytest.approx(lo) and bar.get_x() + bar.get_width() == pytest.approx(hi)
        assert x0 < lo < hi < x1
        assert label in _texts(fig)
    span = [p for p in ax.patches if not isinstance(p, FancyBboxPatch)][0]  # axvspan
    assert span.get_x() == pytest.approx(np.log10(SA.ADSORPTION_OUR_DATA[0]))
    assert span.get_x() + span.get_width() == pytest.approx(np.log10(SA.ADSORPTION_OUR_DATA[1]))
    assert SA.ADSORPTION_FAMILIES[0][1][1] < np.log10(SA.MPTRJ_SIZE)  # the dashed mark must not cross the bottom bar
    dashed = [ln for ln in ax.lines if ln.get_linestyle() not in ("-", "None")]
    assert len(dashed) == 1 and dashed[0].get_xdata()[0] == pytest.approx(np.log10(SA.MPTRJ_SIZE))
    plt.close(fig)


def test_mechanism_grid_is_complete_and_dots_match_the_table():
    allowed = {"", "main", "also", "K", "O", "M", "O, K", "O, M"}
    n_main = n_also = 0
    for _, rows in SB.MECHANISM_GROUPS:
        for label, cells, method in rows:
            assert len(cells) == len(SB.MECHANISM_COLUMNS) and set(cells) <= allowed
            assert any(c for c in cells), label  # every mechanism shows in at least one signal
            assert method
            n_main += cells.count("main")
            n_also += cells.count("also")
    fig, _ = SB.figure_mechanism_signal(strict=False, save=False)
    dots = [ln for ln in fig.axes[0].lines if ln.get_marker() == "o"]
    filled = [d for d in dots if d.get_markerfacecolor() in ("k", (0.0, 0.0, 0.0, 1.0))]
    assert len(filled) == n_main + 1 and len(dots) - len(filled) == n_also + 1  # + the two key dots
    texts = _texts(fig)
    for col in SB.MECHANISM_COLUMNS:
        assert col in texts
    plt.close(fig)
