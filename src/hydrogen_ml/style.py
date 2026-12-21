"""One figure style for every figure: one font, one size, vector output.

Publication-quality figures with all text in one font (Times New Roman by default: change FONT here and
every figure follows). Default print widths: 117 mm (full text width) or 78 mm (narrow figure);
lettering 8 pt; lines at least 0.5 pt; panel letters lowercase bold; vector EPS with fonts embedded;
readable in black and white (colour never the only cue).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import matplotlib
from fontTools.ttLib import TTFont

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .paths import FIGURES  # noqa: E402

FONT = "Times New Roman"
FONT_SIZE = 8.0  # pt, for every text element (labels, ticks, legends, panel letters)
LINE_WIDTH = 0.8

MM = 1 / 25.4  # inch per mm
WIDTH_MM = {"side": 78.0, "full": 117.0}  # narrow figure (78 mm) or full text width (117 mm)

# Okabe-Ito colour-blind-safe palette.
COLORS = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}


def font_available(name: str = FONT) -> bool:
    try:
        fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        return True
    except ValueError:
        return False


def apply(strict: bool = True) -> str:
    """Set matplotlib rcParams for the figures. Returns the font used.

    With strict=True a missing FONT raises, so no figure is ever saved in another font.
    """
    if not font_available(FONT):
        if strict:
            raise RuntimeError(f"font {FONT!r} not found by matplotlib; install it or change style.FONT")
        family = "serif"
    else:
        family = FONT
    plt.rcParams.update({
        "font.family": family,
        "font.serif": [FONT, "DejaVu Serif"],
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "legend.title_fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE,
        # Maths (subscripts, Greek) in the same font, not Computer Modern.
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.sf": FONT,
        "mathtext.cal": f"{FONT}:italic",
        "mathtext.tt": FONT,
        "mathtext.fallback": None,
        "mathtext.default": "regular",
        "axes.linewidth": LINE_WIDTH,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "xtick.major.width": LINE_WIDTH,
        "ytick.major.width": LINE_WIDTH,
        "xtick.minor.width": LINE_WIDTH * 0.75,
        "ytick.minor.width": LINE_WIDTH * 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=[COLORS[k] for k in
                                                     ("blue", "orange", "green", "red", "purple", "sky", "black")]),
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,  # embed TrueType, text stays editable
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return family


def figure(width: str | float = "full", height_mm: float = 100.0, **kw):
    """New figure at a print width ('side', 'full' or mm)."""
    w = WIDTH_MM[width] if isinstance(width, str) else float(width)
    return plt.figure(figsize=(w * MM, height_mm * MM), **kw)


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02):
    """Panel letter at the top left: lowercase bold, no brackets, same font and size."""
    ax.text(x, y, letter.lower(), transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")


def used_fonts(fig) -> set[str]:
    """Font names of every text object in a figure (to check that only one is used)."""
    names = set()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip():
            names.add(fm.FontProperties(fname=fm.findfont(t.get_fontproperties())).get_name())
    return names


def printed_size_mm(fig) -> tuple[float, float]:
    """Width and height (mm) of the saved file, after the tight bounding box and padding."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(plt.rcParams["savefig.pad_inches"])
    return bb.width * 25.4, bb.height * 25.4


# --- EPS text fix -------------------------------------------------------------------------------
# matplotlib 3.11 writes EPS text as "/<glyph name> glyphshow". For a font without glyph names in
# its 'post' table (Times New Roman on Windows), FreeType gives no names, so matplotlib writes
# /uni<8-hex glyph index> (e.g. /uni00000013 for "zero"), while the embedded font (subset by
# fontTools) names the same glyph /zero. The names do not match, so every character prints as
# nothing (an EPS with no text at all). fix_eps_text renames each such
# glyphshow to the name fontTools gave that glyph; eps_glyph_problems checks the result.

_SELECTFONT = re.compile(r"^/(\S+) [0-9.]+ selectfont$")
_GLYPHSHOW = re.compile(r"/(\S+) glyphshow$")
_GID_NAME = re.compile(r"^uni([0-9A-Fa-f]{8})$")


@lru_cache(maxsize=None)
def _glyph_order(ps_name: str) -> tuple[str, ...]:
    """Glyph names (by glyph index) of the installed font whose PostScript name is ps_name."""
    for entry in fm.fontManager.ttflist:
        if not str(entry.fname).lower().endswith((".ttf", ".otf")):
            continue
        with TTFont(entry.fname, lazy=True) as f:
            if f["name"].getDebugName(6) == ps_name:
                return tuple(f.getGlyphOrder())
    raise RuntimeError(f"font {ps_name!r} used in the EPS is not installed")


def _eps_fonts(lines: list[str]) -> dict[str, set[str]]:
    """Glyph names defined in each embedded font (FontName without the subset suffix '-N')."""
    fonts, current, in_chars = {}, None, False
    for line in lines:
        s = line.strip()
        if s.startswith("/FontName /"):
            current = s.split()[1][1:]
            fonts[current] = set()
        elif s.startswith("/CharStrings "):
            in_chars = True
        elif in_chars and s.startswith("end"):
            in_chars = False
        elif in_chars and current and s.startswith("/"):
            fonts[current].add(s.split()[0][1:])
    return fonts


def eps_glyph_problems(path: Path | str) -> list[str]:
    """Glyphs drawn in the EPS that its embedded font does not define (empty list = all text prints)."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    fonts, font, bad = _eps_fonts(lines), None, []
    for line in lines:
        s = line.strip()
        if m := _SELECTFONT.match(s):
            font = m.group(1)
        elif m := _GLYPHSHOW.search(s):
            if font not in fonts or m.group(1) not in fonts[font]:
                bad.append(f"{font}: /{m.group(1)}")
    return bad


def fix_eps_text(path: Path | str) -> int:
    """Rename /uni<glyph index> glyphshow names to the embedded font's names. Returns how many changed."""
    path = Path(path)
    lines = path.read_text(encoding="latin-1").splitlines(keepends=True)
    fonts, font, changed = _eps_fonts(lines), None, 0
    for i, line in enumerate(lines):
        s = line.strip()
        if m := _SELECTFONT.match(s):
            font = m.group(1)
            continue
        m = _GLYPHSHOW.search(s)
        if not m or font is None or m.group(1) in fonts.get(font, ()):
            continue
        g = _GID_NAME.match(m.group(1))
        if not g:
            continue
        name = _glyph_order(font.rsplit("-", 1)[0])[int(g.group(1), 16)]
        lines[i] = line.replace(f"/{m.group(1)} glyphshow", f"/{name} glyphshow")
        changed += 1
    path.write_text("".join(lines), encoding="latin-1")
    return changed


def save(fig, name: str, folder: Path | str = FIGURES, formats=("eps", "pdf", "png")) -> list[Path]:
    """Save a figure as vector EPS (fonts embedded as Type 42), vector PDF and 600 dpi PNG.

    The EPS text is repaired (fix_eps_text) and checked: saving fails if any character would not print.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w_mm, h_mm = printed_size_mm(fig)
    print(f"{name}: printed size {w_mm:.1f} x {h_mm:.1f} mm")
    out = []
    for ext in formats:
        p = folder / f"{name}.{ext}"
        fig.savefig(p)
        if ext == "eps":
            n = fix_eps_text(p)
            if bad := eps_glyph_problems(p):
                raise RuntimeError(f"{p.name}: {len(bad)} characters would not print, e.g. {bad[:3]}")
            print(f"{name}.eps: {n} glyph names repaired, all text prints")
        out.append(p)
    return out
