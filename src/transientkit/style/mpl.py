"""matplotlib styles from the tokens.

* ``paper_rc()`` / ``use_paper_style()``: the PaperFigure style for papers and slides
  (white, Arial 9/8/7 pt, left and bottom spines only, no grid, 0.75 pt axes,
  300 dpi, fonts kept as text in PDF/SVG, light-theme data colours).
* ``app_rc(theme)`` / ``use_app_style(theme)``: figures shown inside an app or an HTML
  report: the same rules on ``surface-1``, following the theme, in the UI font (the
  bundled Inter, registered with ``register_mpl_fonts``; the ``app-*.mplstyle`` files
  cannot register fonts, so call it yourself when using them).

``paper_rc`` and ``app_rc`` return plain dicts and do not import matplotlib; pass them
to ``matplotlib.rcParams.update`` or ``matplotlib.rc_context``. The same settings are
also shipped as ``.mplstyle`` files (``style_path("paper")``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .fontfiles import font_files

from .tokens import PX_TO_PT, colors, cycle_colors, fonts, type_styles

#: Axis line width (PaperFigure: "black axes 0.75 pt").
AXES_LINEWIDTH_PT = 0.75
#: Default data line width. PaperFigure says 1-1.5 pt; the README asks for 1.5 px
#: (1.125 pt) or more for the weak light colours, so 1.25 pt satisfies both.
LINE_WIDTH_PT = 1.25
#: PaperFigure export resolution.
SAVE_DPI = 300

_GENERIC = {"system-ui", "ui-monospace", "sans-serif", "monospace", "serif"}


def _family_list(token: str) -> list[str]:
    """A token font stack as matplotlib family names, generic CSS keywords dropped,
    ending in DejaVu Sans (matplotlib's bundled sans-serif) as the last resort."""
    names = [f for f in fonts()[token] if f not in _GENERIC]
    if "DejaVu Sans" not in names:
        names.append("DejaVu Sans")
    return names


def _cycle(theme: str) -> str:
    # A string is accepted by rcParams and by .mplstyle files and needs no import.
    return "cycler('color', [" + ", ".join(f"'{c}'" for c in cycle_colors(theme)) + "])"


def _common(ink: str, axes_ink: str, bg: str, theme: str) -> dict[str, Any]:
    return {
        "figure.facecolor": bg,
        "figure.edgecolor": bg,
        "axes.facecolor": bg,
        "savefig.facecolor": bg,
        "savefig.edgecolor": bg,
        "axes.edgecolor": axes_ink,
        "axes.linewidth": AXES_LINEWIDTH_PT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.grid": False,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.prop_cycle": _cycle(theme),
        "text.color": ink,
        "xtick.color": axes_ink,
        "ytick.color": axes_ink,
        "xtick.labelcolor": ink,
        "ytick.labelcolor": ink,
        "xtick.major.width": AXES_LINEWIDTH_PT,
        "ytick.major.width": AXES_LINEWIDTH_PT,
        "xtick.minor.width": AXES_LINEWIDTH_PT,
        "ytick.minor.width": AXES_LINEWIDTH_PT,
        "lines.linewidth": LINE_WIDTH_PT,
        "patch.edgecolor": axes_ink,
        "legend.labelcolor": ink,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


def paper_rc() -> dict[str, Any]:
    """rcParams for PaperFigure: white in both app themes, light data colours."""
    ts = type_styles()
    light = colors("light")
    title, label, tick = ts["fig-title"], ts["fig-label"], ts["fig-tick"]
    rc = _common(ink=light["data-ink"], axes_ink=light["data-ink"], bg="#FFFFFF", theme="light")
    rc.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": _family_list("figure"),
            "font.size": label["size_pt"],
            "axes.titlesize": title["size_pt"],
            "axes.titleweight": "bold",
            "figure.titlesize": title["size_pt"],
            "figure.titleweight": "bold",
            "axes.labelsize": label["size_pt"],
            "legend.fontsize": label["size_pt"],
            "legend.title_fontsize": label["size_pt"],
            "xtick.labelsize": tick["size_pt"],
            "ytick.labelsize": tick["size_pt"],
            "savefig.dpi": SAVE_DPI,
        }
    )
    return rc


def register_mpl_fonts() -> list[str]:
    """Add the bundled Manrope and Inter to matplotlib's font manager (idempotent).

    Returns the families registered. Paper figures do not need it (they stay Arial).
    """
    from matplotlib import font_manager

    known = {f.fname for f in font_manager.fontManager.ttflist}
    families = []
    for ff in font_files():
        if str(ff.path) not in known:
            font_manager.fontManager.addfont(str(ff.path))
        families.append(ff.family)
    return sorted(set(families))


def app_rc(theme: str = "light") -> dict[str, Any]:
    """rcParams for figures inside an app or report: ``surface-1`` background, ``ink``
    text, ``data-ink`` axes and the theme's data colours, in the UI (sans) font.

    If matplotlib is already imported, the bundled Inter is registered with it first,
    so the figures use Inter rather than falling back to Segoe UI / DejaVu Sans.
    """
    if "matplotlib" in sys.modules:
        register_mpl_fonts()
    c = colors(theme)
    ts = type_styles()
    rc = _common(ink=c["ink"], axes_ink=c["data-ink"], bg=c["surface-1"], theme=theme)
    rc.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": _family_list("sans"),
            "font.size": ts["body-small"]["size_pt"],
            "axes.titlesize": ts["h3"]["size_pt"],
            "axes.titleweight": "bold",
            "figure.titlesize": ts["h2"]["size_pt"],
            "figure.titleweight": "bold",
            "axes.labelsize": ts["label"]["size_pt"],
            "legend.fontsize": ts["caption"]["size_pt"],
            "legend.title_fontsize": ts["label"]["size_pt"],
            "xtick.labelsize": ts["caption"]["size_pt"],
            "ytick.labelsize": ts["caption"]["size_pt"],
            "legend.facecolor": c["surface-1"],
            "legend.edgecolor": c["border"],
        }
    )
    return rc


def use_paper_style() -> None:
    """Apply ``paper_rc()`` to the global matplotlib settings."""
    import matplotlib as mpl

    mpl.rcParams.update(paper_rc())


def use_app_style(theme: str = "light") -> None:
    """Apply ``app_rc(theme)`` to the global matplotlib settings."""
    import matplotlib as mpl

    register_mpl_fonts()
    mpl.rcParams.update(app_rc(theme))


# --- .mplstyle files ---------------------------------------------------------

STYLE_NAMES = ("paper", "app-light", "app-dark")


def _rc_for(name: str) -> dict[str, Any]:
    if name == "paper":
        return paper_rc()
    if name in ("app-light", "app-dark"):
        return app_rc(name.split("-", 1)[1])
    raise ValueError(f"unknown style {name!r}; known: {STYLE_NAMES}")


def _style_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(_style_value(v) for v in value)
    text = str(value)
    if text.startswith("#"):  # '#' starts a comment in .mplstyle files
        return text[1:]
    if text.startswith("cycler("):
        return text.replace("'#", "'")
    return text


def mplstyle_text(name: str) -> str:
    """Content of the ``.mplstyle`` file for ``name`` (paper, app-light, app-dark)."""
    header = (
        f"## Estilo Cardiaco: {name} style. Generated from tokens.json by\n"
        "## `python -m estilo_cardiaco.build`; do not edit by hand.\n"
    )
    body = "\n".join(f"{key}: {_style_value(val)}" for key, val in _rc_for(name).items())
    return header + body + "\n"


def mplstyle_texts() -> dict[str, str]:
    return {f"{name}.mplstyle": mplstyle_text(name) for name in STYLE_NAMES}


def style_path(name: str = "paper") -> str:
    """Path of a shipped ``.mplstyle`` file, for ``plt.style.use(style_path("paper"))``."""
    if name not in STYLE_NAMES:
        raise ValueError(f"unknown style {name!r}; known: {STYLE_NAMES}")
    return str(Path(__file__).with_name("styles") / f"{name}.mplstyle")


__all__ = [
    "app_rc",
    "mplstyle_text",
    "paper_rc",
    "register_mpl_fonts",
    "style_path",
    "use_app_style",
    "use_paper_style",
    "PX_TO_PT",
]
