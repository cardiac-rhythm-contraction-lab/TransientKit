"""One look for the figures of a recording: the same colour per channel in the HTML page and in the PNG files.

Paper style: white background, no grid, only the left and bottom axes, Arial (Helvetica, then DejaVu Sans when
neither is installed) at 7-9 pt, axis labels with units. Static figures are saved as PNG at 300 dpi.
Colours are from the Okabe-Ito colour-blind-safe palette: voltage blue, calcium
vermillion; a second channel of the same kind gets sky blue or orange, any other channel bluish green or reddish
purple.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

KIND_COLORS = {"voltage": ("#0072B2", "#56B4E9"), "calcium": ("#D55E00", "#E69F00")}
OTHER_COLORS = ("#009E73", "#CC79A7", "#000000")


def channel_colors(channels: Sequence[tuple[str, str]]) -> dict[str, str]:
    """``{channel: colour}`` for ``[(channel, kind)]`` in order (fixed: the first voltage channel is always blue)."""

    used: dict[str, int] = {}
    others = 0
    out = {}
    for name, kind in channels:
        palette = KIND_COLORS.get(kind)
        k = used.get(kind, 0)
        if palette is not None and k < len(palette):
            out[name] = palette[k]
            used[kind] = k + 1
        else:
            out[name] = OTHER_COLORS[others % len(OTHER_COLORS)]
            others += 1
    return out


PAPER_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42,
}
DPI = 300


def paper_style():
    """Context in which figures are drawn in the paper style (artists read the style when they are made)."""

    import matplotlib

    return matplotlib.rc_context(PAPER_RC)


def paper_figure(**kwargs):
    """A matplotlib ``Figure`` that never touches pyplot (no window, whatever the backend); draw it inside
    ``paper_style()``."""

    from matplotlib.figure import Figure

    return Figure(**kwargs)


def save_png(fig, path: Path) -> Path:
    """``path`` as PNG at 300 dpi; returns it."""

    path = Path(path)
    with paper_style():
        fig.savefig(path, dpi=DPI)
    return path
