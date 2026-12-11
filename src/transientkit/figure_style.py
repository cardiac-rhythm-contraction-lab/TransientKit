"""One look for the figures of a recording: the same colour per channel in the HTML page and in the PNG files.

The style is the lab's Estilo Cardiaco ``PaperFigure`` (``transientkit.style.paper_rc``): white background, no
grid, only the left and bottom axes (0.75 pt, ``data-ink``), Arial (Helvetica, then DejaVu Sans when neither is
installed) at 9/8/7 pt for titles, labels and ticks, axis labels with units, PNG at 300 dpi. The channel colours
are the tokens' data colours of the light theme (Okabe-Ito, colour-blind safe): voltage blue, calcium vermillion; a
second channel of the same kind gets sky blue or orange, any other channel bluish green, reddish purple, then
``data-ink``. The granate of the style never colours a figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .style import colors as _token_colors, paper_rc

_DATA = _token_colors("light")
KIND_COLORS = {"voltage": (_DATA["data-voltage"], _DATA["data-voltage-2"]),
               "calcium": (_DATA["data-calcium"], _DATA["data-calcium-2"])}
OTHER_COLORS = (_DATA["data-3"], _DATA["data-4"], _DATA["data-ink"])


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


# PaperFigure from the tokens; the tick marks (length and direction) are not in it and keep TransientKit's.
PAPER_RC = {**paper_rc(), "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out",
            "ytick.direction": "out"}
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
