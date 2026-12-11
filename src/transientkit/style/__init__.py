"""The lab's Estilo Cardiaco style, vendored: tokens, report CSS, matplotlib rc and the ttk theme.

The modules ``tokens``, ``css``, ``fontfiles``, ``mpl`` and ``tk`` and the data files beside them are byte copies
of the ``estilo_cardiaco`` package (not published), made by ``dev/sync_style.py``; ``SOURCE.txt`` names the
commit. Do not edit them here. They are under the MIT licence (``LICENSE.txt``); the fonts under the SIL
Open Font License 1.1 (``fonts/OFL-*.txt``). This file is TransientKit's own: it re-exports what TransientKit uses.

``tk`` imports tkinter and ``mpl`` reads matplotlib only when asked, so importing this package needs neither.
"""

from __future__ import annotations

from .css import css, custom_properties, type_classes
from .fontfiles import FONTS_DIR, font_files
from .tokens import THEMES, color, colors, cycle_colors, data_colors, font_stack, fonts, load_tokens, type_styles
from .mpl import paper_rc

__all__ = [
    "FONTS_DIR",
    "THEMES",
    "color",
    "colors",
    "css",
    "custom_properties",
    "cycle_colors",
    "data_colors",
    "font_files",
    "font_stack",
    "fonts",
    "load_tokens",
    "paper_rc",
    "type_classes",
    "type_styles",
]
