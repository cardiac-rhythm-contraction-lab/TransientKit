"""The bundled Manrope and Inter static TTFs (see ``fonts/FONTS.md``)."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

#: Folder of the bundled fonts and their OFL licences.
FONTS_DIR = Path(__file__).with_name("fonts")


class FontFile(NamedTuple):
    family: str
    weight: int
    path: Path


#: (family, weight, file name) of every bundled font, as cut by tools/make_fonts.py.
_BUNDLED = (
    ("Manrope", 600, "Manrope-SemiBold.ttf"),
    ("Manrope", 700, "Manrope-Bold.ttf"),
    ("Inter", 400, "Inter-Regular.ttf"),
    ("Inter", 500, "Inter-Medium.ttf"),
    ("Inter", 600, "Inter-SemiBold.ttf"),
)


def font_files() -> list[FontFile]:
    """The bundled font files, headings (Manrope) first."""
    return [FontFile(family, weight, FONTS_DIR / name) for family, weight, name in _BUNDLED]
