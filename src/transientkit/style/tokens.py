"""Read the design tokens shipped with the package (``tokens.json``).

``tokens.json`` is a verbatim copy of ``design/tokens.json``; a test fails if the
two differ. Every value used by the CSS, matplotlib and Tk modules comes from here.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any

THEMES: tuple[str, ...] = ("light", "dark")

#: Data colours in their documented order (see ``data_colors``).
DATA_COLOR_NAMES: tuple[str, ...] = (
    "data-voltage",
    "data-voltage-2",
    "data-calcium",
    "data-calcium-2",
    "data-3",
    "data-4",
    "data-ink",
)

#: Colours a plotting library cycles through automatically, in the order the
#: PaperFigure guideline gives ("data-voltage, data-calcium, then data-3, data-4").
#: The "-2" variants are left out on purpose: the README says to use them only
#: beside their main colour, never alone, so they are chosen by hand.
CYCLE_COLOR_NAMES: tuple[str, ...] = ("data-voltage", "data-calcium", "data-3", "data-4")

#: CSS pixels to typographic points (96 px = 72 pt).
PX_TO_PT = 0.75


@lru_cache(maxsize=1)
def load_tokens() -> dict[str, Any]:
    """Return the parsed ``tokens.json`` (cached; do not mutate)."""
    text = resources.files(__package__).joinpath("tokens.json").read_text(encoding="utf-8")
    return json.loads(text)


def tokens_path() -> str:
    """Filesystem path of the packaged ``tokens.json``."""
    return str(resources.files(__package__).joinpath("tokens.json"))


def _check_theme(theme: str) -> str:
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {THEMES}, not {theme!r}")
    return theme


def colors(theme: str = "light") -> dict[str, str]:
    """All colour tokens for ``theme`` as ``{name: "#RRGGBB"}``, in token order."""
    _check_theme(theme)
    return {t["name"]: t["value"][theme] for t in load_tokens()["color"]["tokens"]}


def color(name: str, theme: str = "light") -> str:
    """One colour token, e.g. ``color("brand", "dark")``."""
    table = colors(theme)
    try:
        return table[name]
    except KeyError:
        raise KeyError(f"unknown colour token {name!r}; known: {', '.join(table)}") from None


def data_colors(theme: str = "light") -> dict[str, str]:
    """Data colours ``{name: hex}`` in the order voltage, voltage-2, calcium,
    calcium-2, data-3, data-4, data-ink."""
    table = colors(theme)
    return {name: table[name] for name in DATA_COLOR_NAMES}


def cycle_colors(theme: str = "light") -> list[str]:
    """Automatic series colours for plots: voltage, calcium, data-3, data-4."""
    table = colors(theme)
    return [table[name] for name in CYCLE_COLOR_NAMES]


def shadows(theme: str = "light") -> dict[str, str]:
    """Shadow tokens (CSS ``box-shadow`` values). Only for floating things."""
    _check_theme(theme)
    return {t["name"]: t["value"][theme] for t in load_tokens()["shadow"]["tokens"]}


def _px(value: str) -> float:
    if not value.endswith("px"):
        raise ValueError(f"expected a px value, got {value!r}")
    number = float(value[:-2])
    return int(number) if number.is_integer() else number


def spacing() -> dict[str, int]:
    """Spacing steps in px: ``{"space-1": 4, ...}``."""
    return {t["name"]: _px(t["value"]) for t in load_tokens()["spacing"]["tokens"]}


def radius() -> dict[str, int]:
    """Corner radii in px: ``{"radius-sm": 4, ...}``."""
    return {t["name"]: _px(t["value"]) for t in load_tokens()["radius"]["tokens"]}


def font_stack(family: str) -> str:
    """The CSS ``font-family`` value of a family token (display, sans, mono, figure)."""
    return load_tokens()["type"]["families"][family]


def _split_stack(stack: str) -> list[str]:
    return [part.strip().strip('"').strip("'") for part in stack.split(",") if part.strip()]


def fonts() -> dict[str, list[str]]:
    """Font families with their fallbacks, e.g. ``{"sans": ["Inter", "Segoe UI", "system-ui", "sans-serif"]}``."""
    return {name: _split_stack(stack) for name, stack in load_tokens()["type"]["families"].items()}


def type_styles() -> dict[str, dict[str, Any]]:
    """Text styles by name (display, h1 ... fig-tick).

    Each entry: ``family`` (token name), ``size_px``, ``size_pt``, ``line_height_px``,
    ``weight`` and ``letter_spacing`` (CSS string or ``None``).
    """
    out: dict[str, dict[str, Any]] = {}
    for group in load_tokens()["type"]["groups"]:
        for style in group["styles"]:
            size_px = float(style["fontSize"][:-2])
            out[style["name"]] = {
                "family": group["family"],
                "size_px": size_px,
                "size_pt": round(size_px * PX_TO_PT, 2),
                "line_height_px": float(style["lineHeight"][:-2]),
                "weight": int(style["fontWeight"]),
                "letter_spacing": style.get("letterSpacing"),
            }
    return out
