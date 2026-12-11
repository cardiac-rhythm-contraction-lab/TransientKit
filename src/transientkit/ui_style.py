"""The look of the launcher's Tk window: the lab's Estilo Cardiaco ttk theme (``transientkit.style.tk``, vendored)
plus the few style names the settings window uses.

``apply(root)`` applies the theme (light; built on ``clam``), registers the bundled Manrope and Inter for this
process only on Windows (nothing installed) and falls back to Segoe UI when that fails or elsewhere. Granate
(``BRAND``) is used only for the top bar and the Run button. The public names below (colours, ``FAMILY``,
``SIZE``..., ``font``, ``set_dpi_awareness``, ``apply``) are the ones the window and ``Run.py`` use.
"""

from __future__ import annotations

from .style.tokens import PX_TO_PT, colors as _colors, type_styles as _type_styles

_C = _colors("light")

# Estilo Cardiaco, light tokens used by the window.
SURFACE_0 = _C["surface-0"]   # window background
SURFACE_1 = _C["surface-1"]   # fields, action bar
SURFACE_2 = _C["surface-2"]   # disabled fields, hover
BORDER = _C["border"]         # separators
BORDER_CONTROL = _C["border-control"]
INK = _C["ink"]
INK_MUTED = _C["ink-muted"]
BRAND = _C["brand"]           # granate: top bar and Run only
BRAND_HOVER = _C["brand-hover"]
ON_BRAND = _C["on-brand"]
FOCUS = _C["focus"]
WARN_INK, WARN_BG = _C["warn-ink"], _C["warn-bg"]
BAD_INK, BAD_BG = _C["bad-ink"], _C["bad-bg"]
INFO_INK, INFO_BG = _C["info-ink"], _C["info-bg"]

FALLBACK_FAMILY = "Segoe UI"
#: The text family: Inter once ``apply`` has registered the bundled fonts, else Segoe UI.
FAMILY = FALLBACK_FAMILY


def _points(px: float) -> int:
    return int(px * PX_TO_PT + 0.5)


_TS = _type_styles()
SIZE = _points(_TS["body-small"]["size_px"])   # points: body text of the window (13 px)
SIZE_TITLE = _points(_TS["h3"]["size_px"])     # section titles (14 px)
SIZE_BAR = _points(15)                         # product name in the top bar (AppBar, 15 px)


def set_dpi_awareness() -> None:
    """Sharp text on high-DPI Windows screens; call before the first Tk window. Does nothing elsewhere."""

    from .style.tk import enable_dpi_awareness

    enable_dpi_awareness()


def font(size: int = SIZE, weight: str = "normal") -> tuple:
    return (FAMILY, size, weight)


def apply(root) -> "object":
    """Set the ttk styles on ``root`` and return the ``ttk.Style``. Style names used by the window:

    ``Bar.TFrame``/``Bar.TLabel`` (granate top bar), ``Section.TLabel`` (section titles), ``Step.TLabel`` (their
    numbers), ``Muted.TLabel`` (labels and help), ``Warn.TLabel``/``Error.TLabel``/``Info.TLabel`` (inline notes,
    always with a sign and words, never colour alone), ``Run.TButton`` (the granate button), ``Actions.TFrame``
    and ``Actions.TLabel`` (the bar with Run), ``Toggle.TButton`` (the collapsible section's title). The theme's
    own names (``Field.TLabel``, ``Primary.TButton``, ``Card.*`` ...) are there too.
    """

    global FAMILY
    from .style.tk import apply_tk_theme, tk_fonts

    style = apply_tk_theme(root, "light")
    f = tk_fonts(root)
    family = f["body-small"].cget("family")
    FAMILY = family if family else FALLBACK_FAMILY

    pad = (8, 5)
    style.configure("Muted.TLabel", foreground=INK_MUTED)
    style.configure("Step.TLabel", foreground=INK_MUTED, font=f["label"])
    style.configure("Warn.TLabel", foreground=WARN_INK, background=WARN_BG, padding=pad)
    style.configure("Error.TLabel", foreground=BAD_INK, background=BAD_BG, padding=pad)
    style.configure("Info.TLabel", foreground=INFO_INK, background=INFO_BG, padding=pad)
    style.configure("Separator.TFrame", background=BORDER)
    style.configure("Bar.TFrame", background=BRAND)
    style.configure("Bar.TLabel", background=BRAND, foreground=ON_BRAND, font=f["appbar"])
    style.configure("BarNote.TLabel", background=BRAND, foreground=ON_BRAND, font=f["body-small"])
    style.configure("Actions.TFrame", background=SURFACE_1)
    style.configure("Actions.TLabel", background=SURFACE_1, foreground=INK)
    style.configure("ActionsMuted.TLabel", background=SURFACE_1, foreground=INK_MUTED)
    # Run: the theme's primary button, a little wider.
    style.configure("Run.TButton", background=BRAND, foreground=ON_BRAND, bordercolor=BRAND, lightcolor=BRAND,
                    darkcolor=BRAND, font=f["button"], padding=(18, 5))
    states = [("disabled", SURFACE_2), ("pressed", BRAND_HOVER), ("active", BRAND_HOVER)]
    style.map("Run.TButton", background=states, lightcolor=states, darkcolor=states,
              foreground=[("disabled", INK_MUTED)], bordercolor=[("disabled", BORDER), ("focus", FOCUS)])
    # The collapsible section's title: flat, in the section-title font.
    style.configure("Toggle.TButton", background=SURFACE_0, bordercolor=SURFACE_0, lightcolor=SURFACE_0,
                    darkcolor=SURFACE_0, font=f["h3"], padding=(0, 0), anchor="w")
    style.map("Toggle.TButton", background=[("active", SURFACE_2)], lightcolor=[("active", SURFACE_2)],
              darkcolor=[("active", SURFACE_2)], bordercolor=[("focus", FOCUS)])
    return style
