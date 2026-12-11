"""Tkinter/ttk theme from the tokens, built on ttk's ``clam`` theme.

    import tkinter as tk
    from estilo_cardiaco import enable_dpi_awareness, apply_tk_theme

    enable_dpi_awareness()          # before creating the root, on Windows
    root = tk.Tk()
    apply_tk_theme(root, "light")   # or "dark"

Styles added on top of the standard ones (``TButton``, ``TEntry`` ...):

=======================  ====================================================
``Primary.TButton``      the one main action (Run): ``brand`` / ``on-brand``
``AppBar.TFrame``        the granate bar; ``AppBar.TLabel`` (product name),
                         ``AppBarContext.TLabel`` (right-hand context)
``Title.TLabel``         ``h1``; ``Section.TLabel`` ``h3`` (section titles)
``Field.TLabel``         field labels (``label``, ``ink-muted``)
``Hint.TLabel``          hints and captions (``caption``, ``ink-muted``)
``Code.TLabel``          paths and parameters (``code``)
``Chip.TLabel``          neutral chip; ``Ok.Chip.TLabel``, ``Warn.Chip.TLabel``,
                         ``Bad.Chip.TLabel``, ``Info.Chip.TLabel``
``Card.TFrame``          ``surface-1`` area (cards, the bottom action bar); use
                         ``Card.TLabel``, ``Card.Hint.TLabel``, ``Card.TRadiobutton``
                         ... for widgets placed on it
``Rule.TFrame``          a ``border``-coloured filler (2 px sub-option rule)
=======================  ====================================================

Fonts: Manrope for titles and the app bar, Inter for text (bundled, registered
privately on Windows); Tk has only normal/bold, so Inter "bold" resolves to the
bundled SemiBold (600) and Manrope bold to Bold (700).

ttk cannot round corners, so controls are square (the critique of the window
accepted that). Radio buttons and check buttons keep their native indicator;
the selection is never filled with ``brand``.
"""

from __future__ import annotations

import sys
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import ttk

from .fontfiles import FONTS_DIR
from .tokens import PX_TO_PT, colors, fonts, spacing, type_styles

#: AddFontResourceExW flag: the font is visible to this process only.
FR_PRIVATE = 0x10

_GENERIC = {"system-ui", "ui-monospace", "sans-serif", "monospace", "serif"}

# Fonts the components use besides the named type styles (from bundle.css).
_EXTRA_FONTS = {
    "appbar": ("display", 15, 700),  # .ec-appbar__name
    "button": ("sans", 13, 500),  # .ec-btn
    "tab": ("sans", 13, 600),  # .ec-tab
}


# --- platform helpers ---------------------------------------------------------


def enable_dpi_awareness() -> bool:
    """Make the process DPI aware on Windows so Tk text is sharp (no-op elsewhere).

    Call it before creating the ``Tk`` root. Returns True if the process is DPI aware.
    """
    if sys.platform != "win32":
        return False
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
        return True
    except (AttributeError, OSError):
        pass
    try:
        return bool(ctypes.windll.user32.SetProcessDPIAware())
    except (AttributeError, OSError):
        return False


def _sync_tk_scaling(root: tk.Misc) -> None:
    """After DPI awareness, make Tk's point size match the real screen DPI."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        hdc = user32.GetDC(0)
        dpi = gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
        user32.ReleaseDC(0, hdc)
    except (AttributeError, OSError):
        return
    if dpi > 0:
        root.tk.call("tk", "scaling", dpi / 72.0)


def _set_dark_title_bar(root: tk.Misc, dark: bool) -> None:
    """Dark Windows title bar for the dark theme (Windows 10 2004+; ignored elsewhere)."""
    if sys.platform != "win32" or not isinstance(root, (tk.Tk, tk.Toplevel)):
        return
    import ctypes

    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        value = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (and its pre-20H1 id)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
    except (AttributeError, OSError, tk.TclError):
        pass


_REGISTERED: set[str] = set()


def load_fonts(folder: str | Path | None = None) -> list[str]:
    """Register the ``.ttf``/``.otf`` files of ``folder`` for this process only (Windows).

    ``folder`` defaults to the bundled Manrope and Inter fonts. Uses
    ``AddFontResourceExW(path, FR_PRIVATE)``: nothing is installed system-wide, no admin
    rights are needed. ``apply_tk_theme`` calls it for the bundled fonts; call it
    yourself only for other fonts. Returns the paths registered by this process so far
    from ``folder`` (empty on other platforms or if registration failed).
    """
    folder = FONTS_DIR if folder is None else Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"font folder not found: {folder}")
    files = sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in (".ttf", ".otf"))
    if sys.platform != "win32":
        return []
    import ctypes

    add = ctypes.windll.gdi32.AddFontResourceExW
    add.argtypes = [ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
    for path in files:
        if path not in _REGISTERED and add(path, FR_PRIVATE, None) > 0:
            _REGISTERED.add(path)
    return [p for p in files if p in _REGISTERED]


# --- fonts --------------------------------------------------------------------


def _points(px: float) -> int:
    """CSS px to whole Tk points (Tk 8.6 font sizes are integers), half up."""
    return int(px * PX_TO_PT + 0.5)


def _resolve_family(root: tk.Misc, token: str) -> str:
    available = set(tkfont.families(root))
    for name in fonts()[token]:
        if name not in _GENERIC and name in available:
            return name
    return tkfont.nametofont("TkDefaultFont", root=root).actual("family")


def tk_fonts(root: tk.Misc) -> dict[str, tkfont.Font]:
    """Named Tk fonts for each type style (``EcBody``, ``EcH3`` ...), created or updated.

    Families follow the token stacks: Manrope/Inter if available (bundled, registered by
    ``apply_tk_theme`` / ``load_fonts``), otherwise Segoe UI. Sizes are the token px in points (12 px = 9 pt).
    """
    specs = {name: (s["family"], s["size_px"], s["weight"]) for name, s in type_styles().items()}
    specs.update(_EXTRA_FONTS)
    families = {token: _resolve_family(root, token) for token in fonts()}
    # A tkinter Font created here deletes its Tk font when garbage-collected, so the
    # objects live on the interpreter's root and are reused by later calls.
    holder = root._root()
    out: dict[str, tkfont.Font] = getattr(holder, "_estilo_cardiaco_fonts", {})
    for name, (family, size_px, weight) in specs.items():
        tk_name = "Ec" + "".join(part.capitalize() for part in name.split("-"))
        options = {
            "family": families[family],
            "size": _points(size_px),
            "weight": "bold" if weight >= 600 else "normal",
        }
        if name in out:
            out[name].configure(**options)
            continue
        try:
            font = tkfont.nametofont(tk_name, root=root)
            font.configure(**options)
        except tk.TclError:
            font = tkfont.Font(root=root, name=tk_name, **options)
        out[name] = font
    holder._estilo_cardiaco_fonts = out
    return dict(out)


# --- theme --------------------------------------------------------------------


def _px(root: tk.Misc, px: float) -> int:
    """Token px as screen pixels at the current Tk scaling (1 CSS px = 0.75 pt)."""
    return max(1, root.winfo_pixels(f"{px * PX_TO_PT}p"))


def _solid_image(root: tk.Misc, color: str, width: int, height: int) -> tk.PhotoImage:
    img = tk.PhotoImage(master=root, width=width, height=height)
    img.put(color, to=(0, 0, width, height))
    return img


def apply_tk_theme(root: tk.Misc, theme: str = "light", bundled_fonts: bool = True) -> ttk.Style:
    """Apply the Estilo Cardiaco ttk theme to ``root`` (``"light"`` or ``"dark"``).

    Builds on ``clam``. With ``bundled_fonts`` (default) the bundled Manrope (titles,
    app bar) and Inter (text) are registered privately on Windows first; elsewhere,
    or if that fails, the token stacks fall back to Segoe UI / the Tk default. Call it again to switch themes; already-created Combobox
    drop-down lists keep the old colours. Returns the ``ttk.Style``.
    """
    c = colors(theme)
    if enable_dpi_awareness():
        _sync_tk_scaling(root)
    if bundled_fonts:
        try:  # Manrope and Inter; on failure the stacks fall back to Segoe UI.
            load_fonts()
        except (OSError, AttributeError):
            pass
    f = tk_fonts(root)
    sp = {k: _px(root, v) for k, v in spacing().items()}
    px = lambda v: _px(root, v)  # noqa: E731

    style = ttk.Style(root)
    style.theme_use("clam")
    s0, s1, s2 = c["surface-0"], c["surface-1"], c["surface-2"]
    ink, muted = c["ink"], c["ink-muted"]

    # Root window and defaults for every ttk widget.
    for name, font in (("TkDefaultFont", f["body-small"]), ("TkTextFont", f["body-small"]),
                       ("TkHeadingFont", f["label"]), ("TkFixedFont", f["code"])):
        try:
            tkfont.nametofont(name, root=root).configure(**font.actual())
        except tk.TclError:
            pass
    if isinstance(root, (tk.Tk, tk.Toplevel)):
        root.configure(background=s0)
    style.configure(
        ".",
        background=s0, foreground=ink, fieldbackground=s1, troughcolor=s2,
        bordercolor=c["border-control"], lightcolor=s0, darkcolor=s0,
        focuscolor=c["focus"], selectbackground=c["brand-tint"], selectforeground=ink,
        insertcolor=ink, arrowcolor=ink, font=f["body-small"],
    )
    style.map(".", foreground=[("disabled", muted)])

    # Frames and labels.
    style.configure("TFrame", background=s0)
    style.configure("Card.TFrame", background=s1)
    style.configure("Rule.TFrame", background=c["border"])
    style.configure("TSeparator", background=c["border"], bordercolor=c["border"],
                    lightcolor=c["border"], darkcolor=c["border"])
    style.configure("TLabel", background=s0, foreground=ink, font=f["body-small"])
    style.configure("Title.TLabel", font=f["h1"])
    style.configure("Section.TLabel", font=f["h3"])
    style.configure("Field.TLabel", foreground=muted, font=f["label"])
    style.configure("Hint.TLabel", foreground=muted, font=f["caption"])
    style.configure("Code.TLabel", font=f["code"])
    style.configure("Numeric.TLabel", font=f["numeric"])
    for base in ("TLabel", "Title.TLabel", "Section.TLabel", "Field.TLabel", "Hint.TLabel", "Code.TLabel", "Numeric.TLabel"):
        style.configure("Card." + base, background=s1)

    # App bar: the granate identity strip.
    style.configure("AppBar.TFrame", background=c["brand"])
    style.configure("AppBar.TLabel", background=c["brand"], foreground=c["on-brand"], font=f["appbar"])
    style.configure("AppBarContext.TLabel", background=c["brand"], foreground=c["on-brand"], font=f["body-small"])

    # Chips: a word on a status background (ttk labels are square; no pill).
    chip_pad = (px(10), px(2))
    style.configure("Chip.TLabel", background=s2, foreground=muted, font=f["label"], padding=chip_pad)
    for kind in ("ok", "warn", "bad", "info"):
        style.configure(f"{kind.capitalize()}.Chip.TLabel", background=c[f"{kind}-bg"], foreground=c[f"{kind}-ink"])

    # Buttons: 32 px high, padding space-3.
    btn_pad = (sp["space-3"], px(6))
    style.configure(
        "TButton", background=s1, foreground=ink, bordercolor=c["border-control"],
        lightcolor=s1, darkcolor=s1, font=f["button"], padding=btn_pad,
        focuscolor=c["focus"], focusthickness=0, anchor="center",
    )
    style.map(
        "TButton",
        background=[("disabled", s2), ("pressed", s2), ("active", s2)],
        lightcolor=[("disabled", s2), ("pressed", s2), ("active", s2)],
        darkcolor=[("disabled", s2), ("pressed", s2), ("active", s2)],
        bordercolor=[("disabled", c["border"]), ("focus", c["focus"])],
        foreground=[("disabled", muted)],
    )
    style.configure(
        "Primary.TButton", background=c["brand"], foreground=c["on-brand"],
        bordercolor=c["brand"], lightcolor=c["brand"], darkcolor=c["brand"],
    )
    style.map(
        "Primary.TButton",
        background=[("disabled", s2), ("pressed", c["brand-hover"]), ("active", c["brand-hover"])],
        lightcolor=[("disabled", s2), ("pressed", c["brand-hover"]), ("active", c["brand-hover"])],
        darkcolor=[("disabled", s2), ("pressed", c["brand-hover"]), ("active", c["brand-hover"])],
        bordercolor=[("disabled", c["border"]), ("focus", c["focus"])],
        foreground=[("disabled", muted)],
    )

    # Text fields: surface-1, border-control outline, focus border in `focus`.
    field_pad = (sp["space-2"], px(5))
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(
            name, fieldbackground=s1, background=s1, foreground=ink, bordercolor=c["border-control"],
            lightcolor=s1, darkcolor=s1, insertcolor=ink, arrowcolor=ink, padding=field_pad,
            selectbackground=c["brand-tint"], selectforeground=ink,
        )
        style.map(
            name,
            bordercolor=[("focus", c["focus"])],
            lightcolor=[("focus", c["focus"])],
            fieldbackground=[("disabled", s2), ("readonly", s1)],
            foreground=[("disabled", muted)],
            background=[("active", s2), ("pressed", s2)],
            selectbackground=[("readonly", "!focus", s1), ("readonly", "focus", c["brand-tint"])],
        )
    style.configure("TCombobox", arrowsize=px(12))
    style.configure("TSpinbox", arrowsize=px(10))
    # The Combobox drop-down is a classic Tk listbox: colour it through the option db.
    for opt, val in (("background", s1), ("foreground", ink), ("selectBackground", c["brand-tint"]),
                     ("selectForeground", ink), ("font", f["body-small"].name), ("borderWidth", 0),
                     ("highlightThickness", 0)):
        root.option_add(f"*TCombobox*Listbox.{opt}", val)

    # Check and radio buttons: native indicator (dot or tick in ink), never brand.
    indicator = px(14)
    for base in ("TCheckbutton", "TRadiobutton"):
        for name, bg in ((base, s0), ("Card." + base, s1)):
            style.configure(
                name, background=bg, foreground=ink, font=f["body-small"],
                indicatorbackground=s1, indicatorforeground=ink, indicatorsize=indicator,
                upperbordercolor=c["border-control"], lowerbordercolor=c["border-control"],
                focuscolor=c["focus"], padding=(px(2), px(2)), indicatormargin=(0, 0, sp["space-2"], 0),
            )
            style.map(
                name,
                background=[("active", bg)],
                indicatorbackground=[("disabled", s2), ("pressed", s2)],
                upperbordercolor=[("focus", c["focus"])],
                lowerbordercolor=[("focus", c["focus"])],
            )

    # Notebook tabs: ink-muted labels; the selected one brand-ink with a 3 px brand underline.
    underline_h = px(3)
    elem = f"EcTab{theme.capitalize()}.underline"
    if elem not in style.element_names():
        images = {
            "off": _solid_image(root, s0, 4, underline_h),
            "on": _solid_image(root, c["brand"], 4, underline_h),
        }
        # Tk elements hold images by name only: keep the Python objects alive.
        store = getattr(root._root(), "_estilo_cardiaco_images", {})
        store[theme] = images
        root._root()._estilo_cardiaco_images = store
        style.element_create(elem, "image", images["off"], ("selected", images["on"]),
                             border=(1, 0), sticky="ew")
    style.configure("TNotebook", background=s0, bordercolor=c["border"], lightcolor=s0, darkcolor=s0,
                    tabmargins=(0, 0, 0, 0), tabposition="nw")
    style.configure("TNotebook.Tab", background=s0, foreground=muted, font=f["tab"],
                    padding=(sp["space-3"], sp["space-2"], sp["space-3"], sp["space-2"] - underline_h),
                    bordercolor=s0, lightcolor=s0, darkcolor=s0)
    style.map("TNotebook.Tab",
              foreground=[("selected", c["brand-ink"]), ("active", ink)],
              background=[("selected", s0), ("active", s0)],
              lightcolor=[("selected", s0)], bordercolor=[("selected", s0)])
    style.layout("TNotebook.Tab", [
        ("Notebook.tab", {"sticky": "nswe", "children": [
            (elem, {"side": "bottom", "sticky": "ew"}),
            ("Notebook.padding", {"side": "top", "sticky": "nswe", "children": [
                ("Notebook.focus", {"side": "top", "sticky": "nswe", "children": [
                    ("Notebook.label", {"side": "top", "sticky": ""}),
                ]}),
            ]}),
        ]}),
    ])

    # Treeview (tables): surface-1 rows, surface-2 headings in label/ink-muted.
    row_h = f["body-small"].metrics("linespace") + 2 * px(6)
    style.configure("Treeview", background=s1, fieldbackground=s1, foreground=ink, bordercolor=c["border"],
                    lightcolor=s1, darkcolor=s1, rowheight=row_h, font=f["body-small"])
    style.map("Treeview", background=[("selected", c["brand-tint"])], foreground=[("selected", ink)])
    style.configure("Treeview.Heading", background=s2, foreground=muted, font=f["label"], relief="flat",
                    bordercolor=c["border"], lightcolor=s2, darkcolor=s2, padding=(sp["space-3"], sp["space-2"]))
    style.map("Treeview.Heading", background=[("active", s2)], foreground=[("active", ink)])

    # Progress bar (bundle.css .ec-progress: brand on surface-2, 6 px).
    style.configure("TProgressbar", troughcolor=s2, background=c["brand"], bordercolor=s2,
                    lightcolor=c["brand"], darkcolor=c["brand"], thickness=px(6))

    # Scrollbars.
    style.configure("TScrollbar", background=s1, troughcolor=s2, bordercolor=c["border"],
                    lightcolor=s1, darkcolor=s1, arrowcolor=muted, gripcount=0)
    style.map("TScrollbar", background=[("active", s2)])

    _set_dark_title_bar(root, theme == "dark")
    return style


__all__ = ["apply_tk_theme", "enable_dpi_awareness", "load_fonts", "tk_fonts", "FR_PRIVATE"]
