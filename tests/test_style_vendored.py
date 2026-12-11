"""The vendored Estilo Cardiaco style (``src/transientkit/style``, written by ``dev/sync_style.py``).

The byte comparison with the source runs only where the source checkout exists (the owner's machine); the
other checks run everywhere.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sync_style", ROOT / "dev" / "sync_style.py")
sync_style = importlib.util.module_from_spec(spec)
sys.modules["sync_style"] = sync_style
spec.loader.exec_module(sync_style)

from transientkit import style as _style  # noqa: E402

# Check the package actually imported (the source tree, or an installed wheel when src/ is not there).
sync_style.DEST = Path(_style.__file__).resolve().parent


@pytest.mark.skipif(not sync_style.package_dir(sync_style.DEFAULT_SOURCE).is_dir(),
                    reason="estilo_cardiaco source checkout not on this machine")
def test_vendored_files_equal_their_source():
    assert sync_style.differences(sync_style.DEFAULT_SOURCE) == []


def test_source_record_matches_the_files():
    text = (sync_style.DEST / "SOURCE.txt").read_text(encoding="utf-8")
    assert "commit: " in text
    for name in sync_style.FILES:
        digest = hashlib.sha256((sync_style.DEST / name).read_bytes()).hexdigest()
        assert f"  {digest}  {name}" in text, name


def test_packaged_css_is_what_the_tokens_give():
    from transientkit import style

    assert (sync_style.DEST / "styles" / "estilo_cardiaco.css").read_text(encoding="utf-8") == style.css()


def test_fonts_and_licences_are_in_the_package():
    from transientkit import style

    files = style.font_files()
    assert {f.family for f in files} == {"Manrope", "Inter"}
    assert all(f.path.is_file() and f.path.stat().st_size > 50_000 for f in files)
    for name in ("OFL-Inter.txt", "OFL-Manrope.txt", "FONTS.md"):
        assert (style.FONTS_DIR / name).is_file()


def test_importing_the_style_needs_neither_tkinter_nor_matplotlib():
    import subprocess

    code = ("import sys, transientkit.style as s; s.css(); s.paper_rc(); "
            "print('tkinter' in sys.modules, 'matplotlib' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_window_style_keeps_its_public_names_and_uses_the_tokens():
    from transientkit import style, ui_style

    names = ("SURFACE_0", "SURFACE_1", "SURFACE_2", "BORDER", "BORDER_CONTROL", "INK", "INK_MUTED", "BRAND",
             "BRAND_HOVER", "ON_BRAND", "FOCUS", "WARN_INK", "WARN_BG", "BAD_INK", "BAD_BG", "INFO_INK", "INFO_BG",
             "FAMILY", "SIZE", "SIZE_TITLE", "SIZE_BAR", "font", "set_dpi_awareness", "apply")
    assert all(hasattr(ui_style, n) for n in names)
    light = style.colors("light")
    assert (ui_style.SURFACE_0, ui_style.BRAND, ui_style.INK) == (light["surface-0"], light["brand"], light["ink"])
    assert ui_style.font(9, "bold")[1:] == (9, "bold")
