"""Double-click launcher: analyse one video, a batch folder or a study folder, and open the report.

Run it with ``Run.bat`` (Windows) or ``python Run.py``. One settings window
asks for everything at once: the video file, acquisition folder, batch folder
(several recordings) or study folder; for videos, which channel is voltage,
calcium or a transmission reference (remembered for next time), the analysis
options and the optional analyses by region; and where to save the results.
After Run it shows the ROI proposal in a window, runs the analysis (the
progress is printed in the console) and opens the HTML report. The flow lives
in ``transientkit.launcher.run`` and the window in
``transientkit.settings_window``; this file only starts them (``TkUI``).
"""

from __future__ import annotations

import sys
import traceback
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if (ROOT / "src" / "transientkit").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

import tkinter as tk  # noqa: E402
from tkinter import messagebox  # noqa: E402

from transientkit import launcher as L  # noqa: E402
from transientkit import ui_style  # noqa: E402
from transientkit.settings_window import ROLE_LABELS, ask_settings  # noqa: E402

TITLE = "TransientKit"


def _root() -> tk.Tk:
    ui_style.set_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    ui_style.apply(root)
    return root


class TkUI:
    """The settings window and the messages of ``launcher.run`` (the ROI window is matplotlib's)."""

    def __init__(self) -> None:
        self.root: tk.Tk | None = _root()

    def _parent(self) -> tk.Tk:
        if self.root is None:
            self.root = _root()
        return self.root

    def settings(self, settings: dict) -> dict | None:
        return ask_settings(self._parent(), settings)

    # -- running ------------------------------------------------------------------------------
    def before_analysis(self) -> None:
        if self.root is not None:
            self.root.destroy()  # the ROI window is a matplotlib window with its own loop
            self.root = None
        import matplotlib
        matplotlib.use("TkAgg")

    def roi_chooser(self):
        from transientkit.roi_window import choose_roi

        def chooser(image, proposal, label, um_per_px, sources=None):
            print(f"ROI window open for {label}: accept, edit or draw, then press Enter or 'Accept'.", flush=True)
            return choose_roi(image, proposal, um_per_px=um_per_px, title=f"ROI — {label}", sources=sources)

        return chooser

    def progress(self, message: str) -> None:
        print(message, flush=True)

    def _message(self, show, message: str) -> None:
        root = self._parent()
        show(TITLE, message, parent=root)

    def info(self, message: str) -> None:
        self._message(messagebox.showinfo, message)

    def warning(self, message: str) -> None:
        self._message(messagebox.showwarning, message)

    def error(self, message: str) -> None:
        self._message(messagebox.showerror, message)

    def open_report(self, path: Path) -> None:
        webbrowser.open(Path(path).resolve().as_uri())


def main() -> int:
    ui = TkUI()
    try:
        return L.run(ui)
    finally:
        if ui.root is not None:
            ui.root.destroy()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # show the problem to a user who double-clicked
        traceback.print_exc()
        try:
            root = _root()
            messagebox.showerror(TITLE, f"{type(error).__name__}: {error}", parent=root)
            root.destroy()
        except Exception:
            pass
        sys.exit(1)
