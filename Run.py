"""Double-click launcher: analyse one video, a batch folder or a study folder, and open the report.

Run it with ``Run.bat`` (Windows) or ``python Run.py``. It asks for a video
file, an acquisition folder, a batch folder (several recordings) or a study
folder; for videos, which channel is voltage, calcium or a transmission
reference (remembered for next time) and the analysis options; then where to
save the results. It shows the ROI proposal in a window, runs the analysis
and opens the HTML report. The flow lives in ``transientkit.launcher.run``; this
file only draws the dialogs (``TkUI``).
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
from tkinter import filedialog, messagebox, ttk  # noqa: E402

from transientkit import launcher as L  # noqa: E402

ROLE_LABELS = {"voltage": "voltage", "calcium": "calcium", "reference": "transmission / reference", "ignore": "ignore"}
TITLE = "TransientKit"


def _root() -> tk.Tk:
    root = tk.Tk()
    root.withdraw()
    return root


class TkUI:
    """The dialogs of ``launcher.run`` as Tk windows (the ROI window is matplotlib's)."""

    def __init__(self) -> None:
        self.root: tk.Tk | None = _root()

    def _parent(self) -> tk.Tk:
        if self.root is None:
            self.root = _root()
        return self.root

    # -- questions ----------------------------------------------------------------------------
    def ask_path(self, settings: dict) -> Path | None:
        """A small window: open a file or a folder."""

        root = self._parent()
        choice: dict[str, Path | None] = {"path": None}
        start = settings.get("last_folder") or str(Path.home())
        win = tk.Toplevel(root)
        win.title(f"{TITLE} — what to analyse")
        ttk.Label(win, text=L.FIRST_SCREEN, padding=12, justify="left").pack(anchor="w")

        def pick(folder: bool) -> None:
            value = filedialog.askdirectory(parent=win, initialdir=start) if folder else \
                filedialog.askopenfilename(parent=win, initialdir=start, filetypes=[
                    ("Recordings", "*.raw *.tif *.tiff *.lif *.npy"), ("All files", "*.*")])
            if value:
                choice["path"] = Path(value)
                win.destroy()

        row = ttk.Frame(win, padding=10)
        row.pack()
        ttk.Button(row, text="Open a video file…", command=lambda: pick(False)).pack(side="left", padx=6)
        ttk.Button(row, text="Open a folder (acquisition, batch or study)…", command=lambda: pick(True)).pack(side="left", padx=6)
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=6)
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        win.grab_set()
        root.wait_window(win)
        return choice["path"]

    def choose_series(self, rows: list[dict]) -> str | None:
        root = self._parent()
        result: dict[str, str | None] = {"series": None}
        win = tk.Toplevel(root)
        win.title("Choose the series")
        ttk.Label(win, text="This .lif file holds several series. Choose one\n"
                            "(to analyse all of them, choose the folder that holds the .lif file instead):",
                  padding=8).pack()
        box = tk.Listbox(win, width=80, height=min(20, len(rows)))
        for row in rows:
            box.insert("end", f"{row['name']} — {row['description']}" + ("" if row["usable"] else "  (not a video)"))
        box.pack(padx=10, pady=4)

        def ok(_event=None) -> None:
            selection = box.curselection()
            if selection:
                result["series"] = rows[selection[0]]["name"]
                win.destroy()

        box.bind("<Double-Button-1>", ok)
        ttk.Button(win, text="OK", command=ok).pack(pady=8)
        win.grab_set()
        root.wait_window(win)
        return result["series"]

    def options(self, info: L.Inspection, settings: dict, batch_count: int | None = None) -> dict | None:
        """Roles of the channels, frame period if needed, pulses, window, ROI, binning (and ROI review in a batch)."""

        root = self._parent()
        answer: dict[str, object] = {}
        win = tk.Toplevel(root)
        win.title("Analysis options" + (f" — batch of {batch_count} recordings" if batch_count else ""))
        frame = ttk.Frame(win, padding=12)
        frame.pack()
        row = 0
        if batch_count:
            ttk.Label(frame, text=f"These settings apply to all {batch_count} recordings of the folder "
                                  "(channels are matched by name).", foreground="#0a5a9c").grid(
                row=row, column=0, columnspan=3, sticky="w", pady=(0, 8))
            row += 1
        ttk.Label(frame, text="What does each channel record?", font=("", 10, "bold")).grid(row=row, column=0, columnspan=3, sticky="w")
        roles = L.default_roles(info.channels, settings, info.transmission_like)
        role_vars = {}
        for name in info.channels:
            row += 1
            shape = info.frame_shapes[name]
            hint = "  (looks like transmission)" if info.transmission_like.get(name) else ""
            ttk.Label(frame, text=f"{name}  ({shape[1]}×{shape[0]} px){hint}").grid(row=row, column=0, sticky="w", padx=4)
            var = tk.StringVar(value=ROLE_LABELS[roles[name]])
            ttk.Combobox(frame, textvariable=var, values=list(ROLE_LABELS.values()), state="readonly", width=24).grid(row=row, column=1, sticky="w")
            role_vars[name] = var
        row += 1
        note_var = tk.StringVar()
        ttk.Label(frame, textvariable=note_var, foreground="#a65e00", wraplength=520, justify="left").grid(
            row=row, column=0, columnspan=3, sticky="w", padx=4)
        row += 1
        dt_var = tk.StringVar(value="" if info.dt_ms is None else f"{info.dt_ms:g}")
        ttk.Label(frame, text="Frame period (ms)").grid(row=row, column=0, sticky="w", padx=4, pady=(10, 0))
        dt_entry = ttk.Entry(frame, textvariable=dt_var, width=12)
        dt_entry.grid(row=row, column=1, sticky="w", pady=(10, 0))
        if not info.needs_dt:
            dt_entry.state(["disabled"])
            ttk.Label(frame, text="(from the file)").grid(row=row, column=2, sticky="w", pady=(10, 0))
        row += 1
        ttk.Label(frame, text="Stimulus pulses").grid(row=row, column=0, sticky="w", padx=4, pady=(10, 0))
        pulse_var = tk.StringVar(value="auto" if info.has_pulses else "none")
        csv_var = tk.StringVar(value="")
        pulse_box = ttk.Frame(frame)
        pulse_box.grid(row=row, column=1, columnspan=2, sticky="w", pady=(10, 0))
        found = "found" if info.has_pulses else "none found"
        ttk.Radiobutton(pulse_box, text=f"from the recording ({found}{' in the first one' if batch_count else ''})",
                        variable=pulse_var, value="auto").pack(anchor="w")
        ttk.Radiobutton(pulse_box, text="none (unpaced)", variable=pulse_var, value="none").pack(anchor="w")
        csv_row = ttk.Frame(pulse_box)
        csv_row.pack(anchor="w")
        ttk.Radiobutton(csv_row, text="CSV of pulse times (ms):", variable=pulse_var, value="csv").pack(side="left")

        def pick_csv() -> None:
            value = filedialog.askopenfilename(parent=win, filetypes=[("CSV", "*.csv *.txt"), ("All files", "*.*")])
            if value:
                csv_var.set(value)
                pulse_var.set("csv")

        ttk.Button(csv_row, text="Choose…", command=pick_csv).pack(side="left")
        ttk.Label(pulse_box, textvariable=csv_var, foreground="#555").pack(anchor="w")
        row += 1
        ttk.Label(frame, text="Analysis window (ms, optional)").grid(row=row, column=0, sticky="w", padx=4, pady=(10, 0))
        window_box = ttk.Frame(frame)
        window_box.grid(row=row, column=1, columnspan=2, sticky="w", pady=(10, 0))
        start_var, end_var = tk.StringVar(), tk.StringVar()
        ttk.Label(window_box, text="from").pack(side="left")
        ttk.Entry(window_box, textvariable=start_var, width=10).pack(side="left", padx=4)
        ttk.Label(window_box, text="to").pack(side="left")
        ttk.Entry(window_box, textvariable=end_var, width=10).pack(side="left", padx=4)
        row += 1
        ttk.Label(frame, text="Without pulses, give a window covering only the beating part:\n"
                              "beat detection can fail on noisy voltage traces otherwise.",
                  foreground="#a65e00").grid(row=row, column=0, columnspan=3, sticky="w", padx=4)
        row += 1
        ttk.Label(frame, text="ROI proposal").grid(row=row, column=0, sticky="w", padx=4, pady=(10, 0))
        roi_var = tk.StringVar(value=settings.get("roi", "auto"))
        ttk.Combobox(frame, textvariable=roi_var, values=["auto", "object", "electrodes", "full_frame"],
                     state="readonly", width=14).grid(row=row, column=1, sticky="w", pady=(10, 0))
        ttk.Label(frame, text="(auto: a saved ROI, else the object mask of the reference channel)").grid(
            row=row, column=2, sticky="w", pady=(10, 0))
        row += 1
        review_var = tk.BooleanVar(value=bool(settings.get("review_roi", False)))
        if batch_count:
            ttk.Checkbutton(frame, text="Show each ROI for review before analysing it (otherwise the automatic ROI "
                                        "is used)", variable=review_var).grid(row=row, column=0, columnspan=3,
                                                                             sticky="w", padx=4, pady=(6, 0))
            row += 1
        bin_var = tk.BooleanVar(value=bool(settings.get("binning", 1) == 2))
        ttk.Checkbutton(frame, text="2×2 binning before averaging", variable=bin_var).grid(row=row, column=0, columnspan=2, sticky="w", padx=4, pady=(6, 0))
        row += 1
        error = tk.StringVar()
        ttk.Label(frame, textvariable=error, foreground="#b00020").grid(row=row, column=0, columnspan=3, sticky="w")

        labels = {v: k for k, v in ROLE_LABELS.items()}

        def update_note(*_args) -> None:
            note_var.set(L.roles_note({n: labels[v.get()] for n, v in role_vars.items()}, roi_var.get()))

        for var in list(role_vars.values()) + [roi_var]:
            var.trace_add("write", update_note)
        update_note()

        def ok() -> None:
            try:
                chosen = {name: labels[var.get()] for name, var in role_vars.items()}
                dt_ms = L.parse_float(dt_var.get(), "Frame period", positive=True) if info.needs_dt else None
                if info.needs_dt and dt_ms is None:
                    raise ValueError("Give the frame period in ms")
                window = L.parse_window(start_var.get(), end_var.get())
                arguments = dict(roles=chosen, dt_ms=dt_ms, pulses=pulse_var.get(), pulse_csv=csv_var.get() or None,
                                 window_ms=window, roi=roi_var.get(), binning=2 if bin_var.get() else 1)
                L.build_arguments(Path("."), **arguments)  # validation only
            except ValueError as problem:
                error.set(str(problem))
                return
            answer.update(arguments)
            if batch_count:
                answer["review_roi"] = bool(review_var.get())
                settings["review_roi"] = answer["review_roi"]
            win.destroy()

        buttons = ttk.Frame(win, padding=(12, 0, 12, 12))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Next", command=ok).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side="right", padx=6)
        win.grab_set()
        root.wait_window(win)
        return answer or None

    def ask_results_folder(self, proposed: Path, why: str) -> Path | None:
        root = self._parent()
        choice: dict[str, Path | None] = {"path": None}
        folder = tk.StringVar(value=str(proposed))
        win = tk.Toplevel(root)
        win.title("Where to save the results")
        frame = ttk.Frame(win, padding=12)
        frame.pack()
        ttk.Label(frame, text="The results (tables, figures, the HTML report and the ROI files) will be saved in a "
                              "new folder inside:", wraplength=560, justify="left").pack(anchor="w")
        ttk.Label(frame, textvariable=folder, font=("", 10, "bold"), wraplength=560).pack(anchor="w", pady=6)
        ttk.Label(frame, text=f"Proposed: {why}.", foreground="#555", wraplength=560, justify="left").pack(anchor="w")

        def other() -> None:
            value = filedialog.askdirectory(parent=win, initialdir=folder.get(), mustexist=False)
            if value:
                folder.set(value)

        def ok() -> None:
            choice["path"] = Path(folder.get())
            win.destroy()

        buttons = ttk.Frame(frame, padding=(0, 10, 0, 0))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Save here and run", command=ok).pack(side="right")
        ttk.Button(buttons, text="Choose another folder…", command=other).pack(side="right", padx=6)
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side="right")
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        win.grab_set()
        root.wait_window(win)
        return choice["path"]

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
