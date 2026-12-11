"""The launcher's settings window: one Tk window instead of the chain of dialogs.

From top to bottom: (1) what to analyse (File… / Folder…, the series of a ``.lif`` file, what was found),
(2) channels and region of interest, (3) stimulation and time window, (4) where to save the results, and last,
collapsible, the optional analyses by region; then Cancel and Run (Enter / Esc). The window changes with the
input: nothing chosen, reading, one recording, a ``.lif`` series, a batch folder, a study folder (only the results
folder is asked), or an error shown under the input with Run disabled. Problems are shown under the field they
belong to and keep Run disabled; there are no pop-up dialogs. What the window decides (defaults, checks,
answers) is in ``launcher`` (``read_input``, ``default_values``, ``check_form``, ``form_answers``); this module
only draws it. The progress of the analysis stays in the console (the ROI window is matplotlib's, with its own
loop), so the window closes when Run is pressed.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Callable

from . import __version__
from . import launcher as L
from . import ui_style as S

TITLE = "TransientKit"
ROLE_LABELS = {"voltage": "Voltage", "calcium": "Calcium", "reference": "Transmission / reference (image only)",
               "ignore": "Ignore"}
LABEL_COLUMN = 180   # px of the label column
WRAP = 700           # px of wrapped notes


class SettingsWindow:
    """The window, on a ``Toplevel`` of ``root``. ``answers`` holds ``launcher.form_answers`` after Run, ``None``
    after Cancel. ``read_async=False`` reads the input in the calling thread (tests)."""

    def __init__(self, root: tk.Misc, settings: dict, *, read_async: bool = True, hidden: bool = False,
                 reader: Callable = L.read_input) -> None:
        self.root, self.settings, self.read_async, self.reader = root, settings, read_async, reader
        self.state = L.InputState()
        self.reading = False
        self.answers: dict | None = None
        self.values: dict = L.default_values(self.state, settings)
        self._queue: queue.Queue = queue.Queue()
        self._job = 0
        self._updating = False
        self.win = tk.Toplevel(root)
        if hidden:
            self.win.withdraw()
        self.win.title(f"{TITLE} — settings")
        self.win.configure(background=S.SURFACE_0)
        self.win.columnconfigure(0, weight=1)
        self._build()
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)
        self.win.bind("<Return>", self._enter)
        self.win.bind("<KP_Enter>", self._enter)
        self.win.bind("<Escape>", lambda _e: self.cancel())
        self.win.bind("<Alt-f>", lambda _e: self.pick_file())
        self.win.bind("<Alt-o>", lambda _e: self.pick_folder())
        self.win.bind("<Alt-r>", self._enter)
        self.refresh()

    # -- building ---------------------------------------------------------------------------------------------
    def _build(self) -> None:
        bar = ttk.Frame(self.win, style="Bar.TFrame", padding=(16, 8))
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text=f"{TITLE} {__version__}", style="Bar.TLabel").pack(side="left")
        if self.settings.get("roles") or self.settings.get("last_results"):
            ttk.Label(bar, text="Settings from your last run", style="BarNote.TLabel").pack(side="right")
        # The sections scroll only when the window would not fit the screen (small screens, large text).
        holder = ttk.Frame(self.win)
        holder.grid(row=1, column=0, sticky="nsew")
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        self.win.rowconfigure(1, weight=1)
        self.canvas = tk.Canvas(holder, background=S.SURFACE_0, highlightthickness=0, borderwidth=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.scrollbar.grid_remove()
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        body = ttk.Frame(self.canvas, padding=(16, 4, 16, 8))
        self.canvas.create_window(0, 0, window=body, anchor="nw")
        body.columnconfigure(0, weight=1)
        body.bind("<Configure>", lambda _e: self._fit())
        self.win.bind("<MouseWheel>", self._wheel)
        self.body = body
        self.sections: dict[str, ttk.Frame] = {}
        self.separators: dict[str, ttk.Frame] = {}
        self._build_input(self._section("input", "1", "What to analyse"))
        self._build_channels(self._section("channels", "2", "Channels and region of interest"))
        self._build_stimulation(self._section("stimulation", "3", "Stimulation and time window"))
        self._build_results(self._section("results", "4", "Where to save the results"))
        self._build_regions(self._section("regions", None, None))
        self._build_actions()

    def _section(self, key: str, step: str | None, title: str | None) -> ttk.Frame:
        row = len(self.sections) * 2
        if self.sections:
            line = ttk.Frame(self.body, style="Separator.TFrame", height=1)
            line.grid(row=row - 1, column=0, sticky="ew", pady=(6, 6))
            self.separators[key] = line
        frame = ttk.Frame(self.body)
        frame.grid(row=row, column=0, sticky="ew")
        frame.columnconfigure(0, minsize=LABEL_COLUMN)
        frame.columnconfigure(1, weight=1)
        if title:
            head = ttk.Frame(frame)
            head.grid(row=0, column=0, columnspan=2, sticky="w", pady=(2, 4))
            number = ttk.Label(head, text=step, style="Step.TLabel")
            number.pack(side="left", padx=(0, 8))
            frame.step_label = number  # type: ignore[attr-defined]
            ttk.Label(head, text=title, style="Section.TLabel").pack(side="left")
        self.sections[key] = frame
        frame.next_row = 1  # type: ignore[attr-defined]
        return frame

    def _row(self, section: ttk.Frame, label: str | None) -> ttk.Frame:
        """A field row: the label on the left, a frame for the controls on the right (returned)."""

        row = section.next_row  # type: ignore[attr-defined]
        section.next_row = row + 1  # type: ignore[attr-defined]
        if label:
            ttk.Label(section, text=label, style="Field.TLabel", wraplength=LABEL_COLUMN - 12).grid(
                row=row, column=0, sticky="nw", pady=(5, 2), padx=(0, 12))
        content = ttk.Frame(section)
        content.grid(row=row, column=1, sticky="w", pady=(2, 2))
        content.grid_row = row  # type: ignore[attr-defined]
        return content

    def _note(self, section: ttk.Frame, style: str = "Muted.TLabel", **kwargs) -> ttk.Label:
        """A line in the controls column (help, warning or error); hidden until it has text."""

        row = section.next_row  # type: ignore[attr-defined]
        section.next_row = row + 1  # type: ignore[attr-defined]
        label = ttk.Label(section, style=style, wraplength=WRAP, justify="left", **kwargs)
        label.grid(row=row, column=1, sticky="w", pady=(1, 3))
        label.grid_remove()
        return label

    def _var(self, value) -> tk.Variable:
        var = tk.BooleanVar(value=value) if isinstance(value, bool) else tk.StringVar(value=value)
        var.trace_add("write", lambda *_a: self.refresh())
        return var

    def _build_input(self, sec: ttk.Frame) -> None:
        row = self._row(sec, "File or folder")
        self.path_var = tk.StringVar()
        self.path_entry = ttk.Entry(row, textvariable=self.path_var, width=58, state="readonly")
        self.path_entry.pack(side="left")
        self.file_button = ttk.Button(row, text="File…", underline=0, command=self.pick_file)
        self.file_button.pack(side="left", padx=(8, 0))
        self.folder_button = ttk.Button(row, text="Folder…", underline=1, command=self.pick_folder)
        self.folder_button.pack(side="left", padx=(6, 0))
        self.series_row = self._row(sec, "Series")
        self.series_var = tk.StringVar()
        self.series_box = ttk.Combobox(self.series_row, textvariable=self.series_var, state="readonly", width=74)
        self.series_box.pack(side="left")
        self.series_box.bind("<<ComboboxSelected>>", lambda _e: self._series_chosen())
        self.series_label = sec.grid_slaves(row=self.series_row.grid_row, column=0)[0]
        found = self._row(sec, "Found")
        self.found_var = tk.StringVar()
        self.found_label = ttk.Label(found, textvariable=self.found_var, style="Muted.TLabel", wraplength=WRAP,
                                     justify="left")
        self.found_label.pack(side="left")
        self.first_screen = self._note(sec, "Muted.TLabel", text=L.FIRST_SCREEN)
        self.input_error = self._note(sec, "Error.TLabel")
        self.study_note = self._note(sec, "Info.TLabel", text="ⓘ " + L.STUDY_NOTE)

    def _build_channels(self, sec: ttk.Frame) -> None:
        ttk.Label(sec, text="What does each channel record?", style="Field.TLabel").grid(
            row=sec.next_row, column=0, columnspan=2, sticky="w", pady=(2, 2))  # type: ignore[attr-defined]
        sec.next_row += 1  # type: ignore[attr-defined]
        self.roles_frame = ttk.Frame(sec)
        self.roles_frame.grid(row=sec.next_row, column=0, columnspan=2, sticky="w")  # type: ignore[attr-defined]
        sec.next_row += 1  # type: ignore[attr-defined]
        self.role_vars: dict[str, tk.StringVar] = {}
        self.roles_note = self._note(sec, "Warn.TLabel")
        self.roles_error = self._note(sec, "Error.TLabel")
        row = self._row(sec, "Frame period (ms)")
        self.dt_var = self._var("")
        self.dt_entry = ttk.Entry(row, textvariable=self.dt_var, width=10)
        self.dt_entry.pack(side="left")
        self.dt_hint = ttk.Label(row, style="Muted.TLabel")
        self.dt_hint.pack(side="left", padx=(8, 0))
        self.dt_error = self._note(sec, "Error.TLabel")
        row = self._row(sec, "Region of interest")
        self.roi_var = self._var(L.ROI_CHOICES["auto"])
        ttk.Combobox(row, textvariable=self.roi_var, values=list(L.ROI_CHOICES.values()), state="readonly",
                     width=48).pack(side="left")
        row = self._row(sec, None)
        self.review_var = self._var(False)
        self.review_check = ttk.Checkbutton(row, text="Show each ROI before analysing it (to check or redraw)",
                                            variable=self.review_var)
        self.review_check.pack(side="left")
        self.review_row = row
        row = self._row(sec, None)
        self.bin_var = self._var(False)
        ttk.Checkbutton(row, text="Bin 2×2 pixels (less noise, half the resolution)",
                        variable=self.bin_var).pack(side="left")

    def _build_stimulation(self, sec: ttk.Frame) -> None:
        row = self._row(sec, "Stimulus pulses")
        self.pulse_var = self._var("auto")
        self.pulse_auto = ttk.Radiobutton(row, text="From the recording", variable=self.pulse_var, value="auto")
        self.pulse_auto.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(row, text="None: spontaneous beating", variable=self.pulse_var, value="none").grid(
            row=1, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(row, text="From a CSV of pulse times (ms)", variable=self.pulse_var, value="csv").grid(
            row=2, column=0, sticky="w")
        self.csv_button = ttk.Button(row, text="Choose…", command=self.pick_csv)
        self.csv_button.grid(row=2, column=1, sticky="w", padx=(8, 0))
        self.csv_var = self._var("")
        self.csv_label = ttk.Label(row, textvariable=self.csv_var, style="Muted.TLabel", wraplength=WRAP)
        self.csv_label.grid(row=3, column=0, columnspan=2, sticky="w", padx=(24, 0))
        self.pulses_error = self._note(sec, "Error.TLabel")
        row = self._row(sec, "Time window (ms)")
        self.start_var, self.end_var = self._var(""), self._var("")
        ttk.Label(row, text="from").pack(side="left")
        ttk.Entry(row, textvariable=self.start_var, width=10).pack(side="left", padx=(6, 8))
        ttk.Label(row, text="to").pack(side="left")
        ttk.Entry(row, textvariable=self.end_var, width=10).pack(side="left", padx=(6, 8))
        ttk.Label(row, text="empty = whole recording", style="Muted.TLabel").pack(side="left")
        self.window_error = self._note(sec, "Error.TLabel")
        self.no_pulses_note = self._note(sec, "Warn.TLabel", text="⚠ " + L.NO_PULSES_INLINE)

    def _build_results(self, sec: ttk.Frame) -> None:
        row = self._row(sec, "Save in")
        self.results_var = self._var("")
        ttk.Entry(row, textvariable=self.results_var, width=58).pack(side="left")
        ttk.Button(row, text="Change…", command=self.pick_results).pack(side="left", padx=(8, 0))
        self.why = self._note(sec, "Muted.TLabel")
        self.results_error = self._note(sec, "Error.TLabel")

    def _build_regions(self, sec: ttk.Frame) -> None:
        regions = dict(self.settings.get("regions") or {})
        self.regions_open = bool(regions.get("layers", "off") != "off" or regions.get("hotspots"))
        head = ttk.Frame(sec)
        head.grid(row=0, column=0, columnspan=2, sticky="w", pady=(2, 4))
        self.toggle = ttk.Button(head, style="Toggle.TButton", command=self.toggle_regions)
        self.toggle.pack(side="left")
        self.regions_title = ttk.Label(head, style="Muted.TLabel")
        self.regions_title.pack(side="left", padx=(10, 0))
        inner = ttk.Frame(sec)
        inner.grid(row=1, column=0, columnspan=2, sticky="ew")
        inner.columnconfigure(0, minsize=LABEL_COLUMN)
        inner.columnconfigure(1, weight=1)
        inner.next_row = 0  # type: ignore[attr-defined]
        self.regions_inner = inner
        self.regions_batch_note = self._note(inner, "Info.TLabel", text="ⓘ " + L.BATCH_REGIONS_NOTE)
        callout = self._note(inner, "Muted.TLabel", text="They add a Layers and a Hotspots tab to the report. The "
                                                          "main analysis does not change.")
        callout.grid()
        row = self._row(inner, "Split the ROI into")
        self.layers_var = self._var("off")
        for value, text in (("off", "Nothing"), ("concentric", "Rings, from the edge (L1) to the centre"),
                            ("parallel", "Parallel bands (L1 at one end)")):
            ttk.Radiobutton(row, text=text, variable=self.layers_var, value=value).pack(anchor="w")
        row = self._row(inner, "Number of layers")
        self.n_var = self._var("5")
        self.n_spin = ttk.Spinbox(row, from_=2, to=10, increment=1, textvariable=self.n_var, width=5, wrap=False)
        self.n_spin.pack(side="left")
        ttk.Label(row, text="2 to 10", style="Muted.TLabel").pack(side="left", padx=(8, 0))
        self.n_error = self._note(inner, "Error.TLabel")
        self.direction_row = self._row(inner, "Bands run across")
        self.direction_label = inner.grid_slaves(row=self.direction_row.grid_row, column=0)[0]
        self.direction_var = self._var("long_axis")
        ttk.Radiobutton(self.direction_row, text="The long axis of the ROI (automatic)", variable=self.direction_var,
                        value="long_axis").grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Radiobutton(self.direction_row, text="A fixed angle:", variable=self.direction_var,
                        value="manual").grid(row=1, column=0, sticky="w")
        self.angle_var = self._var("0")
        self.angle_entry = ttk.Entry(self.direction_row, textvariable=self.angle_var, width=7)
        self.angle_entry.grid(row=1, column=1, sticky="w", padx=(6, 2))
        ttk.Label(self.direction_row, text="°").grid(row=1, column=2, sticky="w")
        ttk.Label(self.direction_row, text=L.ANGLE_HELP, style="Muted.TLabel").grid(row=1, column=3, sticky="w",
                                                                                     padx=(10, 0))
        self.angle_error = self._note(inner, "Error.TLabel")
        row = self._row(inner, "Hotspots")
        self.hotspots_var = self._var(False)
        self.hotspots_check = ttk.Checkbutton(row, text="Find the two most active areas (H1, H2)",
                                              variable=self.hotspots_var)
        self.hotspots_check.pack(anchor="w")
        ttk.Label(row, text=L.HOTSPOTS_HELP, style="Muted.TLabel", wraplength=WRAP - 40, justify="left").pack(
            anchor="w", padx=(24, 0))
        self.reference_row = self._row(inner, "Reference series")
        self.reference_label = inner.grid_slaves(row=self.reference_row.grid_row, column=0)[0]
        self.reference_vars: dict[str, tk.Variable] = {}

    def _build_actions(self) -> None:
        line = ttk.Frame(self.win, style="Separator.TFrame", height=1)
        line.grid(row=2, column=0, sticky="ew")
        bar = ttk.Frame(self.win, style="Actions.TFrame", padding=(16, 10))
        bar.grid(row=3, column=0, sticky="ew")
        bar.columnconfigure(0, weight=1)
        self.summary_var, self.summary2_var = tk.StringVar(), tk.StringVar()
        ttk.Label(bar, textvariable=self.summary_var, style="Actions.TLabel", wraplength=760,
                  font=S.font(S.SIZE, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(bar, textvariable=self.summary2_var, style="ActionsMuted.TLabel", wraplength=760).grid(
            row=1, column=0, sticky="w")
        self.cancel_button = ttk.Button(bar, text="Cancel", command=self.cancel)
        self.cancel_button.grid(row=0, column=1, rowspan=2, padx=(12, 8))
        self.run_button = ttk.Button(bar, text="Run", underline=0, style="Run.TButton", command=self.run)
        self.run_button.grid(row=0, column=2, rowspan=2)

    # -- the input ----------------------------------------------------------------------------------------
    def _start_folder(self) -> str:
        if self.state.path is not None:
            return str(self.state.path.parent)
        return self.settings.get("last_folder") or str(Path.home())

    def pick_file(self) -> None:
        value = filedialog.askopenfilename(parent=self.win, initialdir=self._start_folder(), filetypes=[
            ("Recordings", "*.raw *.tif *.tiff *.lif *.npy"), ("All files", "*.*")])
        if value:
            self.load(value)

    def pick_folder(self) -> None:
        value = filedialog.askdirectory(parent=self.win, initialdir=self._start_folder())
        if value:
            self.load(value)

    def pick_csv(self) -> None:
        value = filedialog.askopenfilename(parent=self.win, filetypes=[("CSV", "*.csv *.txt"), ("All files", "*.*")])
        if value:
            self.csv_var.set(value)
            self.pulse_var.set("csv")

    def pick_results(self) -> None:
        value = filedialog.askdirectory(parent=self.win, initialdir=self.results_var.get() or self._start_folder(),
                                        mustexist=False)
        if value:
            self.results_var.set(str(Path(value)))

    def _series_chosen(self) -> None:
        index = self.series_box.current()
        if index >= 0 and self.state.series_rows:
            name = self.state.series_rows[index]["name"]
            if name != self.state.series:
                self.load(self.state.path, name)

    def load(self, path, series: str | None = None) -> None:
        """Read the chosen input (in a thread unless ``read_async`` is off) and show what it is."""

        self.path_var.set(str(Path(path)))
        self.reading = True
        self._job += 1
        job = self._job
        self.refresh()
        if not self.read_async:
            self._loaded(job, self.reader(path, series))
            return

        def work() -> None:
            try:
                result = self.reader(path, series)
            except Exception as error:  # read_input catches its own errors; this is a last resort
                result = L.InputState(path=Path(path), kind="unsupported", error=f"{type(error).__name__}: {error}")
            self._queue.put((job, result))

        threading.Thread(target=work, daemon=True).start()
        self.win.after(50, self._poll)

    def _poll(self) -> None:
        try:
            job, result = self._queue.get_nowait()
        except queue.Empty:
            if self.reading:
                self.win.after(50, self._poll)
            return
        self._loaded(job, result)

    def _loaded(self, job: int, state: L.InputState) -> None:
        if job != self._job:
            return
        self.reading = False
        self.state = state
        defaults = L.default_values(state, self.settings)
        self._updating = True
        try:
            self._roles(state, defaults["roles"])
            self._references(state)
            self.dt_var.set(defaults["dt"])
            self.pulse_var.set(defaults["pulses"])
            self.results_var.set(defaults["results"])
            if not getattr(self, "_initialised", False):  # remembered choices, once; later inputs keep the user's
                self._initialised = True
                self.roi_var.set(L.ROI_CHOICES[defaults["roi"]])
                self.bin_var.set(defaults["binning"])
                self.review_var.set(defaults["review_roi"])
                self.layers_var.set(defaults["layers"])
                self.n_var.set(defaults["n_layers"])
                self.direction_var.set(defaults["direction"])
                self.angle_var.set(defaults["angle"])
                self.hotspots_var.set(defaults["hotspots"])
            rows = state.series_rows
            self.series_box.configure(values=[f"{r['name']} — {r['description']}"
                                              + ("" if r["usable"] else "  (not a video)") for r in rows])
            names = [r["name"] for r in rows]
            if state.series in names:
                self.series_box.current(names.index(state.series))
        finally:
            self._updating = False
        self.refresh()

    def _roles(self, state: L.InputState, roles: dict) -> None:
        for child in self.roles_frame.winfo_children():
            child.destroy()
        self.role_vars = {}
        info = state.info
        if info is None:
            return
        labels = list(ROLE_LABELS.values())
        for row, name in enumerate(info.channels):
            height, width = info.frame_shapes[name]
            ttk.Label(self.roles_frame, text=f"{name} · {width}×{height} px").grid(
                row=row, column=0, sticky="w", padx=(0, 12), pady=1)
            self.roles_frame.columnconfigure(0, minsize=LABEL_COLUMN - 12)
            var = self._var(ROLE_LABELS[roles.get(name, "ignore")])
            ttk.Combobox(self.roles_frame, textvariable=var, values=labels, state="readonly", width=34).grid(
                row=row, column=1, sticky="w", pady=1)
            if info.transmission_like.get(name):
                ttk.Label(self.roles_frame, text="looks like transmission", style="Muted.TLabel").grid(
                    row=row, column=2, sticky="w", padx=(10, 0))
            self.role_vars[name] = var

    def _references(self, state: L.InputState) -> None:
        """One selector per .lif file of a batch: its reference series for the hotspots (first series by default)."""

        for child in self.reference_row.winfo_children():
            child.destroy()
        self.reference_vars = {}
        for row, (name, names, first) in enumerate(L.reference_rows(state)):
            ttk.Label(self.reference_row, text=name).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=1)
            var = self._var(first)
            ttk.Combobox(self.reference_row, textvariable=var, values=names, state="readonly", width=24).grid(
                row=row, column=1, sticky="w", pady=1)
            self.reference_vars[name] = var

    # -- state of every field -----------------------------------------------------------------------------
    def current_values(self) -> dict:
        by_label = {v: k for k, v in ROLE_LABELS.items()}
        roi = {v: k for k, v in L.ROI_CHOICES.items()}.get(self.roi_var.get(), "auto")
        return {
            "roles": {name: by_label.get(var.get(), "ignore") for name, var in self.role_vars.items()},
            "dt": self.dt_var.get(), "pulses": self.pulse_var.get(), "pulse_csv": self.csv_var.get(),
            "start": self.start_var.get(), "end": self.end_var.get(), "roi": roi, "binning": self.bin_var.get(),
            "review_roi": self.review_var.get(), "results": self.results_var.get(),
            "layers": self.layers_var.get(), "n_layers": self.n_var.get(), "direction": self.direction_var.get(),
            "angle": self.angle_var.get(), "hotspots": self.hotspots_var.get(),
            "references": {name: var.get() for name, var in self.reference_vars.items()},
        }

    def problems(self) -> dict[str, str]:
        if self.reading:
            return {"input": "Reading…"}
        return L.check_form(self.state, self.current_values())

    def refresh(self) -> None:
        """Show, hide, enable and disable every part for the current input and values."""

        if self._updating or not hasattr(self, "run_button"):
            return
        state, values = self.state, self.current_values()
        self.values = values
        mode = "reading" if self.reading else state.mode
        problems = self.problems()
        ready = mode in ("single", "batch", "study")
        # 1. input
        self.found_var.set("Reading…" if self.reading else ("" if mode == "error" else state.found()))
        self._show(self.series_row, mode in ("single", "reading") and bool(state.series_rows) and state.kind == "lif")
        self._show(self.series_label, mode in ("single", "reading") and bool(state.series_rows) and state.kind == "lif")
        self._message(self.input_error, "⚠ " + state.error if mode == "error" else "")
        self._show(self.study_note, mode == "study")
        self._show(self.first_screen, mode == "nothing")
        # 2-3: hidden for a study, disabled until an input is read
        for key in ("channels", "stimulation"):
            self._show(self.sections[key], mode != "study")
            self._show(self.separators[key], mode != "study")
            self._enable(self.sections[key], ready and mode != "study")
        self._enable(self.sections["results"], ready)
        self.sections["results"].step_label.configure(text="2" if mode == "study" else "4")  # type: ignore
        self._show(self.sections["regions"], mode != "study")
        self._show(self.separators["regions"], mode != "study")
        info = state.info
        if ready and mode != "study":
            self.dt_entry.state(["!disabled"] if info is not None and info.needs_dt else ["disabled"])
            self.dt_hint.configure(text="not in the file: type it" if info is not None and info.needs_dt
                                   else "from the file")
            found = "found" if info is not None and info.has_pulses else "none found"
            self.pulse_auto.configure(text=f"From the recording ({found}{' in the first one' if mode == 'batch' else ''})")
            self.csv_button.state(["!disabled"])
        self._show(self.review_row, mode == "batch")
        self._show(self.csv_label, bool(values["pulse_csv"]))
        self._message(self.roles_note, ("⚠ " + L.roles_note(values["roles"], values["roi"]))
                      if ready and mode != "study" and L.roles_note(values["roles"], values["roi"]) else "")
        no_pulses = values["pulses"] == "none" or (values["pulses"] == "auto" and info is not None and not info.has_pulses)
        window_empty = not values["start"].strip() and not values["end"].strip()
        self._show(self.no_pulses_note, ready and mode != "study" and no_pulses and window_empty)
        for name, label in (("roles", self.roles_error), ("dt", self.dt_error), ("pulses", self.pulses_error),
                            ("window", self.window_error), ("results", self.results_error),
                            ("n_layers", self.n_error), ("angle", self.angle_error)):
            self._message(label, ("⚠ " + problems[name]) if ready and name in problems else "")
        self._message(self.why, f"Proposed: {state.why}. A new folder with the date and time is made inside; "
                                "nothing is overwritten." if ready and state.why else "")
        # regions: last, collapsible; one recording or a batch (a study reads them from experiment.yaml)
        allowed = ready and L.regions_allowed(state)
        self.toggle.configure(text=("▾" if self.regions_open else "▸") + "  Extra analyses by region")
        self.regions_title.configure(text=L.regions_title(state, values) if ready else "optional")
        self._show(self.regions_inner, self.regions_open)
        self._show(self.regions_batch_note, mode == "batch")
        self._enable(self.regions_inner, allowed)
        if allowed:
            layers = values["layers"]
            self.n_spin.state(["!disabled"] if layers != "off" else ["disabled"])
            parallel = layers == "parallel"
            self._show(self.direction_row, parallel)
            self._show(self.direction_label, parallel)
            self.angle_entry.state(["!disabled"] if values["direction"] == "manual" else ["disabled"])
            self.hotspots_check.state(["!disabled"] if L.hotspots_allowed(values) else ["disabled"])
        else:
            self._show(self.direction_row, values["layers"] == "parallel")
            self._show(self.direction_label, values["layers"] == "parallel")
        references = allowed and mode == "batch" and bool(values["hotspots"]) and L.hotspots_allowed(values) \
            and bool(self.reference_vars)
        self._show(self.reference_row, references)
        self._show(self.reference_label, references)
        if not allowed or values["layers"] != "parallel" or values["direction"] != "manual":
            self._message(self.angle_error, "")
        # actions
        head, tail = L.run_summary(state, values) if ready else ("", "")
        self.summary_var.set(head)
        self.summary2_var.set(tail)
        self.run_button.state(["!disabled"] if ready and not problems else ["disabled"])
        busy = ["disabled"] if self.reading else ["!disabled"]
        self.file_button.state(busy)
        self.folder_button.state(busy)
        self.series_box.state(busy)

    def _fit(self) -> None:
        """Size the scroll area to the sections, up to the height the screen leaves."""

        width, height = self.body.winfo_reqwidth(), self.body.winfo_reqheight()
        room = max(300, self.win.winfo_screenheight() - self._chrome_height())
        self.canvas.configure(width=width, height=min(height, room), scrollregion=(0, 0, width, height))
        self._show(self.scrollbar, height > room)

    def _chrome_height(self) -> int:
        """Top bar, action bar, title bar and taskbar, in screen pixels (a generous estimate)."""

        scale = max(1.0, float(self.win.winfo_fpixels("1i")) / 96.0)
        return int(260 * scale)

    def _wheel(self, event) -> None:
        if self.scrollbar.winfo_ismapped():
            self.canvas.yview_scroll(int(-event.delta / 120) or (-1 if event.delta > 0 else 1), "units")

    @staticmethod
    def _show(widget: tk.Misc, visible: bool) -> None:
        if visible:
            widget.grid()
        else:
            widget.grid_remove()

    def _message(self, label: ttk.Label, text: str) -> None:
        label.configure(text=text)
        self._show(label, bool(text))

    def _enable(self, widget: tk.Misc, enabled: bool) -> None:
        for child in widget.winfo_children():
            if isinstance(child, (ttk.Entry, ttk.Combobox, ttk.Spinbox, ttk.Button, ttk.Radiobutton,
                                  ttk.Checkbutton)) and child is not self.toggle:
                child.state(["!disabled"] if enabled else ["disabled"])
            self._enable(child, enabled)

    # -- closing ------------------------------------------------------------------------------------------
    def toggle_regions(self) -> None:
        self.regions_open = not self.regions_open
        self.refresh()

    def _enter(self, _event=None) -> str:
        if self.run_button.instate(["!disabled"]):
            self.run()
        return "break"

    def run(self) -> None:
        if self.run_button.instate(["disabled"]):
            return
        try:
            self.answers = L.form_answers(self.state, self.current_values())
        except ValueError:
            self.refresh()
            return
        self.win.destroy()

    def cancel(self) -> None:
        self.answers = None
        self.win.destroy()


def ask_settings(root: tk.Misc, settings: dict) -> dict | None:
    """Show the window, wait until Run or Cancel, and return the answers (``None`` on Cancel)."""

    window = SettingsWindow(root, settings)
    window.win.grab_set()
    window.win.focus_set()
    root.wait_window(window.win)
    return window.answers
