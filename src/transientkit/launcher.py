"""The launcher's logic, without any window (``settings_window`` draws it, ``Run.py`` starts it).

It decides what a chosen path is (one recording, a batch folder or a study
folder), what the settings window shows and refuses, where the results may
go, remembers the user's answers in a small settings file, and runs the
analysis. ``run(ui)`` is the whole double-click flow; ``ui`` provides the
settings window and the messages (``Run.py``'s Tk window, or a stand-in in the
tests), so every step can be tested without a display.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence

import numpy as np

from .readers import list_lif_series, open_recording, recording_kind
from .video import MEASURED, ROLES

FIRST_SCREEN = (
    "Choose what to analyse:\n\n"
    "\u2022  one video file (.raw or .tif with its .json, .lif, multipage .tif, .npy);\n"
    "\u2022  one acquisition folder (BV Workbench / MiCAM);\n"
    "\u2022  a batch folder: a folder with several recordings. Each one is analysed with the same settings "
    "and gets its own page, plus an index page of all of them;\n"
    "\u2022  a study folder: a folder with samples.csv and experiment.yaml (groups, conditions, statistics; "
    "see the README)."
)
FOLDER_MESSAGE = (
    "This folder holds no recording and is not a study. A batch folder holds recordings (BV Workbench "
    "acquisition folders or exports, .lif, multipage .tif or .npy files); a study folder holds samples.csv "
    "(one row per recording x channel), experiment.yaml (groups, conditions, metrics) and optionally "
    "decisions/; see the README."
)
UNSUPPORTED_MESSAGE = (
    "This file type is not supported. Choose a BV Workbench / MiCAM video (.raw or .tif with its .json), "
    "an acquisition folder, a Leica .lif file, a multipage .tif or a .npy stack."
)
SETTINGS_ENV = "TRANSIENTKIT_SETTINGS"
_LEGACY_NAME = "om" + "_engine"  # the package name before the rename; only used to find old launcher settings
LEGACY_SETTINGS_ENV = _LEGACY_NAME.upper() + "_SETTINGS"


def classify(path: Path | str) -> str:
    """``video``, ``bv_folder``, ``lif``, ``study_folder`` (a folder with samples.csv), ``batch_folder`` (a folder
    holding recordings), ``folder`` (holding none) or ``unsupported``."""

    path = Path(path)
    if not path.exists():
        return "unsupported"
    if path.is_dir() and (path / "samples.csv").is_file():
        return "study_folder"
    kind = recording_kind(path)
    if kind == "bv_folder":
        return "batch_folder" if _several_flat_exports(path) else "bv_folder"
    if kind == "lif":
        return "lif"
    if kind in {"bv_video", "tiff", "npy"}:
        return "video"
    if path.is_dir():
        return "batch_folder" if _holds_recordings(path) else "folder"
    return "unsupported"


def _several_flat_exports(folder: Path) -> bool:
    """A folder of BV flat exports (``<stem>_<CH>`` files of two recordings or more) rather than one acquisition."""

    from .readers.bv import folder_channels

    names = list(folder_channels(folder))
    stems = {name.rpartition("_")[0].casefold() for name in names}
    return bool(names) and all("_" in name for name in names) and len(stems) >= 2


def _holds_recordings(folder: Path) -> bool:
    from .batch import _skipped_folder

    try:
        for entry in folder.iterdir():
            if entry.is_dir():
                if not _skipped_folder(entry) and recording_kind(entry) == "bv_folder":
                    return True
            elif recording_kind(entry) in {"bv_video", "lif", "tiff", "npy"}:
                return True
    except OSError:
        return False
    return False


def settings_path() -> Path:
    if os.environ.get(SETTINGS_ENV):
        return Path(os.environ[SETTINGS_ENV])
    if os.environ.get(LEGACY_SETTINGS_ENV):
        return Path(os.environ[LEGACY_SETTINGS_ENV])
    base = os.environ.get("APPDATA")
    return (Path(base) / "transientkit" if base else Path.home() / ".transientkit") / "launcher_settings.json"


def legacy_settings_path() -> Path:
    """Where the settings were kept under the previous package name (read once, never written)."""
    base = os.environ.get("APPDATA")
    return (Path(base) / _LEGACY_NAME if base else Path.home() / ("." + _LEGACY_NAME)) / "launcher_settings.json"


def load_settings(path: Path | None = None) -> dict:
    explicit = path is not None
    path = Path(path) if path else settings_path()
    candidates = [path]
    if not explicit and not path.exists() and not os.environ.get(SETTINGS_ENV) and not os.environ.get(LEGACY_SETTINGS_ENV):
        candidates.append(legacy_settings_path())  # keep the answers remembered under the old name
    for candidate in candidates:
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            continue
    return {}


def save_settings(settings: Mapping, path: Path | None = None) -> Path:
    path = Path(path) if path else settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(settings), indent=1) + "\n", encoding="utf-8")
    return path


def looks_like_transmission(image: np.ndarray) -> bool:
    """Whether a channel's image looks like transmission / bright field rather than fluorescence.

    Fluorescence shows a bright object on a dark background; transmission a
    dark object on a bright background. The rule: the median of the image
    border lies in the upper half of the image's 1-99 percentile range.
    """

    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or min(image.shape) < 4 or not np.isfinite(image).all():
        return False
    low, high = np.percentile(image, [1, 99])
    if high - low <= 0:
        return False
    width = max(1, min(image.shape) // 32)
    border = np.concatenate([image[:width].ravel(), image[-width:].ravel(),
                             image[:, :width].ravel(), image[:, -width:].ravel()])
    return bool((np.median(border) - low) / (high - low) >= 0.5)


def sample_image(channel, n_frames: int = 12) -> np.ndarray:
    """Mean of up to ``n_frames`` evenly spaced frames (the last frame excluded): a quick look at a channel."""

    usable = max(1, channel.n_frames - 1)
    indices = np.unique(np.linspace(0, usable - 1, min(usable, n_frames)).astype(int))
    return np.mean(np.stack([channel.frames(int(i), int(i) + 1)[0] for i in indices]).astype(float), axis=0)


def default_roles(channel_names: list[str], settings: Mapping | None = None,
                  transmission_like: Mapping[str, bool] | None = None) -> dict[str, str]:
    """Roles remembered for these channel names, else a first guess the user confirms.

    The guess: a name that says transmission/bright field → ``reference``;
    otherwise the first channel ``voltage``, the second ``calcium``, the rest
    ``ignore``. With three channels or more, a channel whose image looks like
    transmission (``transmission_like``, see ``looks_like_transmission``) is
    proposed as ``reference`` before voltage and calcium are given out, and
    a remembered ``ignore`` for it becomes ``reference``. With one or two
    channels the image guess is not used (both may be fluorescence filling
    the frame).
    """

    remembered = dict((settings or {}).get("roles", {}))
    looks = dict(transmission_like or {}) if len(channel_names) >= 3 else {}
    roles: dict[str, str] = {}
    measured = iter(("voltage", "calcium"))
    for name in channel_names:
        if remembered.get(name) in ROLES:
            roles[name] = "reference" if remembered[name] == "ignore" and looks.get(name) else remembered[name]
            continue
        folded = name.casefold()
        if looks.get(name) or any(word in folded for word in ("trans", "bright", "bf", "dic", "phase")):
            roles[name] = "reference"
        else:
            roles[name] = next(measured, "ignore")
    return roles


def roles_note(roles: Mapping[str, str], roi: str) -> str:
    """What the options dialog says under the channel roles (empty when there is nothing to say)."""

    if roi in ("auto", "object") and "reference" not in roles.values():
        return ("No channel is set as transmission / reference: the automatic ROI will be the full frame, "
                "because the object mask is found on the reference image. Set the transmission channel as "
                "reference, or choose it later in the ROI window (Reference button).")
    return ""


def remember(settings: dict, *, roles: Mapping[str, str] | None = None, folder: Path | None = None,
             **options) -> dict:
    if roles:
        settings.setdefault("roles", {}).update(dict(roles))
    if folder is not None:
        settings["last_folder"] = str(folder)
    for key, value in options.items():
        settings[key] = value
    return settings


def parse_float(text: str | None, name: str, *, positive: bool = False) -> float | None:
    text = (text or "").strip().replace(",", ".")
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name}: '{text}' is not a number") from None
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def parse_window(start_text: str | None, end_text: str | None) -> tuple[float | None, float | None] | None:
    """Analysis window in ms from two text boxes; ``None`` when both are empty."""

    start = parse_float(start_text, "Window start (ms)")
    end = parse_float(end_text, "Window end (ms)")
    if start is None and end is None:
        return None
    if start is not None and start < 0:
        raise ValueError("Window start must be 0 or more")
    if start is not None and end is not None and end <= start:
        raise ValueError("Window end must be after its start")
    return start, end


@dataclass
class Inspection:
    """What the launcher needs to know to ask its questions."""

    kind: str
    channels: list[str] = field(default_factory=list)
    frame_shapes: dict[str, tuple[int, int]] = field(default_factory=dict)
    n_frames: int = 0
    dt_ms: float | None = None
    needs_dt: bool = False
    um_per_px: float | None = None
    has_pulses: bool = False
    pulse_source: str = ""
    warnings: list[str] = field(default_factory=list)
    transmission_like: dict[str, bool] = field(default_factory=dict)
    stem: str = ""


def lif_series_rows(path: Path) -> list[dict]:
    """One row per LIF series for the chooser: name and a readable description."""

    rows = []
    for info in list_lif_series(path):
        fps = info.get("frame_rate_hz")
        um = info.get("um_per_px")
        desc = (f"{info['n_frames']} frames, {len(info['channels'])} channels, {info['width']}×{info['height']} px"
                + (f", {fps:.2f} fps" if fps else ", no time axis") + (f", {um:.2f} µm/px" if um else ""))
        rows.append({"name": info["name"], "description": desc, "usable": bool(fps) and info["n_frames"] > 3})
    return rows


def inspect(path: Path | str, series: str | None = None, dt_ms: float | None = None) -> Inspection:
    """Open the recording briefly to list its channels and what it states."""

    path = Path(path)
    kind = classify(path)
    needs_dt = False
    try:
        recording = open_recording(path, series=series, dt_ms=dt_ms)
    except ValueError as error:
        if "dt_ms" not in str(error):
            raise
        needs_dt = True
        recording = open_recording(path, series=series, dt_ms=1.0)
    with recording:
        looks = {}
        for name, channel in recording.channels.items():
            try:
                looks[name] = looks_like_transmission(sample_image(channel))
            except Exception:  # a quick look only; never stops the launcher
                looks[name] = False
        return Inspection(
            kind=kind, channels=list(recording.channels), transmission_like=looks, stem=recording.stem,
            frame_shapes={n: c.frame_shape for n, c in recording.channels.items()},
            n_frames=min(c.n_frames for c in recording.channels.values()),
            dt_ms=None if needs_dt else recording.dt_ms, needs_dt=needs_dt, um_per_px=recording.um_per_px,
            has_pulses=recording.pulses_ms is not None and len(recording.pulses_ms) > 0,
            pulse_source=recording.pulse_source, warnings=list(recording.warnings),
        )


def build_arguments(path: Path, *, roles: Mapping[str, str], series: str | None = None, dt_ms: float | None = None,
                    pulses: str = "auto", pulse_csv: str | None = None, window_ms=None, roi: str = "auto",
                    binning: int = 1, um_per_px: float | None = None) -> dict:
    """Keyword arguments of ``analyze_video`` from the dialog answers (validated)."""

    if not any(role in ("voltage", "calcium") for role in roles.values()):
        raise ValueError("Choose at least one channel as voltage or calcium")
    if pulses == "csv":
        if not pulse_csv:
            raise ValueError("Choose the CSV file of pulse times")
        pulse_value: object = pulse_csv
    elif pulses in ("auto", "none"):
        pulse_value = "auto" if pulses == "auto" else None
    else:
        raise ValueError(f"Unknown pulse option {pulses!r}")
    if binning not in (1, 2):
        raise ValueError("Binning must be 1 or 2")
    return {"path": Path(path), "channels": dict(roles), "series": series, "dt_ms": dt_ms, "pulses": pulse_value,
            "window_ms": window_ms, "roi": roi, "binning": binning, "um_per_px": um_per_px}


def run_warnings(inspection: Inspection, pulses: str, window_ms) -> list[str]:
    """Warnings to show before running (the same rule as ``analyze_video``)."""

    from .video import NO_PULSES_NO_WINDOW

    no_pulses = pulses == "none" or (pulses == "auto" and not inspection.has_pulses)
    return [NO_PULSES_NO_WINDOW] if no_pulses and window_ms is None else []


def run_study(path: Path | str, progress=print, analyze=None, out_dir: Path | None = None):
    """Analyse a study folder (``analyze`` defaults to ``transientkit.analyze_study``); returns its result."""

    if analyze is None:
        from .study import analyze_study as analyze
    if out_dir is None:
        return analyze(Path(path), progress=progress)
    return analyze(Path(path), out_dir=out_dir, progress=progress)


# --- where the results go ---------------------------------------------------------------

RESULTS_FOLDER_NAME = "transientkit_results"
_DRIVE_REMOTE, _DRIVE_CDROM = 4, 5


def documents_folder() -> Path:
    """The user's Documents folder (Windows' known folder, else ``~/Documents``)."""

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            buffer = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer) == 0 and buffer.value:  # CSIDL_PERSONAL
                return Path(buffer.value)
        except Exception:
            pass
    return Path.home() / "Documents"


def default_results_root() -> Path:
    return documents_folder() / RESULTS_FOLDER_NAME


def _drive_type(path: Path) -> int | None:
    if sys.platform != "win32":
        return None
    text = str(path)
    if text.startswith(("\\\\", "//")):
        return _DRIVE_REMOTE
    anchor = Path(text).anchor
    if not anchor:
        return None
    try:
        import ctypes

        return int(ctypes.windll.kernel32.GetDriveTypeW(anchor))
    except Exception:
        return None


def is_safe_to_write_next_to(input_path: Path | str) -> bool:
    """Whether results may go next to the input, checked without writing anything there.

    Only a folder on a local drive that is not read-only qualifies: network drives (mapped letters or
    ``\\\\server`` paths) and optical drives never do, so shared or archived data are never written to.
    """

    folder = Path(input_path).parent
    if not folder.is_dir() or not os.access(folder, os.W_OK):
        return False
    return _drive_type(folder.resolve()) not in (_DRIVE_REMOTE, _DRIVE_CDROM)


def propose_results_folder(input_path: Path | str) -> tuple[Path, str]:
    """``(folder, why)``: where to propose the results of ``input_path``.

    The folder of the input when it is safe to write there (``is_safe_to_write_next_to``; for a batch or
    study folder, the folder itself), otherwise ``Documents\\transientkit_results``.
    """

    anchor = _input_anchor(Path(input_path))
    if is_safe_to_write_next_to(anchor):
        return anchor.parent, "next to the recording"
    return default_results_root(), ("the recording's folder is on a network or read-only drive, so the results "
                                    "are proposed in your Documents folder")


def _input_anchor(input_path: Path) -> Path:
    """A path whose parent is where results would go "next to" the input."""

    if input_path.is_dir() and classify(input_path) in {"batch_folder", "study_folder", "folder"}:
        return input_path / "_"
    return input_path


def _same_drive(a: Path, b: Path) -> bool:
    try:
        return a.resolve().anchor.casefold() == b.resolve().anchor.casefold()
    except OSError:
        return a.anchor.casefold() == b.anchor.casefold()


def _existing(path: Path) -> Path:
    """``path`` or its nearest existing parent."""

    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def check_results_folder(chosen: Path | str, input_path: Path | str) -> str:
    """Why ``chosen`` cannot hold the results (empty when it can).

    When the input is on a drive where TransientKit does not write next to it (network, read-only, optical),
    no folder of that drive is accepted.
    """

    chosen, input_path = Path(chosen), Path(input_path)
    if chosen.exists() and not chosen.is_dir():
        return f"{chosen} is a file, not a folder."
    anchor = _input_anchor(input_path)
    if not is_safe_to_write_next_to(anchor):
        home = anchor.parent
        try:
            inside = chosen.resolve() == home.resolve() or home.resolve() in chosen.resolve().parents
        except OSError:
            inside = False
        drive = _drive_type(_existing(chosen).resolve())
        if inside or (drive in (_DRIVE_REMOTE, _DRIVE_CDROM) and _same_drive(chosen, input_path)):
            return ("This folder is on the same network or read-only drive as the recording: TransientKit never "
                    "writes there. Choose a folder on another drive (for example in Documents).")
    if not os.access(_existing(chosen), os.W_OK):
        return f"{chosen} cannot be written. Choose another folder."
    return ""


# --- the settings window's model --------------------------------------------------------------
#
# ``settings_window.SettingsWindow`` (Tk) draws one window; everything it decides is here, without a display:
# what the chosen input is (``read_input``), the first values of every field (``default_values``), what is wrong
# with the values (``check_form``, one message per field, shown under that field) and the answers the flow runs
# (``form_answers``).

ROI_CHOICES = {
    "auto": "Automatic: saved ROI, else outline of the object",
    "object": "Outline of the object",
    "electrodes": "Electrodes",
    "full_frame": "Whole frame",
}
NOTHING_CHOSEN = "Choose a file or a folder first."
STUDY_NOTE = ("A study folder brings its own settings (samples.csv, experiment.yaml): only where to save the "
              "results is asked here.")
BATCH_REGIONS_NOTE = ("In a batch every recording gets the same region analyses. Hotspots are found once per "
                      ".lif file, on its reference series (by default its first series with the widest view; choose "
                      "another below), and moved onto its other series by their outlines. Any other recording is its "
                      "own reference.")
NO_PULSES_INLINE = ("Without pulses, give a window that covers only the beating part: beat detection can fail on "
                    "noisy voltage traces otherwise.")
HOTSPOTS_HELP = ("Chosen on the voltage channel: the areas with the largest ΔF/F0 of the mean beat. "
                 "Needs a voltage channel.")
ANGLE_HELP = "0° = vertical bands, left to right"
REGION_DEFAULTS = {"layers": "off", "n_layers": 5, "direction": "long_axis", "angle_deg": 0.0, "hotspots": False}


@dataclass
class InputState:
    """What the chosen path is, for the window. ``mode``: ``nothing``, ``single``, ``batch``, ``study`` or
    ``error`` (``error`` holds the message shown under the input)."""

    path: Path | None = None
    kind: str = "nothing"
    info: Inspection | None = None
    series_rows: list[dict] = field(default_factory=list)
    series: str | None = None
    items: list = field(default_factory=list)
    batch_count: int | None = None
    first_label: str = ""
    error: str = ""
    proposed: Path | None = None
    why: str = ""

    @property
    def mode(self) -> str:
        if self.error:
            return "error"
        if self.kind in ("video", "bv_folder", "lif"):
            return "single"
        if self.kind == "batch_folder":
            return "batch"
        if self.kind == "study_folder":
            return "study"
        return "nothing"

    def found(self) -> str:
        """The "Found" line under the input."""

        if self.mode == "nothing":
            return NOTHING_CHOSEN
        if self.mode == "error":
            return self.error
        if self.mode == "study":
            return "Study folder (samples.csv)"
        if self.mode == "batch":
            n = self.batch_count or 0
            return (f"Batch folder: {n} recording{'s' if n != 1 else ''}. The channels below are read from the "
                    f"first one, {self.first_label}.")
        info = self.info
        what = {"video": "One video", "bv_folder": "One acquisition folder", "lif": "One series of a .lif file"}
        text = what.get(self.kind, "One recording")
        if info is not None:
            frames = f"{info.n_frames} frames"
            period = f"{info.dt_ms:g} ms per frame" if info.dt_ms else "no frame period in the file"
            text += f": {len(info.channels)} channel{'s' if len(info.channels) != 1 else ''}, {frames}, {period}"
        return text + "."


def read_input(path: Path | str | None, series: str | None = None) -> InputState:
    """Open the chosen path briefly (this can take a few seconds) and say what it is.

    A ``.lif`` file gets its list of series and the first usable one unless ``series`` names one.
    """

    if path is None or str(path).strip() == "":
        return InputState()
    path = Path(path)
    kind = classify(path)
    state = InputState(path=path, kind=kind)
    if kind == "folder":
        state.error = FOLDER_MESSAGE
        return state
    if kind == "unsupported":
        state.error = UNSUPPORTED_MESSAGE
        return state
    try:
        state.proposed, state.why = propose_results_folder(path)
        if kind in ("batch_folder", "study_folder") and state.proposed == path:
            state.why = "inside the chosen folder"
        if kind == "study_folder":
            return state
        if kind == "batch_folder":
            from .batch import find_recordings

            state.items = find_recordings(path)
            runnable = [item for item in state.items if item.status == "pending"]
            if not runnable:
                state.error = FOLDER_MESSAGE
                return state
            state.batch_count, state.first_label = len(runnable), runnable[0].label
            state.info = inspect(runnable[0].path, runnable[0].series)
            return state
        if kind == "lif":
            state.series_rows = lif_series_rows(path)
            names = [row["name"] for row in state.series_rows]
            usable = [row["name"] for row in state.series_rows if row["usable"]]
            state.series = series if series in names else (usable or names or [None])[0]
            if state.series is None:
                state.error = "This .lif file holds no series."
                return state
        state.info = inspect(path, state.series)
    except Exception as error:  # shown under the input; the window stays open
        state.error = f"This input cannot be read: {type(error).__name__}: {error}"
    return state


def default_values(state: InputState, settings: Mapping) -> dict:
    """The first value of every field: remembered answers, else the defaults of today's dialogs."""

    info = state.info
    regions = {**REGION_DEFAULTS, **dict(settings.get("regions") or {})}
    values = {
        "roles": default_roles(info.channels, settings, info.transmission_like) if info else {},
        "dt": "" if info is None or info.dt_ms is None else f"{info.dt_ms:g}",
        "pulses": "auto" if info is not None and info.has_pulses else "none",
        "pulse_csv": "",
        "start": "", "end": "",
        "roi": settings.get("roi", "auto") if settings.get("roi", "auto") in ROI_CHOICES else "auto",
        "binning": settings.get("binning", 1) == 2,
        "review_roi": bool(settings.get("review_roi", False)),
        "results": "" if state.proposed is None else str(state.proposed),
        "layers": regions["layers"] if regions["layers"] in ("off", "concentric", "parallel") else "off",
        "n_layers": str(regions["n_layers"]),
        "direction": regions["direction"] if regions["direction"] in ("long_axis", "manual") else "long_axis",
        "angle": f"{float(regions['angle_deg']):g}" if regions.get("angle_deg") is not None else "0",
        "hotspots": bool(regions["hotspots"]),
    }
    return values


def regions_allowed(state: InputState) -> bool:
    """Region analyses are offered for one recording and for a batch (a study takes them from experiment.yaml)."""

    return state.mode in ("single", "batch")


def reference_rows(state: InputState) -> list[tuple[str, list[str], str]]:
    """The reference selectors of a batch: per ``.lif`` file with two video series or more, ``(file name, its video
    series, the series chosen first)``: the one of ``references.csv`` in the folder when it names one, else the
    default reference (``batch.default_reference``: the widest view, D-055)."""

    if state.mode != "batch" or not state.items:
        return []
    from .batch import default_reference

    series: dict[str, list[str]] = {}
    defaults: dict[str, list] = {}
    for item in state.items:
        if item.series is not None and item.status == "pending":
            series.setdefault(item.path.name, []).append(str(item.series))
            defaults.setdefault(item.path.name, []).append(item)
    try:
        from .batch import read_references

        given = {k.casefold(): v for k, v in read_references(state.path).items()}
    except Exception:  # an unreadable references.csv is reported by the batch itself
        given = {}
    rows = []
    for name, names in series.items():
        if len(names) < 2:
            continue
        wanted = given.get(name.casefold()) or given.get(Path(name).stem.casefold())
        first = next((s for s in names if wanted and s.casefold() == wanted.casefold()),
                     str(default_reference(defaults[name]).series))
        rows.append((name, names, first))
    return rows


def hotspots_allowed(values: Mapping) -> bool:
    return "voltage" in dict(values.get("roles") or {}).values()


def check_form(state: InputState, values: Mapping) -> dict[str, str]:
    """``{field: message}`` of what stops the run (empty: Run is enabled). Fields: ``input``, ``roles``, ``dt``,
    ``pulses``, ``window``, ``results``, ``n_layers``, ``angle``."""

    if state.mode == "nothing":
        return {"input": NOTHING_CHOSEN}
    if state.mode == "error":
        return {"input": state.error}
    problems: dict[str, str] = {}
    if state.mode != "study":
        info = state.info
        if not any(role in MEASURED for role in dict(values.get("roles") or {}).values()):
            problems["roles"] = "Choose at least one channel as voltage or calcium."
        if info is not None and info.needs_dt:
            try:
                if parse_float(values.get("dt"), "Frame period", positive=True) is None:
                    problems["dt"] = "The file does not give the frame period: type it in ms."
            except ValueError as error:
                problems["dt"] = str(error)
        if values.get("pulses") == "csv" and not values.get("pulse_csv"):
            problems["pulses"] = "Choose the CSV file of pulse times."
        try:
            parse_window(values.get("start"), values.get("end"))
        except ValueError as error:
            problems["window"] = str(error)
        if regions_allowed(state) and values.get("layers", "off") != "off":
            text = str(values.get("n_layers", "")).strip()
            if not text.isdigit() or not 2 <= int(text) <= 10:
                problems["n_layers"] = "Number of layers: a whole number from 2 to 10."
            if values.get("layers") == "parallel" and values.get("direction") == "manual":
                try:
                    if parse_float(values.get("angle"), "Angle") is None:
                        problems["angle"] = "Type the angle in degrees."
                except ValueError as error:
                    problems["angle"] = str(error)
    results = str(values.get("results") or "").strip()
    if not results:
        problems["results"] = "Choose where to save the results."
    elif state.path is not None:
        problem = check_results_folder(Path(results), state.path)
        if problem:
            problems["results"] = problem
    return problems


def region_arguments(state: InputState, values: Mapping) -> dict:
    """The region keywords of ``analyze_video`` (empty when no region analysis is asked for)."""

    if not regions_allowed(state):
        return {}
    arguments: dict[str, object] = {}
    layers = values.get("layers", "off")
    if layers != "off":
        arguments.update(layers=layers, n_layers=int(str(values["n_layers"]).strip()))
        if layers == "parallel":
            direction = values.get("direction", "long_axis")
            arguments["direction"] = direction
            if direction == "manual":
                arguments["angle_deg"] = parse_float(values.get("angle"), "Angle")
    if values.get("hotspots") and hotspots_allowed(values):
        arguments["hotspots"] = True
        chosen = dict(values.get("references") or {})
        # only the series changed in the window: the others keep their own source (references.csv or the default)
        changed = {name: chosen[name] for name, names, first in reference_rows(state)
                   if chosen.get(name) in names and chosen[name] != first}
        if changed:
            arguments["references"] = changed
    return arguments


def regions_title(state: InputState, values: Mapping) -> str:
    """The summary in the title of the regions section."""

    if not regions_allowed(state):
        return "optional · one recording only"
    parts = []
    layers = values.get("layers", "off")
    n = str(values.get("n_layers", "")).strip()
    if layers == "concentric":
        parts.append(f"{n} rings")
    elif layers == "parallel":
        parts.append(f"{n} parallel bands")
    if values.get("hotspots") and hotspots_allowed(values):
        parts.append("hotspots")
    return "optional · now: " + (", ".join(parts) if parts else "none")


def short_path(path: Path | str, limit: int = 56) -> str:
    """``path`` for one line: the drive, an ellipsis and the last folders when it is longer than ``limit``."""

    path = Path(path)
    text = str(path)
    if len(text) <= limit:
        return text
    parts = path.parts
    for keep in range(len(parts) - 1, 0, -1):
        tail = str(Path(*parts[-keep:]))
        candidate = f"{path.anchor}…{os.sep}{tail}" if path.anchor else f"…{os.sep}{tail}"
        if len(candidate) <= limit or keep == 1:
            return candidate
    return text


def run_summary(state: InputState, values: Mapping) -> tuple[str, str]:
    """Two lines beside Run: what is analysed and where it goes; then in words what will happen."""

    if state.mode in ("nothing", "error"):
        return "", ""
    results = str(values.get("results") or "").strip() or "…"
    if state.mode == "study":
        same = Path(results).resolve() == state.path.resolve()
        target = short_path(Path(results) / ("results_<date and time>" if same else
                                             f"{state.path.name}_results_<date and time>"))
        return f"Study → {target}", "The progress is shown in the console window after you press Run."
    if state.mode == "batch":
        n = state.batch_count or 0
        head = (f"{n} recording{'s' if n != 1 else ''} → "
                f"{short_path(Path(results) / (state.path.name + '_batch_<date and time>'))}")
    else:
        stem = state.info.stem if state.info is not None and state.info.stem else state.path.stem
        head = f"1 recording → {short_path(Path(results) / (stem + '_results_<date and time>'))}"
    extra = []
    arguments = region_arguments(state, values) if not check_form(state, values).keys() & {"n_layers", "angle"} \
        else {}
    if arguments.get("layers") == "concentric":
        extra.append(f"{arguments['n_layers']} rings")
    elif arguments.get("layers") == "parallel":
        extra.append(f"{arguments['n_layers']} parallel bands")
    if arguments.get("hotspots"):
        extra.append("hotspots")
    what = "Main analysis" + "".join(f" + {part}" for part in extra) + "."
    roi = (" The ROI windows" if state.mode == "batch" and values.get("review_roi") else
           " The ROI window" if state.mode == "single" else "")
    tail = (roi + " and the progress (in the console) open after you press Run.") if roi else \
        " The progress is shown in the console after you press Run."
    return head, what + tail


def form_answers(state: InputState, values: Mapping) -> dict:
    """The answers the flow runs (``run``); ``ValueError`` when ``check_form`` finds a problem."""

    problems = check_form(state, values)
    if problems:
        raise ValueError(next(iter(problems.values())))
    answers: dict[str, object] = {"path": state.path, "kind": state.kind, "series": state.series,
                                  "results": Path(str(values["results"]).strip()), "state": state}
    if state.mode == "study":
        return answers
    info = state.info
    answers.update(
        roles=dict(values["roles"]),
        dt_ms=parse_float(values.get("dt"), "Frame period", positive=True) if info is not None and info.needs_dt
        else None,
        pulses=values.get("pulses", "auto"), pulse_csv=values.get("pulse_csv") or None,
        window_ms=parse_window(values.get("start"), values.get("end")), roi=values.get("roi", "auto"),
        binning=2 if values.get("binning") else 1, regions=region_arguments(state, values),
    )
    if state.mode == "batch":
        answers["review_roi"] = bool(values.get("review_roi"))
    if regions_allowed(state):
        answers["remember_regions"] = remembered_regions(values)
    return answers


def remembered_regions(values: Mapping) -> dict:
    """The region fields as remembered in the settings file (also when the regions are off)."""

    out = dict(REGION_DEFAULTS)
    out["layers"] = values.get("layers", "off")
    text = str(values.get("n_layers", "")).strip()
    if text.isdigit() and 2 <= int(text) <= 10:
        out["n_layers"] = int(text)
    out["direction"] = values.get("direction", "long_axis")
    try:
        angle = parse_float(values.get("angle"), "Angle")
        out["angle_deg"] = 0.0 if angle is None else angle
    except ValueError:
        pass
    out["hotspots"] = bool(values.get("hotspots"))
    return out


# --- the double-click flow ----------------------------------------------------------------

class UI(Protocol):
    """What ``run`` needs from the window. ``settings`` returns the answers of the settings window
    (``form_answers``), or ``None`` when the user cancels."""

    def settings(self, settings: dict) -> dict | None: ...
    def roi_chooser(self) -> Callable | None: ...
    def before_analysis(self) -> None: ...
    def progress(self, message: str) -> None: ...
    def info(self, message: str) -> None: ...
    def warning(self, message: str) -> None: ...
    def error(self, message: str) -> None: ...
    def open_report(self, path: Path) -> None: ...


NO_PULSES_FINAL_NOTE = ("No stimulus pulses and no analysis window were given, so the beats were found on the traces "
                        "alone. Look at the traces in the report: if beats are missing, run again with an analysis "
                        "window that covers only the beating part.")


def finished_message(items: list[str], where: Path, what: str = "The analysis",
                     notes: Sequence[str] = ()) -> tuple[str, str]:
    """``(level, text)`` of the final dialog: ``warning`` only when something needs attention.

    ``notes`` (plain words) are added after it, each on a "Note:" line, whatever the level.
    """

    tail = "".join(f"\n\nNote: {note}" for note in notes) + f"\n\nResults: {where}"
    if items:
        listed = "\n".join(f"• {item}" for item in items)
        return "warning", (f"{what} finished, but some points need your attention (more in the report):\n\n"
                           f"{listed}{tail}")
    return "info", f"Done. The report is open in your browser.{tail}"


def final_notes(warnings: Sequence[str]) -> list[str]:
    """The notes of the final dialog for the warnings of a run: the no-pulses / no-window note, in plain words."""

    from .video import NO_PULSES_NO_WINDOW

    return [NO_PULSES_FINAL_NOTE] if NO_PULSES_NO_WINDOW in warnings else []


def run(ui: UI, settings: dict | None = None) -> int:
    """The whole double-click flow: the settings window, then the analysis. Returns the exit code (0 also when the
    user cancels).

    Nothing is written before Run is pressed, except the settings file; cancelling the ROI window of a single
    video writes nothing either.
    """

    settings = load_settings() if settings is None else settings
    answers = ui.settings(settings)
    if answers is None:
        return 0
    path = Path(answers["path"])
    kind = classify(path)
    if kind == "folder":
        ui.error(FOLDER_MESSAGE)
        return 1
    if kind == "unsupported":
        ui.error(UNSUPPORTED_MESSAGE)
        return 1
    problem = check_results_folder(answers["results"], path)
    if problem:
        ui.error(problem)
        return 1
    if kind == "study_folder":
        return _run_study(ui, path, Path(answers["results"]), settings)
    if kind == "batch_folder":
        return _run_batch(ui, path, answers, settings)
    return _run_single(ui, path, answers, settings)


def _remember(settings: dict, answers: dict, input_path: Path, results: Path) -> None:
    remember(settings, roles=answers["roles"], folder=input_path.parent, roi=answers["roi"],
             binning=answers["binning"], last_results=str(results))
    if "review_roi" in answers:
        settings["review_roi"] = answers["review_roi"]
    if answers.get("remember_regions") is not None:
        settings["regions"] = dict(answers["remember_regions"])
    save_settings(settings)


def _arguments(path: Path, answers: dict, series: str | None = None) -> dict:
    keys = ("roles", "dt_ms", "pulses", "pulse_csv", "window_ms", "roi", "binning")
    return build_arguments(path, series=series, **{k: answers[k] for k in keys})


def _run_single(ui: UI, path: Path, answers: dict, settings: dict) -> int:
    from .video import RoiCancelled, analyze_video, attention_items

    results = Path(answers["results"])
    arguments = _arguments(path, answers, answers.get("series"))
    _remember(settings, answers, path, results)
    info = answers["state"].info if answers.get("state") is not None else None
    no_pulses = answers["pulses"] == "none" or (answers["pulses"] == "auto" and info is not None and not info.has_pulses)
    if info is not None:
        for warning in run_warnings(info, answers["pulses"], answers["window_ms"]):
            ui.progress("Note: " + warning)
    elif no_pulses and answers["window_ms"] is None:
        from .video import NO_PULSES_NO_WINDOW

        ui.progress("Note: " + NO_PULSES_NO_WINDOW)
    ui.before_analysis()
    try:
        result = analyze_video(**arguments, **dict(answers.get("regions") or {}), results_in=results,
                               roi_chooser=ui.roi_chooser(), progress=ui.progress)
    except RoiCancelled:
        ui.progress("ROI window cancelled: nothing was written.")
        return 0
    ui.progress(f"Done. Results in {result.out_dir}")
    ui.open_report(result.report)
    level, text = finished_message(attention_items(result), result.out_dir, notes=final_notes(result.warnings))
    (ui.warning if level == "warning" else ui.info)(text)
    return 0


def _run_batch(ui: UI, path: Path, answers: dict, settings: dict) -> int:
    from .batch import analyze_batch, find_recordings

    state = answers.get("state")
    items = state.items if state is not None and state.items else None
    if items is None:
        ui.progress("Looking for recordings ...")
        items = find_recordings(path)
    runnable = [item for item in items if item.status == "pending"]
    if not runnable:
        ui.error(FOLDER_MESSAGE)
        return 1
    results = Path(answers["results"])
    info = state.info if state is not None and state.info is not None else inspect(runnable[0].path,
                                                                                   runnable[0].series)
    arguments = _arguments(runnable[0].path, answers)
    _remember(settings, answers, path / "_", results)
    ui.before_analysis()
    batch = analyze_batch(path, recordings=items, channels=arguments["channels"], results_in=results,
                          roi=arguments["roi"], pulses=arguments["pulses"], window_ms=arguments["window_ms"],
                          dt_ms=arguments["dt_ms"], binning=arguments["binning"],
                          roi_chooser=ui.roi_chooser() if answers.get("review_roi") else None, progress=ui.progress,
                          **dict(answers.get("regions") or {}))
    ui.progress(f"Done. Results in {batch.out_dir}")
    ui.open_report(batch.index)
    done, check, failed = batch.count("done"), batch.count("attention"), batch.count("failed")
    text = (f"Batch finished: {done + check} of {len(runnable)} recordings analysed"
            + (f", {check} with points to check" if check else "") + (f", {failed} failed" if failed else "")
            + ".\nThe index page is open in your browser; each recording has its own page."
            + "".join(f"\n\nNote: {note}" for note in final_notes(
                run_warnings(info, answers["pulses"], answers["window_ms"])))
            + f"\n\nResults: {batch.out_dir}")
    (ui.warning if (check or failed) else ui.info)(text)
    return 0


def _run_study(ui: UI, path: Path, results: Path, settings: dict) -> int:
    from .study import StudyError

    settings["last_folder"] = str(path.parent)
    settings["last_results"] = str(results)
    save_settings(settings)
    ui.before_analysis()
    ui.progress(f"Study folder: {path}")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = None if results.resolve() == path.resolve() else results / f"{path.name}_results_{stamp}"
    try:
        result = run_study(path, progress=ui.progress, out_dir=out_dir)
    except StudyError as error:
        ui.error(f"The study folder has a problem:\n\n{error}")
        return 1
    ui.progress(f"Done. Results in {result.out_dir}")
    ui.open_report(result.report)
    if result.warnings:
        ui.warning("The study was analysed, but some points need your attention; they are listed at the top of "
                   f"the report.\n\nResults: {result.out_dir}")
    else:
        ui.info(f"Done. The report is open in your browser.\n\nResults: {result.out_dir}")
    return 0
