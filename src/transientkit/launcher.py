"""The launcher's logic, without any window (``Run.py`` adds the dialogs).

It decides what a chosen path is (one recording, a batch folder or a study
folder), what to ask the user, where the results may go, remembers the user's
answers in a small settings file, and runs the analysis. ``run(ui)`` is the
whole double-click flow; ``ui`` provides the dialogs (``Run.py``'s Tk
windows, or a stand-in in the tests), so every step can be tested without a
display.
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
    "\u2022  a batch folder: a folder with several recordings. Each one is analysed with the same settings\n"
    "    and gets its own page, plus an index page of all of them;\n"
    "\u2022  a study folder: a folder with samples.csv and experiment.yaml (groups, conditions, statistics;\n"
    "    see the README)."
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
            kind=kind, channels=list(recording.channels), transmission_like=looks,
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


# --- the double-click flow ----------------------------------------------------------------

class UI(Protocol):
    """The dialogs ``run`` needs. Each returns ``None`` when the user cancels."""

    def ask_path(self, settings: dict) -> Path | None: ...
    def choose_series(self, rows: list[dict]) -> str | None: ...
    def options(self, info: Inspection, settings: dict, batch_count: int | None = None) -> dict | None: ...
    def ask_results_folder(self, proposed: Path, why: str) -> Path | None: ...
    def roi_chooser(self) -> Callable | None: ...
    def before_analysis(self) -> None: ...
    def progress(self, message: str) -> None: ...
    def info(self, message: str) -> None: ...
    def warning(self, message: str) -> None: ...
    def error(self, message: str) -> None: ...
    def open_report(self, path: Path) -> None: ...


def _results_folder(ui: UI, input_path: Path, settings: dict) -> Path | None:
    proposed, why = propose_results_folder(input_path)
    while True:
        chosen = ui.ask_results_folder(proposed, why)
        if chosen is None:
            return None
        problem = check_results_folder(chosen, input_path)
        if not problem:
            return Path(chosen)
        ui.error(problem)
        proposed, why = default_results_root(), "choose another folder"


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
        listed = "\n".join(f"\u2022 {item}" for item in items)
        return "warning", (f"{what} finished, but some points need your attention (more in the report):\n\n"
                           f"{listed}{tail}")
    return "info", f"Done. The report is open in your browser.{tail}"


def final_notes(warnings: Sequence[str]) -> list[str]:
    """The notes of the final dialog for the warnings of a run: the no-pulses / no-window note, in plain words."""

    from .video import NO_PULSES_NO_WINDOW

    return [NO_PULSES_FINAL_NOTE] if NO_PULSES_NO_WINDOW in warnings else []


def run(ui: UI, settings: dict | None = None) -> int:
    """The whole double-click flow. Returns the exit code (0 also when the user cancels).

    Nothing is written before the last question is answered, except the settings file; cancelling the ROI
    window of a single video writes nothing either.
    """

    settings = load_settings() if settings is None else settings
    path = ui.ask_path(settings)
    if path is None:
        return 0
    path = Path(path)
    kind = classify(path)
    if kind == "study_folder":
        return _run_study(ui, path, settings)
    if kind == "batch_folder":
        return _run_batch(ui, path, settings)
    if kind == "folder":
        ui.error(FOLDER_MESSAGE)
        return 1
    if kind == "unsupported":
        ui.error(UNSUPPORTED_MESSAGE)
        return 1
    return _run_single(ui, path, settings)


def _remember(settings: dict, answers: dict, input_path: Path, results: Path) -> None:
    remember(settings, roles=answers["roles"], folder=input_path.parent, roi=answers["roi"],
             binning=answers["binning"], last_results=str(results))
    save_settings(settings)


def _run_single(ui: UI, path: Path, settings: dict) -> int:
    from .video import RoiCancelled, analyze_video, attention_items

    series = None
    if classify(path) == "lif":
        ui.progress("Reading the list of series ...")
        series = ui.choose_series(lif_series_rows(path))
        if series is None:
            return 0
    info = inspect(path, series)
    answers = ui.options(info, settings, None)
    if answers is None:
        return 0
    results = _results_folder(ui, path, settings)
    if results is None:
        return 0
    arguments = build_arguments(path, series=series, **{k: v for k, v in answers.items() if k != "review_roi"})
    _remember(settings, answers, path, results)
    for warning in run_warnings(info, answers["pulses"], answers["window_ms"]):
        ui.progress("Note: " + warning)
    ui.before_analysis()
    try:
        result = analyze_video(**arguments, results_in=results, roi_chooser=ui.roi_chooser(), progress=ui.progress)
    except RoiCancelled:
        ui.progress("ROI window cancelled: nothing was written.")
        return 0
    ui.progress(f"Done. Results in {result.out_dir}")
    ui.open_report(result.report)
    level, text = finished_message(attention_items(result), result.out_dir, notes=final_notes(result.warnings))
    (ui.warning if level == "warning" else ui.info)(text)
    return 0


def _run_batch(ui: UI, path: Path, settings: dict) -> int:
    from .batch import analyze_batch, find_recordings

    ui.progress("Looking for recordings ...")
    items = find_recordings(path)
    runnable = [item for item in items if item.status == "pending"]
    if not runnable:
        ui.error(FOLDER_MESSAGE)
        return 1
    first = runnable[0]
    info = inspect(first.path, first.series)
    answers = ui.options(info, settings, len(runnable))
    if answers is None:
        return 0
    results = _results_folder(ui, path, settings)
    if results is None:
        return 0
    arguments = build_arguments(first.path, **{k: v for k, v in answers.items() if k != "review_roi"})
    _remember(settings, answers, path / "_", results)
    ui.before_analysis()
    batch = analyze_batch(path, recordings=items, channels=arguments["channels"], results_in=results,
                          roi=arguments["roi"], pulses=arguments["pulses"], window_ms=arguments["window_ms"],
                          dt_ms=arguments["dt_ms"], binning=arguments["binning"],
                          roi_chooser=ui.roi_chooser() if answers.get("review_roi") else None, progress=ui.progress)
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


def _run_study(ui: UI, path: Path, settings: dict) -> int:
    from .study import StudyError

    results = _results_folder(ui, path, settings)
    if results is None:
        return 0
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
