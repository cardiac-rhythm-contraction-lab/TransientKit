"""Video readers. Every reader returns a ``Recording`` (see ``base``).

``open_recording(path, ...)`` picks the reader from the path:

* a folder holding ``<CH>.raw|.tif`` + ``<CH>.json`` → BV Workbench acquisition folder;
* ``<stem>_<CH>.raw|.tif`` with a JSON sidecar → BV Workbench flat export;
* ``.lif`` → Leica (``series`` required; ``list_lif_series`` lists them);
* other ``.tif``/``.tiff`` → multipage TIFF (``dt_ms`` unless ImageJ metadata has it);
* ``.npy`` → (frames, height, width) array (``dt_ms`` required).
"""

from __future__ import annotations

from pathlib import Path

from .base import Channel, Recording
from .bv import ChannelMetadataError, is_bv_folder, is_bv_video, open_bv, probe_video_asset, read_video_metadata
from .lif import list_series as list_lif_series
from .lif import open_lif
from .pulses import load_analog, parse_acquisition_log, pulses_from_analog, pulses_from_csv
from .simple import open_npy, open_tiff

__all__ = [
    "Channel", "ChannelMetadataError", "Recording", "is_bv_folder", "is_bv_video", "list_lif_series",
    "load_analog", "open_bv", "open_lif", "open_npy", "open_recording", "open_tiff", "parse_acquisition_log",
    "probe_video_asset", "pulses_from_analog", "pulses_from_csv", "read_video_metadata", "recording_kind",
]


def recording_kind(path: Path) -> str:
    """``bv_folder``, ``bv_video``, ``lif``, ``tiff``, ``npy`` or ``unsupported``."""

    path = Path(path)
    if path.is_dir():
        return "bv_folder" if is_bv_folder(path) else "unsupported"
    suffix = path.suffix.casefold()
    if suffix == ".lif":
        return "lif"
    if is_bv_video(path):
        return "bv_video"
    if suffix in {".tif", ".tiff"}:
        return "tiff"
    if suffix == ".npy":
        return "npy"
    return "unsupported"


def open_recording(path: Path | str, *, series: str | int | None = None, dt_ms: float | None = None,
                   um_per_px: float | None = None) -> Recording:
    """Open any supported recording. ``dt_ms``/``um_per_px`` fill in what the file does not state."""

    path = Path(path)
    kind = recording_kind(path)
    if kind in {"bv_folder", "bv_video"}:
        recording = open_bv(path)
    elif kind == "lif":
        if series is None:
            raise ValueError(f"{path.name} holds several series; choose one (list_lif_series)")
        recording = open_lif(path, series)
    elif kind == "tiff":
        recording = open_tiff(path, dt_ms=dt_ms)
    elif kind == "npy":
        recording = open_npy(path, dt_ms=dt_ms)
    else:
        raise ValueError(f"Unsupported recording: {path}")
    if um_per_px is not None:
        recording.um_per_px = float(um_per_px)
    return recording
