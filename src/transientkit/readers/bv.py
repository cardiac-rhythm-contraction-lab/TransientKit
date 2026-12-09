"""BV Workbench / MiCAM acquisitions: uint16 RAW (or TIFF) video with a JSON sidecar.

Two layouts are recognised:

* an **acquisition folder** holding ``<CH>.raw`` (or ``.tif``) and ``<CH>.json``
  per camera channel, the stimulator output ``... Pulse output 1.dat`` and the
  acquisition log (``index.json`` and/or a ``.log``);
* a **flat export**: ``<stem>_<CH>.raw|.tif`` + ``<stem>_<CH>.json`` side by
  side with other recordings, and optionally ``<stem>_... Pulse output 1.dat``.

Channel names are whatever the file names say. The sidecar gives the frame
count, frame size and sampling time (``Image.SamplingTime``, seconds). A RAW
file may carry a prefix before its payload; the payload is the last
``frames x height x width x 2`` bytes. Pixel size is not read: the camera's
reported pixel size has not been validated, so ``um_per_px`` stays ``None``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from .base import Channel, Recording
from .pulses import pulses_from_analog

VIDEO_SUFFIXES = (".raw", ".tif", ".tiff")


class ChannelMetadataError(ValueError):
    pass


@dataclass(frozen=True)
class ChannelProbe:
    """Header of one RAW/TIFF channel, read without decoding its pixels."""

    channel: str
    video_path: str
    metadata_path: str
    container: str
    declared_frame_count: int
    observed_frame_count: int | None
    height: int
    width: int
    dtype: str
    sampling_period_ms: float
    frame_rate_hz: float
    byte_size: int
    expected_payload_bytes: int
    prefix_bytes: int | None
    status: str
    message: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _positive_int(value: Any, label: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ChannelMetadataError(f"{label} missing or invalid: {value!r}") from error
    if parsed <= 0:
        raise ChannelMetadataError(f"{label} must be positive: {parsed}")
    return parsed


def read_video_metadata(path: Path) -> dict[str, object]:
    """Frame count, size and sampling period of a BV JSON sidecar."""

    try:
        metadata = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ChannelMetadataError(f"Unreadable sidecar {path}: {error}") from error
    if not isinstance(metadata, dict):
        raise ChannelMetadataError(f"Sidecar {path} is not a JSON object")
    acquisition = metadata.get("Acquisition", {}) or {}
    image = metadata.get("Image", {}) or {}
    frames = _positive_int(acquisition.get("FrameCount"), "Acquisition.FrameCount")
    height = _positive_int(image.get("Height"), "Image.Height")
    width = _positive_int(image.get("Width"), "Image.Width")
    try:
        sampling_seconds = float(image.get("SamplingTime"))
    except (TypeError, ValueError) as error:
        raise ChannelMetadataError("Image.SamplingTime missing or invalid") from error
    if not np.isfinite(sampling_seconds) or sampling_seconds <= 0:
        raise ChannelMetadataError("Image.SamplingTime must be positive and finite")
    return {
        "raw": metadata,
        "frames": frames,
        "height": height,
        "width": width,
        "sampling_period_ms": sampling_seconds * 1000.0,
        "frame_rate_hz": 1.0 / sampling_seconds,
    }


def probe_video_asset(video_path: Path, metadata_path: Path, channel: str | None = None) -> ChannelProbe:
    """Check one RAW/TIFF channel against its sidecar without decoding the pixels."""

    video_path, metadata_path = Path(video_path), Path(metadata_path)
    metadata = read_video_metadata(metadata_path)
    frames = int(metadata["frames"])
    height = int(metadata["height"])
    width = int(metadata["width"])
    expected = frames * height * width * np.dtype(np.uint16).itemsize
    byte_size = video_path.stat().st_size
    suffix = video_path.suffix.casefold()
    resolved_channel = channel or video_path.stem.split("_")[-1]
    if suffix == ".raw":
        bytes_per_frame = height * width * np.dtype(np.uint16).itemsize
        if byte_size < expected:
            observed = byte_size // bytes_per_frame
            status = "incomplete"
            message = f"Truncated RAW: {observed}/{frames} complete frames by size."
            prefix = 0
        else:
            observed = frames
            prefix = byte_size - expected
            status = "complete"
            message = "RAW consistent with its sidecar." if prefix == 0 else f"RAW consistent, with a {prefix}-byte prefix."
        dtype = "uint16"
        container = "raw_uint16"
    elif suffix in {".tif", ".tiff"}:
        with tifffile.TiffFile(video_path) as handle:
            if not handle.series:
                raise ChannelMetadataError(f"TIFF without series: {video_path}")
            series = handle.series[0]
            shape = tuple(int(value) for value in series.shape)
            dtype = str(series.dtype)
            observed = shape[0] if len(shape) == 3 else (1 if len(shape) == 2 else None)
            observed_shape = (observed, *shape[-2:]) if observed is not None and len(shape) >= 2 else shape
        declared_shape = (frames, height, width)
        if observed_shape != declared_shape:
            status = "incomplete" if observed is not None and observed < frames and shape[-2:] == (height, width) else "metadata_conflict"
            message = f"TIFF {observed_shape} != sidecar {declared_shape}."
        elif dtype != "uint16":
            status = "metadata_conflict"
            message = f"TIFF holds {dtype}; uint16 was expected."
        else:
            status = "complete"
            message = "TIFF consistent with its sidecar."
        prefix = None
        container = "tiff"
    else:
        raise ChannelMetadataError(f"Unsupported video container: {video_path.suffix}")
    return ChannelProbe(
        channel=resolved_channel, video_path=str(video_path), metadata_path=str(metadata_path),
        container=container, declared_frame_count=frames, observed_frame_count=observed,
        height=height, width=width, dtype=dtype,
        sampling_period_ms=float(metadata["sampling_period_ms"]), frame_rate_hz=float(metadata["frame_rate_hz"]),
        byte_size=byte_size, expected_payload_bytes=expected, prefix_bytes=prefix, status=status, message=message,
    )


def _silence_tifffile() -> None:
    # Some acquisition software writes malformed resolution tags on every page;
    # tifffile reads the pixels correctly but logs one error per page.
    logging.getLogger("tifffile").setLevel(logging.CRITICAL)


def open_probed_channel(probe: ChannelProbe, closers: list) -> Channel:
    """A lazily read ``Channel`` for a probed RAW/TIFF video."""

    if probe.status != "complete":
        raise ChannelMetadataError(f"{probe.video_path}: {probe.message}")
    frames, height, width = int(probe.observed_frame_count), probe.height, probe.width
    shape = (frames, height, width)
    path = Path(probe.video_path)
    if probe.container == "raw_uint16":
        mapped = np.memmap(path, dtype=np.uint16, mode="r", offset=int(probe.prefix_bytes or 0), shape=shape)
        closers.append(lambda m=mapped: getattr(m, "_mmap", None) and m._mmap.close())
        return Channel(probe.channel, shape, np.dtype(np.uint16), lambda a, b, m=mapped: np.asarray(m[a:b]), str(path))
    _silence_tifffile()
    return _tiff_channel(probe.channel, path, shape, closers)


def _tiff_channel(name: str, path: Path, shape: tuple[int, int, int] | None, closers: list) -> Channel:
    """A TIFF stack: memory-mapped when possible, otherwise read page by page."""

    try:
        mapped = tifffile.memmap(path, mode="r")
        if mapped.ndim == 2:
            mapped = mapped[None]
        if mapped.ndim != 3 or (shape is not None and tuple(mapped.shape) != tuple(shape)):
            raise ValueError("unexpected shape")
        closers.append(lambda m=mapped: getattr(m, "_mmap", None) and m._mmap.close())
        return Channel(name, tuple(int(v) for v in mapped.shape), mapped.dtype,
                       lambda a, b, m=mapped: np.asarray(m[a:b]), str(path))
    except ValueError:
        pass
    handle = tifffile.TiffFile(path)
    closers.append(handle.close)
    series = handle.series[0]
    pages = series.pages
    first = pages[0]
    observed = (len(pages), *first.shape[-2:])
    if shape is not None and tuple(observed) != tuple(shape):
        raise ChannelMetadataError(f"TIFF {path.name} has shape {observed}, expected {shape}")
    return Channel(name, tuple(int(v) for v in observed), np.dtype(first.dtype),
                   lambda a, b: np.stack([pages[i].asarray() for i in range(a, b)]), str(path))


def _sidecar(video: Path) -> Path | None:
    candidate = video.with_suffix(".json")
    return candidate if candidate.is_file() else None


def _is_bv_sidecar(path: Path) -> bool:
    try:
        read_video_metadata(path)
        return True
    except ChannelMetadataError:
        return False


def folder_channels(folder: Path) -> dict[str, tuple[Path, Path]]:
    """``{channel: (video, sidecar)}`` of an acquisition folder (``<CH>.raw|.tif`` + ``<CH>.json``)."""

    found: dict[str, tuple[Path, Path]] = {}
    for video in sorted(Path(folder).iterdir()):
        if video.suffix.casefold() in VIDEO_SUFFIXES and video.is_file():
            sidecar = _sidecar(video)
            if sidecar is not None and video.stem not in found and _is_bv_sidecar(sidecar):
                found[video.stem] = (video, sidecar)
    return found


def flat_stem(video: Path) -> tuple[str, str]:
    """``(stem, channel)`` of a flat-export file name ``<stem>_<CH>.<ext>``."""

    stem, sep, channel = Path(video).stem.rpartition("_")
    if not sep or not stem or not channel:
        raise ChannelMetadataError(f"{Path(video).name} is not named <stem>_<channel>")
    return stem, channel


def flat_channels(video: Path) -> tuple[str, dict[str, tuple[Path, Path]]]:
    """The stem of a flat export and its ``{channel: (video, sidecar)}`` siblings."""

    stem, _ = flat_stem(video)
    found: dict[str, tuple[Path, Path]] = {}
    for candidate in sorted(Path(video).parent.iterdir()):
        if candidate.suffix.casefold() not in VIDEO_SUFFIXES or not candidate.is_file():
            continue
        cstem, sep, channel = candidate.stem.rpartition("_")
        if not sep or cstem != stem or channel in found:
            continue
        sidecar = _sidecar(candidate)
        if sidecar is not None and _is_bv_sidecar(sidecar):
            found[channel] = (candidate, sidecar)
    return stem, found


def flat_stem_files(video: Path, stem: str) -> list[Path]:
    """The files of a flat export that belong to ``stem``.

    A file belongs to ``stem`` when its name starts with ``<stem>_``, unless it
    starts with ``<other>_`` for a longer stem of another recording in the same
    folder (``run1_after_V.raw`` makes ``run1_after_...`` files belong to
    ``run1_after``, not to ``run1``).
    """

    folder = Path(video).parent
    files = sorted(p for p in folder.iterdir() if p.is_file())
    others = set()
    for candidate in files:
        if candidate.suffix.casefold() in VIDEO_SUFFIXES:
            cstem, sep, _ = candidate.stem.rpartition("_")
            if (sep and cstem and cstem.casefold() != stem.casefold()
                    and cstem.casefold().startswith((stem + "_").casefold())
                    and _sidecar(candidate) is not None):
                others.add(cstem.casefold() + "_")
    prefix = (stem + "_").casefold()
    return [p for p in files if p.name.casefold().startswith(prefix)
            and not any(p.name.casefold().startswith(o) for o in others)]


def is_bv_folder(path: Path) -> bool:
    path = Path(path)
    return path.is_dir() and bool(folder_channels(path))


def is_bv_video(path: Path) -> bool:
    path = Path(path)
    return path.is_file() and path.suffix.casefold() in VIDEO_SUFFIXES and _sidecar(path) is not None \
        and _is_bv_sidecar(_sidecar(path))


def _pulse_files(candidates: list[Path]) -> list[Path]:
    return [p for p in candidates if p.suffix.casefold() == ".dat" and "pulse output 1" in p.name.casefold()]


def open_bv(path: Path, *, load_pulses: bool = True) -> Recording:
    """Open a BV acquisition folder, or the flat export a chosen video file belongs to."""

    path = Path(path)
    warnings: list[str] = []
    if path.is_dir():
        layout, stem = "folder", path.name
        pairs = folder_channels(path)
        neighbours = sorted(p for p in path.iterdir() if p.is_file())
        log_candidates = [p for p in neighbours if p.name.casefold() == "index.json"
                          or p.suffix.casefold() == ".log" or p.name.casefold().endswith("_summary.txt")]
    else:
        # ``V.raw`` (no underscore) belongs to an acquisition folder;
        # ``<stem>_<CH>.raw`` to a flat export.
        try:
            stem, pairs = flat_channels(path)
        except ChannelMetadataError:
            return open_bv(path.parent, load_pulses=load_pulses)
        layout = "flat"
        neighbours = flat_stem_files(path, stem)
        log_candidates = [p for p in neighbours if p.suffix.casefold() in {".log", ".txt"}]
    if not pairs:
        raise ChannelMetadataError(f"No BV video with a JSON sidecar in {path}")
    closers: list = []
    channels: dict[str, Channel] = {}
    probes: dict[str, dict] = {}
    periods = set()
    for name, (video, sidecar) in pairs.items():
        probe = probe_video_asset(video, sidecar, name)
        probes[name] = probe.as_dict()
        if probe.status != "complete":
            warnings.append(f"Channel {name} not opened: {probe.message}")
            continue
        channels[name] = open_probed_channel(probe, closers)
        periods.add(round(probe.sampling_period_ms, 9))
    if not channels:
        raise ChannelMetadataError(f"No readable channel in {path}: " + "; ".join(warnings))
    if len(periods) > 1:
        warnings.append(f"Channels have different frame periods {sorted(periods)} ms; the first channel's is used.")
    dt_ms = float(next(iter(probes[n] for n in channels))["sampling_period_ms"])
    recording = Recording(path=path, format=f"bv_{layout}", channels=channels, dt_ms=dt_ms,
                          metadata={"layout": layout, "stem": stem, "probes": probes}, warnings=warnings,
                          stated_frame_rate_hz=float(next(iter(probes[n] for n in channels))["frame_rate_hz"]),
                          _closers=closers)
    pulse_paths = _pulse_files(neighbours)
    pulse_path = pulse_paths[0] if len(pulse_paths) == 1 else None
    if load_pulses and len(pulse_paths) > 1:
        recording.metadata["pulses"] = {"status": "ambiguous", "candidates": [str(p) for p in pulse_paths]}
        warnings.append("Several pulse files (" + ", ".join(p.name for p in pulse_paths) + "); none used.")
    elif load_pulses and pulse_path is not None:
        pulses, info = pulses_from_analog(pulse_path, log_candidates)
        recording.metadata["pulses"] = info
        if len(pulses):
            recording.pulses_ms = pulses
            recording.pulse_source = f"analog:{pulse_path.name} (sample period {info['sample_period_source']})"
            if info["sample_period_source"] != "acquisition_log":
                warnings.append("Pulse sample period not found in the acquisition log; 0.01 ms assumed.")
        else:
            warnings.append(f"Pulse file {pulse_path.name}: {info['status']}")
    elif load_pulses:
        recording.metadata["pulses"] = {"status": "missing"}
    return recording
