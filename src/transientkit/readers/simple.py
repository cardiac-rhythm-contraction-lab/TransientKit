"""Generic containers: multipage TIFF and NumPy ``.npy`` stacks (frames x height x width)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from .base import Channel, Recording
from .bv import _silence_tifffile, _tiff_channel


def _tiff_frame_period_ms(path: Path) -> float | None:
    """Frame period from ImageJ metadata (``finterval``, seconds), when the TIFF has it."""

    try:
        with tifffile.TiffFile(path) as handle:
            meta = handle.imagej_metadata or {}
    except Exception:
        return None
    value = meta.get("finterval")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value * 1000.0 if value > 0 else None


def open_tiff(path: Path, *, dt_ms: float | None = None, channel_name: str | None = None) -> Recording:
    """A multipage TIFF as a one-channel recording. ``dt_ms`` is required unless ImageJ metadata states it."""

    path = Path(path)
    _silence_tifffile()
    closers: list = []
    period = dt_ms if dt_ms is not None else _tiff_frame_period_ms(path)
    if period is None or not np.isfinite(period) or period <= 0:
        raise ValueError(f"{path.name}: the frame period is not in the file; give dt_ms")
    channel = _tiff_channel(channel_name or path.stem, path, None, closers)
    source = "user" if dt_ms is not None else "imagej_metadata"
    return Recording(path=path, format="tiff", channels={channel.name: channel}, dt_ms=float(period),
                     metadata={"dt_source": source}, _closers=closers)


def open_npy(path: Path, *, dt_ms: float, channel_name: str | None = None,
             um_per_px: float | None = None) -> Recording:
    """A ``.npy`` array of shape (frames, height, width) as a one-channel recording; ``dt_ms`` from the user."""

    path = Path(path)
    if dt_ms is None or not np.isfinite(dt_ms) or dt_ms <= 0:
        raise ValueError(f"{path.name}: a .npy stack carries no frame period; give dt_ms")
    array = np.load(path, mmap_mode="r")
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3:
        raise ValueError(f"{path.name}: expected (frames, height, width), got shape {array.shape}")
    name = channel_name or path.stem
    channel = Channel(name, tuple(int(v) for v in array.shape), array.dtype,
                      lambda a, b, m=array: np.asarray(m[a:b]), str(path))
    closers = [lambda m=array: getattr(m, "_mmap", None) and m._mmap.close()]
    return Recording(path=path, format="npy", channels={name: channel}, dt_ms=float(dt_ms), um_per_px=um_per_px,
                     metadata={"dt_source": "user"}, _closers=closers)
