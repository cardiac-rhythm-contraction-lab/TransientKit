"""Leica ``.lif`` files, read with ``liffile`` (BSD-3-Clause).

A LIF file holds many image series. Only the chosen series is read, frame by
frame, so multi-gigabyte files never load whole. Frame period and pixel size
come from the series' dimension coordinates: ``fps = (T - 1) / (t_last - t_first)``
and ``um_per_px = 1 / ((X - 1) / (x_last - x_first in µm))``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Channel, Recording


def _liffile():
    try:
        import liffile
    except ImportError as error:  # pragma: no cover - dependency is declared
        raise ImportError("Reading .lif files needs the 'liffile' package (pip install liffile)") from error
    return liffile


def _timing(image) -> tuple[float | None, float | None]:
    coords = image.coords
    fps = None
    if "T" in coords and len(coords["T"]) > 1:
        t = np.asarray(coords["T"], dtype=float)
        span = float(t[-1] - t[0])
        fps = (len(t) - 1) / span if span > 0 else None
    um_per_px = None
    if "X" in coords and len(coords["X"]) > 1:
        x = np.asarray(coords["X"], dtype=float)
        length_um = float(x[-1] - x[0]) * 1e6
        um_per_px = 1.0 / ((len(x) - 1) / length_um) if length_um > 0 else None
    return fps, um_per_px


def _channel_names(image) -> list[str]:
    n = int(image.sizes.get("C", 1))
    names = image.coords.get("C") if "C" in image.coords else None
    if names is not None and len(names) == n:
        out = [str(name) for name in names]
        if len(set(out)) == n:
            return out
    return [f"C{index}" for index in range(n)]


def _describe(image) -> dict[str, object]:
    fps, um_per_px = _timing(image)
    sizes = dict(image.sizes)
    return {
        "name": image.name, "path": image.path, "dims": "".join(image.dims), "sizes": sizes,
        "n_frames": int(sizes.get("T", 1)), "channels": _channel_names(image),
        "height": int(sizes.get("Y", 0)), "width": int(sizes.get("X", 0)), "dtype": str(image.dtype),
        "frame_rate_hz": fps, "um_per_px": um_per_px,
        "duration_s": (int(sizes.get("T", 1)) - 1) / fps if fps else None,
    }


def list_series(path: Path) -> list[dict[str, object]]:
    """Every image series of a LIF file: name, frames, channels, size, frame rate, µm/px."""

    liffile = _liffile()
    with liffile.LifFile(Path(path)) as lif:
        return [_describe(image) for image in lif.images]


def _select(lif, series: str | int):
    images = list(lif.images)
    if isinstance(series, int):
        return images[series]
    matches = [im for im in images if im.name == series or im.path == series]
    if len(matches) != 1:
        matches = [im for im in images if str(im.path).endswith("/" + str(series))] if not matches else matches
    if len(matches) != 1:
        raise KeyError(f"Series {series!r}: {len(matches)} matches in {lif.filename}")
    return matches[0]


def open_lif(path: Path, series: str | int) -> Recording:
    """One series of a LIF file as a ``Recording``; frames are read on demand."""

    liffile = _liffile()
    path = Path(path)
    lif = liffile.LifFile(path)
    try:
        image = _select(lif, series)
        info = _describe(image)
        sizes = image.sizes
        if "S" in sizes and int(sizes["S"]) > 1:
            raise ValueError(f"Series {image.name}: RGB samples are not supported")
        extra = {k: int(v) for k, v in sizes.items() if k not in {"T", "C", "Y", "X"} and int(v) > 1}
        fps, um_per_px = info["frame_rate_hz"], info["um_per_px"]
        if not fps:
            raise ValueError(f"Series {image.name} has no time axis")
        warnings = [f"Series {image.name} has extra dimensions {extra}; index 0 of each is read."] if extra else []
        shape = (int(sizes.get("T", 1)), int(sizes["Y"]), int(sizes["X"]))
        has_c = "C" in sizes

        def reader(c: int):
            def read(start: int, stop: int) -> np.ndarray:
                index = {"C": c} if has_c else {}
                return np.stack([np.asarray(image.frame(T=t, **index)) for t in range(start, stop)])
            return read

        channels = {name: Channel(name, shape, np.dtype(image.dtype), reader(c), f"{path.name}:{image.name}:C{c}")
                    for c, name in enumerate(info["channels"])}
        return Recording(path=path, format="lif", channels=channels, dt_ms=1000.0 / float(fps),
                         um_per_px=um_per_px, metadata={"series": image.name, "series_info": info},
                         warnings=warnings, stated_frame_rate_hz=float(fps), _closers=[lif.close])
    except Exception:
        lif.close()
        raise
