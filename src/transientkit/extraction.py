"""Mean ROI traces of a video channel, read in chunks.

Without binning, each frame's value is the float64 mean of the pixels inside
the mask. With 2x2 binning, frames are first summed over 2x2 blocks, the mask
is binned (a block belongs to it when at least 2 of its 4 pixels do), and the
mean over the binned mask is divided by 4, so the trace stays in per-pixel
camera units. An optional background region (for example the ring around an
object mask) is averaged the same way and subtracted; it is used only when it
holds at least ``MIN_BACKGROUND_PIXELS`` pixels of the averaged image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .readers.base import Channel
from .roi import MIN_BACKGROUND_PIXELS, Roi, bin_frames, bin_mask


@dataclass
class ExtractedTrace:
    raw: np.ndarray
    background: np.ndarray | None
    signal: np.ndarray
    pixel_count: int
    background_pixel_count: int
    binning: int
    notes: list[str] = field(default_factory=list)


def roi_means(channel: Channel, masks: list[np.ndarray], *, binning: int = 1, chunk_frames: int = 64,
              progress: Callable[[int, int], None] | None = None) -> list[np.ndarray]:
    """Mean trace inside each of ``masks`` (full-resolution boolean images), in one pass over the video."""

    masks = [np.asarray(m, dtype=bool) for m in masks]
    for mask in masks:
        if mask.shape != channel.frame_shape:
            raise ValueError(f"mask {mask.shape} != video frame {channel.frame_shape}")
        if not mask.any():
            raise ValueError("A mask is empty")
    used = [bin_mask(m, binning) for m in masks]
    scale = 4.0 if binning == 2 else 1.0
    values = [np.empty(channel.n_frames, dtype=np.float64) for _ in masks]
    for start, chunk in channel.iter_chunks(chunk_frames):
        frames = bin_frames(chunk, binning)
        stop = start + len(chunk)
        for out, mask in zip(values, used):
            if mask.any():
                out[start:stop] = np.mean(frames[:, mask], axis=1, dtype=np.float64)
            else:
                out[start:stop] = np.nan
        if progress is not None:
            progress(stop, channel.n_frames)
    if scale != 1.0:
        values = [v / scale for v in values]
    return values


def extract_trace(channel: Channel, roi: Roi, *, binning: int = 1, subtract_background: bool = True,
                  chunk_frames: int = 64, progress: Callable[[int, int], None] | None = None) -> ExtractedTrace:
    """Raw ROI trace, background trace and their difference (``signal``)."""

    if binning not in (1, 2):
        raise ValueError("binning must be 1 or 2")
    notes: list[str] = []
    background = roi.background if subtract_background else None
    background_pixels = int(bin_mask(background, binning).sum()) if background is not None else 0
    if background is not None and background_pixels < MIN_BACKGROUND_PIXELS:
        notes.append(f"Background region too small ({background_pixels} px < {MIN_BACKGROUND_PIXELS}); not subtracted.")
        background = None
    masks = [roi.mask] + ([background] if background is not None else [])
    traces = roi_means(channel, masks, binning=binning, chunk_frames=chunk_frames, progress=progress)
    raw = traces[0]
    bg = traces[1] if background is not None else None
    signal = raw - bg if bg is not None else raw.copy()
    return ExtractedTrace(raw=raw, background=bg, signal=signal, pixel_count=int(bin_mask(roi.mask, binning).sum()),
                          background_pixel_count=background_pixels if bg is not None else 0, binning=binning,
                          notes=notes)
