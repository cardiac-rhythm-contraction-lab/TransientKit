"""The common ``Recording`` object every reader returns.

A recording holds one or more channels of the same acquisition. Each channel
is a ``(frames, height, width)`` video whose frames are read lazily, in
chunks, so a long or large video never has to fit in memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np


FrameReader = Callable[[int, int], np.ndarray]


@dataclass
class Channel:
    """One video channel. ``read(start, stop)`` returns frames ``start..stop-1`` as a 3-D array."""

    name: str
    shape: tuple[int, int, int]
    dtype: np.dtype
    read: FrameReader = field(repr=False)
    source: str = ""

    @property
    def n_frames(self) -> int:
        return int(self.shape[0])

    @property
    def frame_shape(self) -> tuple[int, int]:
        return int(self.shape[1]), int(self.shape[2])

    def frames(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        stop = self.n_frames if stop is None else min(int(stop), self.n_frames)
        start = max(0, int(start))
        if stop <= start:
            return np.empty((0, *self.frame_shape), dtype=self.dtype)
        return np.asarray(self.read(start, stop))

    def iter_chunks(self, chunk_frames: int = 64) -> Iterator[tuple[int, np.ndarray]]:
        """``(start_frame, frames)`` chunks covering the whole channel in order."""

        if chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive")
        for start in range(0, self.n_frames, chunk_frames):
            yield start, self.frames(start, start + chunk_frames)

    def mean_image(self, chunk_frames: int = 64) -> np.ndarray:
        """Temporal mean of every frame, as float32.

        The sum is accumulated in float64 and divided by the frame count, then
        cast to float32 (the organoid analysis this package reproduces cached
        its mean images this way, and the automatic object mask is computed
        on that float32 image).
        """

        total = np.zeros(self.frame_shape, dtype=np.float64)
        for _, chunk in self.iter_chunks(chunk_frames):
            for frame in chunk:
                total += frame
        return (total / self.n_frames).astype(np.float32)

    def reference_image(self, max_frames: int = 200) -> np.ndarray:
        """Robust reference image from up to ``max_frames`` evenly spaced frames (float64).

        The final frame is excluded when there is more than one: on some
        cameras the last frame carries an acquisition-stop intensity artifact.
        """

        usable = max(1, self.n_frames - 1) if self.n_frames > 1 else self.n_frames
        indices = np.linspace(0, usable - 1, min(usable, max_frames), dtype=int)
        stack = np.stack([self.frames(int(i), int(i) + 1)[0] for i in indices])
        return np.mean(stack, axis=0, dtype=np.float64)


@dataclass
class Recording:
    """An opened recording.

    ``dt_ms`` is the frame period; ``um_per_px`` the pixel size when the file
    states it (``None`` otherwise); ``pulses_ms`` the stimulus pulse onsets in
    milliseconds from the first frame, when the recording carries them, and
    ``pulse_source`` says where they came from. ``metadata`` keeps what the
    reader found (file paths, sidecar values, series name).
    """

    path: Path
    format: str
    channels: dict[str, Channel]
    dt_ms: float
    um_per_px: float | None = None
    pulses_ms: np.ndarray | None = None
    pulse_source: str = "none"
    metadata: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stated_frame_rate_hz: float | None = None
    _closers: list[Callable[[], None]] = field(default_factory=list, repr=False)

    @property
    def frame_rate_hz(self) -> float:
        """The frame rate as the file states it, else ``1000 / dt_ms``."""
        return self.stated_frame_rate_hz if self.stated_frame_rate_hz else 1000.0 / self.dt_ms

    @property
    def stem(self) -> str:
        series = self.metadata.get("series")
        base = self.path.stem if self.path.suffix else self.path.name
        return f"{base}_{series}" if series else base

    def channel(self, name: str) -> Channel:
        try:
            return self.channels[name]
        except KeyError:
            raise KeyError(f"No channel {name!r}; channels are {list(self.channels)}") from None

    def close(self) -> None:
        while self._closers:
            try:
                self._closers.pop()()
            except Exception:  # closing must never raise
                pass

    def __enter__(self) -> "Recording":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
