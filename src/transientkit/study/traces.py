"""Traces of a study: the samples' own traces plus the reviewed windows of ``trace_windows.csv``.

Each sample with a file gives one trace (``analysis_window_id`` blank). A
``trace_windows.csv`` row with a blank window changes that trace in place (a
terminal-frame repair and/or an analysed span; the trace is then *derived*).
A row with a window name adds a derived child trace next to it: a copy of the
sample's (possibly changed) values, repaired if asked, analysed inside its
span. A sample's own trace that has child windows is kept for audit only
(stage 5 marks it superseded). Arrays are never modified on disk.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .design import Study


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def detect_terminal_corrupt_frames(values: np.ndarray, *, max_frames: int = 5) -> tuple[int, ...]:
    """Only a contiguous corrupt suffix, found with a robust jump threshold."""

    trace = np.asarray(values, dtype=float)
    if trace.ndim != 1 or len(trace) < 4:
        return ()
    if not 1 <= max_frames < len(trace):
        raise ValueError("max_frames must be between 1 and frame_count-1")
    differences = np.abs(np.diff(trace))
    reference = differences[:-max_frames] if len(differences) > max_frames else differences
    finite_reference = reference[np.isfinite(reference)]
    finite_trace = trace[np.isfinite(trace)]
    if not len(finite_reference) or not len(finite_trace):
        return ()
    centre = float(np.median(finite_reference))
    mad = float(np.median(np.abs(finite_reference - centre)))
    threshold = max(centre + 10.0 * 1.4826 * mad, abs(float(np.median(finite_trace))) * 0.02)
    bad_start = len(trace)
    lower = max(1, len(trace) - max_frames)
    for frame in range(len(trace) - 1, lower - 1, -1):
        jump = abs(trace[frame] - trace[frame - 1])
        if not np.isfinite(jump) or jump > threshold:
            bad_start = frame
        else:
            break
    return tuple(range(bad_start, len(trace))) if bad_start < len(trace) else ()


def repair_terminal_corrupt_frames(values: np.ndarray, *, max_frames: int = 5) -> tuple[np.ndarray, tuple[int, ...]]:
    """Copy the last valid sample over a detected corrupt terminal suffix."""

    source = np.asarray(values)
    frames = detect_terminal_corrupt_frames(source, max_frames=max_frames)
    repaired = source.copy()
    if frames:
        repaired[frames[0]:] = repaired[frames[0] - 1]
    return repaired, frames


def analysis_window_frames(*, frame_count: int, sampling_period_ms: float, start_ms: float | None,
                           end_ms: float | None) -> tuple[int, int]:
    """Inclusive frame bounds of a window in trace time (frame ``f`` at ``f * dt``)."""

    if frame_count < 2:
        raise ValueError("The trace must have at least two frames to analyse.")
    if not np.isfinite(sampling_period_ms) or sampling_period_ms <= 0:
        raise ValueError("dt_ms must be finite and positive.")
    if start_ms is None and end_ms is None:
        raise ValueError("A window needs at least one bound.")
    for name, value in (("start_ms", start_ms), ("end_ms", end_ms)):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and non-negative.")
    start_frame = 0 if start_ms is None else int(np.ceil(start_ms / sampling_period_ms))
    end_frame = frame_count - 1 if end_ms is None else int(np.floor(end_ms / sampling_period_ms))
    if not (0 <= start_frame < end_frame < frame_count):
        raise ValueError(f"Empty, out-of-range or too short window: frames {start_frame}:{end_frame} of {frame_count}.")
    return start_frame, end_frame


@dataclass
class Trace:
    recording_id: str
    channel: str
    kind: str
    analysis_window_id: str
    protocol: str
    dt_ms: float
    values: np.ndarray = field(repr=False)
    start: int
    end: int
    anchor_frame: int
    anchor_time_ms: float
    derived: bool = False
    modified_frames: tuple[int, ...] = ()
    window_start_ms: float | None = None
    window_end_ms: float | None = None
    rhythm_class_override: str = ""
    uniform_eligible: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.recording_id, self.channel, self.analysis_window_id)


def load_values(study: Study, sample: dict, cache_dir: Path | None = None,
                extracted: dict | None = None) -> tuple[np.ndarray, float]:
    """The raw trace of a sample and its frame period.

    For a video sample, ``extracted`` (when given) receives ``{(recording, channel): ExtractedTrace}`` (ROI mean,
    background, signal) and ``{("roi", recording, channel): (saved ROI file, Roi, reference image, video channel name)}``; the values returned are unchanged.
    """

    path = study.folder / sample["file"]
    suffix = path.suffix.casefold()
    dt = float(sample["dt_ms"]) if sample["dt_ms"] else None
    if suffix == ".npy":
        array = np.load(path, mmap_mode="r")
        if array.ndim == 1:
            if dt is None:
                raise ValueError(f"{sample['file']}: dt_ms is required for a trace file")
            if sample["roi"]:
                raise ValueError(f"{sample['file']}: an ROI applies only to a video, not to a trace file")
            return np.load(path), dt
    if suffix in (".csv", ".txt"):
        if sample["roi"]:
            raise ValueError(f"{sample['file']}: an ROI applies only to a video, not to a trace file")
        frame = pd.read_csv(path, header=None, sep=r"[,;\t]", engine="python", dtype=str)
        values = pd.to_numeric(frame.iloc[:, -1], errors="coerce")
        values = values.iloc[1:] if pd.isna(values.iloc[0]) else values
        return values.to_numpy(float), dt  # type: ignore[return-value]
    return _video_trace(study, sample, dt, cache_dir, extracted)


def _video_trace(study: Study, sample: dict, dt: float | None, cache_dir: Path | None,
                 extracted: dict | None = None) -> tuple[np.ndarray, float]:
    """Mean trace of a video channel inside the sample's ROI file, else an automatic ROI (single-video rules)."""

    from ..extraction import extract_trace
    from ..readers import open_recording
    from ..video import _prepare_roi

    path = study.folder / sample["file"]
    recording = open_recording(path, dt_ms=dt)
    try:
        if sample["channel"] in recording.channels:
            name = sample["channel"]
        elif len(recording.channels) == 1:
            name = next(iter(recording.channels))
        else:
            raise KeyError(f"{sample['file']}: channel {sample['channel']} not found ({list(recording.channels)})")
        roi_dir = (cache_dir or study.folder) / "rois"
        warnings: list[str] = []
        given = study.folder / sample["roi"] if sample["roi"] else "auto"
        roi, roi_path = _prepare_roi(recording, [name], [], given, roi_dir, None, 0.0, warnings,
                                     look_beside_recording=False)[:2]
        trace = extract_trace(recording.channels[name], roi)
        if extracted is not None:
            extracted[(sample["recording"], sample["channel"])] = trace
            image = recording.channels[name].reference_image(100).astype(float)
            extracted[("roi", sample["recording"], sample["channel"])] = (roi_path, roi, image, name)
        return trace.signal, recording.dt_ms
    finally:
        recording.close()


def build_traces(study: Study, cache_dir: Path | None = None,
                 extracted: dict | None = None) -> tuple[list[Trace], pd.DataFrame, dict]:
    """Every trace to measure, a table describing them and the raw values per sample (``extracted``: see
    ``load_values``)."""

    windows = study.decisions.trace_windows
    own = {(r["recording_id"], r["channel"]): r for r in windows.to_dict("records") if not r["analysis_window_id"]}
    children: dict[tuple[str, str], list[dict]] = {}
    for row in windows.to_dict("records"):
        if row["analysis_window_id"]:
            children.setdefault((row["recording_id"], row["channel"]), []).append(row)
    traces: list[Trace] = []
    raw_values: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
    for sample in study.samples.to_dict("records"):
        key = (sample["recording"], sample["channel"])
        if not sample["file"]:
            if key in own or key in children:
                raise ValueError(f"decisions/trace_windows.csv: {key} has no trace file")
            continue
        values, dt = load_values(study, sample, cache_dir, extracted)
        raw_values[key] = (values, dt)
        n = len(values)
        anchor = int(float(sample["start_frame"])) if sample["start_frame"] else 0
        end = min(n - 1, int(float(sample["end_frame"]))) if sample["end_frame"] else n - 1
        anchor_time = float(sample["start_time_ms"]) if sample["start_time_ms"] else anchor * dt
        current, modified, derived = values, (), False
        start, stop = anchor, end
        window_ms: tuple[float | None, float | None] = (None, None)
        change = own.get(key)
        if change:
            current, modified, start, stop, window_ms = _apply(current, dt, change, anchor, end, key)
            derived = True
        traces.append(Trace(key[0], key[1], sample["kind"], "", sample["protocol"], dt, current, start, stop,
                            anchor, anchor_time, derived=derived, modified_frames=modified,
                            window_start_ms=window_ms[0], window_end_ms=window_ms[1]))
        for child in children.get(key, []):
            values_c, modified_c, start_c, stop_c, window_c = _apply(current, dt, child, anchor, end, key)
            traces.append(Trace(key[0], key[1], sample["kind"], child["analysis_window_id"], sample["protocol"], dt,
                                values_c, start_c, stop_c, anchor, anchor_time, derived=True,
                                modified_frames=modified_c, window_start_ms=window_c[0], window_end_ms=window_c[1],
                                rhythm_class_override=child["rhythm_class"],
                                uniform_eligible=child["uniform_eligible"]))
    table = pd.DataFrame([{
        "recording_id": t.recording_id, "channel": t.channel, "kind": t.kind, "analysis_window_id": t.analysis_window_id,
        "protocol": t.protocol, "dt_ms": t.dt_ms, "frame_count": len(t.values), "start_frame": t.start,
        "end_frame": t.end, "anchor_frame": t.anchor_frame, "anchor_time_ms": t.anchor_time_ms,
        "derived": t.derived, "superseded_by_windows": (not t.analysis_window_id
                                                        and (t.recording_id, t.channel) in children),
        "window_start_ms": "" if t.window_start_ms is None else t.window_start_ms,
        "window_end_ms": "" if t.window_end_ms is None else t.window_end_ms,
        "modified_frames_json": json.dumps(list(t.modified_frames)), "rhythm_class_override": t.rhythm_class_override,
        "uniform_eligible": t.uniform_eligible,
    } for t in traces])
    return traces, table, raw_values


def _apply(values: np.ndarray, dt: float, decision: dict, anchor: int, end: int, key) -> tuple:
    current, modified = values.copy(), ()
    if decision["repair_terminal_frames"]:
        current, modified = repair_terminal_corrupt_frames(current, max_frames=int(float(decision["repair_terminal_frames"])))
        if not modified:
            raise ValueError(f"decisions/trace_windows.csv: no corrupt terminal frames found for {key}")
    start, stop = anchor, end
    start_ms = float(decision["start_ms"]) if decision["start_ms"] else None
    end_ms = float(decision["end_ms"]) if decision["end_ms"] else None
    if start_ms is not None or end_ms is not None:
        first, last = analysis_window_frames(frame_count=len(current), sampling_period_ms=dt, start_ms=start_ms,
                                             end_ms=end_ms)
        start, stop = max(start, first), min(stop, last)
    return current, modified, start, stop, (start_ms, end_ms)
