"""Region traces and their measurement on the beats of the whole ROI.

A region trace is built as the ROI trace is (``extraction``): the mean of the region pixels on the same frames and
binning, minus the background trace of the ROI when the ROI trace had its background subtracted. With 2x2 binning
the regions are cut on the binned mask, and the full-resolution label image gives each 2x2 block its label, so the
binned region is exactly the region that was cut.

Each region is measured with ``measure_trace`` with the arguments of the ROI trace (pulses, window, frequency,
configuration) and the event times of the whole ROI of the same channel as reference events, marked as followed
1:1, so that it is measured on the beats of the whole ROI. ``measure_trace`` uses reference events only when the
trace's own detection finds fewer than 80 % of them, and a noisy region finds more (its noise peaks), so the
region's own event detection is switched off (``region_config``: prominence factor 1e12, nothing passes): the
engine then always takes the whole-ROI events, each refined onto the region's highest peak within
min(100 ms, 0.36 x the median interval) of it (``trace.refine_target_events_from_reference``). With stimulus
pulses the paced detector may still find the events itself, one per pulse. Each region beat is then given the
number of the whole-ROI beat it pairs with (``match_whole_beats``: the cycle rule of ``video_tables``), so every
region shares beat numbers and cycles with the main table; a region beat with no whole-ROI partner has none.

Added per beat: ``F0``, the mean of the measured region trace over the 3 frames centred on the beat's trough
(the trough frame clipped to the trace, as in the organoid analysis); ``amplitude_counts``, the beat's amplitude in
camera counts on the measured trace itself: ``amplitude_raw`` of ``analysis.raw_event_amplitudes`` on the analysed
frames of the trace at the beat's own event frames (the whole-ROI events refined onto the region's peaks), with the
pre/post-event and trough options of the configuration, as ``trace.py`` measures ``segment_raw``; and
``dF_F0_pct`` =
``amplitude_counts / F0 x 100`` (blank when ``F0`` <= 0 or not finite). The ``raw_amplitude`` column of the beat
tables is not used: it is measured on the normalised trace.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..analysis import raw_event_amplitudes
from ..api import TraceResult, measure_trace
from ..config import EngineConfig, _as_mapping, load_config
from ..measurements import TraceMeasurementConfig
from ..roi import bin_mask
from ..trace import ReferenceEvents
from ..video_tables import assign_cycles
from .geometry import Layers, concentric_layers, parallel_layers

GEOMETRIES = ("concentric", "parallel")
# Applied on top of the user's overrides for every region trace: no event passes the region's own detection, so
# the engine takes the whole-ROI events refined onto the region's peaks (see the module doc).
REGION_PROMINENCE_FACTOR = 1e12


def region_config(kind: str, overrides: Mapping | str | Path | None = None) -> EngineConfig:
    """The configuration of a region trace: the ROI trace's (``overrides`` as given to the main analysis) with the
    region's own event detection switched off."""

    user = copy.deepcopy(_as_mapping(overrides))
    kinds = dict(user.get("kinds") or {})
    section = dict(kinds.get(str(kind).lower()) or {})
    section["event_detection"] = {**dict(section.get("event_detection") or {}),
                                  "prominence_factor": REGION_PROMINENCE_FACTOR}
    kinds[str(kind).lower()] = section
    user["kinds"] = kinds
    return load_config(kind, user)


@dataclass
class LayerMap:
    """Layers cut on the measured image. ``grid``: the layers on that image (binned when ``binning`` = 2);
    ``labels``: the full-resolution int16 label image (frame shape of the ROI); ``regions``: per layer ``label``,
    ``n_px`` (pixels of the measured image), ``area_um2`` (``None`` without a pixel size), ``depth_from``,
    ``depth_to``; ``um_per_px``: the full-resolution pixel size; ``binning``."""

    grid: Layers
    labels: np.ndarray
    regions: list[dict[str, object]]
    um_per_px: float | None
    binning: int

    @property
    def geometry(self) -> dict[str, object]:
        return self.grid.geometry


def expand_labels(grid_labels: np.ndarray, shape: tuple[int, int], binning: int) -> np.ndarray:
    """Full-resolution labels of a label image of the measured grid (each 2x2 block takes its label; an odd last
    row or column, dropped by binning, is 0)."""

    grid_labels = np.asarray(grid_labels, dtype=np.int16)
    if binning == 1:
        return grid_labels.copy()
    if binning != 2:
        raise ValueError("binning must be 1 or 2")
    out = np.zeros(shape, dtype=np.int16)
    block = np.kron(grid_labels, np.ones((2, 2), dtype=np.int16))
    out[: block.shape[0], : block.shape[1]] = block
    return out


def layer_labels(mask: np.ndarray, um_per_px: float | None, *, binning: int = 1, geometry: str = "concentric",
                 n_layers: int = 5, edge_exclusion_um: float = 10.0, direction: str = "long_axis",
                 angle_deg: float | None = None) -> LayerMap:
    """The layers of a full-resolution ROI ``mask`` on the measured image (binned when ``binning`` = 2)."""

    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {GEOMETRIES}")
    if binning not in (1, 2):
        raise ValueError("binning must be 1 or 2")
    mask = np.asarray(mask, dtype=bool)
    grid_mask = bin_mask(mask, binning)
    grid_um = None if um_per_px is None else float(um_per_px) * binning
    if geometry == "concentric":
        if grid_um is None:
            raise ValueError("concentric layers need the pixel size (the edge exclusion is in micrometres)")
        grid = concentric_layers(grid_mask, grid_um, n_layers, edge_exclusion_um)
    else:
        grid = parallel_layers(grid_mask, n_layers, direction=direction, angle_deg=angle_deg)
    regions = [{"label": r["label"], "n_px": r["n_px"],
                "area_um2": None if grid_um is None else float(r["n_px"] * grid_um ** 2),
                "depth_from": r["depth_from"], "depth_to": r["depth_to"]} for r in grid.regions]
    return LayerMap(grid, expand_labels(grid.labels, mask.shape, binning), regions,
                    None if um_per_px is None else float(um_per_px), binning)


def region_signals(channel, labels: np.ndarray, region_labels: Sequence[str], *, binning: int,
                   background: np.ndarray | None, chunk_frames: int = 64) -> dict[str, np.ndarray]:
    """The measured trace of every region ``Lk`` of the full-resolution ``labels`` (one pass over the video):
    mean of the region pixels (``extraction.roi_means``) minus ``background`` (the ROI's background trace) when
    given. An empty region gets an all-NaN trace."""

    from ..extraction import roi_means

    labels = np.asarray(labels)
    masks = {name: labels == int(name[1:]) for name in region_labels}
    present = [name for name, m in masks.items() if bin_mask(m, binning).any()]
    means = roi_means(channel, [masks[name] for name in present], binning=binning,
                      chunk_frames=chunk_frames) if present else []
    out: dict[str, np.ndarray] = {}
    for name in region_labels:
        if name in present:
            raw = means[present.index(name)]
            out[name] = raw - background if background is not None else raw.copy()
        else:
            out[name] = np.full(channel.n_frames, np.nan)
    return out


def reference_times_ms(result: TraceResult) -> np.ndarray:
    """Event times of a measured trace on its pulse clock (every event, recovered ones included)."""

    if not len(result.events):
        return np.array([], dtype=float)
    return np.sort(pd.to_numeric(result.events.event_time_ms_clock, errors="coerce").dropna().to_numpy(float))


def measure_region(signal: np.ndarray, dt_ms: float, kind: str, whole_times_ms: Sequence[float], *,
                   pulses_ms: np.ndarray | None = None, window: tuple[int, int] | None = None,
                   frequency_hz: float | None = None,
                   config: Mapping | str | Path | None = None) -> TraceResult:
    """``measure_trace`` of a region trace on the whole-ROI events (see module doc). ``pulses_ms``, ``window``,
    ``frequency_hz`` and ``config`` (the overrides of the main analysis) are those of the ROI trace."""

    reference = ReferenceEvents(times_ms=np.asarray(whole_times_ms, dtype=float), paced_1_to_1=True)
    return measure_trace(np.asarray(signal, dtype=float), float(dt_ms), kind, pulses_ms=pulses_ms, window=window,
                         reference_events=reference, confirmed_frequency_hz=frequency_hz,
                         nominal_frequency_hz=frequency_hz, config=region_config(kind, config))


def empty_f0() -> pd.DataFrame:
    return pd.DataFrame({"beat_index": pd.Series(dtype=int), "F0": pd.Series(dtype=float),
                         "amplitude_counts": pd.Series(dtype=float), "dF_F0_pct": pd.Series(dtype=float)})


def event_amplitudes_counts(result: TraceResult, signal: np.ndarray, dt_ms: float,
                            event_frames: Sequence[int]) -> np.ndarray:
    """``amplitude_raw`` (camera counts) of ``raw_event_amplitudes`` on the analysed frames of the measured
    ``signal`` at ``event_frames`` (frames of the whole trace), with the configuration's pre/post-event and trough
    options, as ``trace.measure_window`` measures ``segment_raw``. One value per event frame (NaN outside)."""

    frames = np.asarray(event_frames, dtype=float)
    out = np.full(len(frames), np.nan)
    if not len(frames) or not len(result.rhythm):
        return out
    start = int(result.rhythm.window_start_frame.iloc[0])
    end = int(result.rhythm.window_end_frame.iloc[0])
    inside = np.isfinite(frames) & (frames >= start) & (frames <= end)
    if not inside.any():
        return out
    config = TraceMeasurementConfig.from_mapping(result.parameters)
    segment = np.asarray(signal, dtype=float)[start:end + 1]
    relative = frames[inside].astype(int) - start
    table = raw_event_amplitudes(segment, relative, dt_ms, pre_event_ms=config.pre_event_ms,
                                 post_event_ms=config.post_event_ms, trough_lookback_ms=config.trough_lookback_ms,
                                 trough_skip_leading_ms=config.trough_skip_leading_ms)
    values = pd.to_numeric(table.get("amplitude_raw", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
    if len(values) == int(inside.sum()):
        out[inside] = values
    return out


def beat_f0(result: TraceResult, signal: np.ndarray, dt_ms: float,
            whole_event_frames: Sequence[int] | None = None, at: str = "beat") -> pd.DataFrame:
    """``beat_index``, ``F0``, ``amplitude_counts`` and ``dF_F0_pct`` of every beat of ``result`` measured on
    ``signal`` (see the module doc). ``whole_event_frames``: the event frames of the whole ROI (frames of the whole
    trace); ``None`` for the whole ROI itself (its own events). ``at``: where the amplitude is measured, ``"beat"``
    (default: at the beat's own event frame, the frames ``measure_trace`` measured the trace on) or ``"whole"`` (at
    the whole-ROI event frame the beat pairs with; kept for the validation: at 36 ms frames it misses the peak of a
    region whose peak is 1-2 frames from the whole-ROI event)."""

    if at not in ("beat", "whole"):
        raise ValueError("at must be 'beat' or 'whole'")

    beats = result.beats
    if not len(beats):
        return empty_f0()
    signal = np.asarray(signal, dtype=float)
    start = pd.to_numeric(beats.window_start_frame, errors="coerce").to_numpy(float)
    trough = start + np.round(pd.to_numeric(beats.trough_time_ms, errors="coerce").to_numpy(float) / dt_ms)
    f0 = np.full(len(beats), np.nan)
    for i, frame in enumerate(trough):
        if np.isfinite(frame):
            f = int(np.clip(frame, 1, len(signal) - 2))
            f0[i] = float(np.mean(signal[f - 1:f + 2]))
    beat_frames = pd.to_numeric(beats.event_frame_trace, errors="coerce").to_numpy(float)
    if whole_event_frames is None:
        whole = np.sort(pd.to_numeric(result.events.event_frame_trace, errors="coerce").dropna().to_numpy(float)) \
            if len(result.events) else beat_frames[np.isfinite(beat_frames)]
    else:
        whole = np.sort(np.asarray(whole_event_frames, dtype=float))
    if at == "beat":
        counts = event_amplitudes_counts(result, signal, dt_ms, beat_frames)
    else:
        amplitudes = event_amplitudes_counts(result, signal, dt_ms, whole)
        index = match_whole_beats(beat_frames * dt_ms, whole * dt_ms)
        counts = np.array([amplitudes[i] if i >= 0 else np.nan for i in index], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(np.isfinite(f0) & (f0 > 0), counts / f0 * 100.0, np.nan)
    pct[~np.isfinite(pct)] = np.nan
    return pd.DataFrame({"beat_index": beats.beat_index.to_numpy(), "F0": f0, "amplitude_counts": counts,
                         "dF_F0_pct": pct})


def match_whole_beats(region_times_ms: Sequence[float], whole_times_ms: Sequence[float]) -> np.ndarray:
    """For each region beat (event times), the index (0-based) of the whole-ROI beat it pairs with, or -1.

    The cycle rule of ``video_tables.assign_cycles`` with the whole ROI first: nearest event times closer than half
    the median whole-ROI beat interval, each beat paired at most once, closest pairs first."""

    whole = np.asarray(whole_times_ms, dtype=float)
    region = np.asarray(region_times_ms, dtype=float)
    if not len(region):
        return np.array([], dtype=int)
    cycles, _ = assign_cycles({"whole": whole, "region": region})
    by_cycle = {int(c): i for i, c in enumerate(cycles["whole"])}
    return np.array([by_cycle.get(int(c), -1) for c in cycles["region"]], dtype=int)


def metric_medians(result: TraceResult, prefix: str) -> dict[str, dict[str, object]]:
    """Medians and counts of the measured beats (the rule of the main ``summary.csv``, ``video._metric_medians``)."""

    metrics = result.beat_metrics
    out: dict[str, dict[str, object]] = {}
    if not len(metrics):
        return out
    measured = metrics[metrics.measurement_status == "measured"]
    for name in (f"{prefix}50", f"{prefix}75", f"{prefix}90", "rise_time", "tau"):
        values = pd.to_numeric(measured.loc[measured.metric_name == name, "metric_value"], errors="coerce").dropna()
        out[name] = {"median": float(values.median()) if len(values) else None, "n": int(len(values))}
    return out


def df_f0_median(result: TraceResult, extras: pd.DataFrame) -> tuple[float | None, int]:
    """Median and count of ``dF_F0_pct`` over the beats whose ``raw_amplitude`` is measured."""

    metrics = result.beat_metrics
    if not len(metrics) or not len(extras):
        return None, 0
    measured = set(metrics.loc[metrics.metric_name.eq("raw_amplitude") & metrics.measurement_status.eq("measured"),
                               "beat_index"].astype(int))
    values = extras.loc[extras.beat_index.astype(int).isin(measured), "dF_F0_pct"].dropna()
    return (float(values.median()) if len(values) else None), int(len(values))
