"""Public entry point: measure one optical trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import __version__
from .config import EngineConfig, load_config
from .trace import ReferenceEvents, measure_window


@dataclass(frozen=True)
class TraceResult:
    """Every table of one measured trace window, plus the parameters used.

    ``events``, ``beats`` and ``beat_metrics`` hold one row per event, beat and
    beat x metric; ``rhythm``, ``signal_quality``, ``detectability``,
    ``metric_quality`` and ``recovery`` hold one row each (``detectability``
    and ``recovery`` are empty when disabled or not applicable); ``qc`` holds
    one row per signal-QC rule. Frames named ``*_frame`` are relative to the
    analysed window; ``*_frame_trace`` are frames of the whole input trace.
    ``reference`` can be passed as ``reference_events`` to another trace of
    the same preparation and clock.
    """

    kind: str
    events: pd.DataFrame
    beats: pd.DataFrame
    beat_metrics: pd.DataFrame
    rhythm: pd.DataFrame
    signal_quality: pd.DataFrame
    qc: pd.DataFrame
    detectability: pd.DataFrame
    metric_quality: pd.DataFrame
    recovery: pd.DataFrame
    reference: ReferenceEvents
    normalization: dict[str, object]
    parameters: dict[str, object] = field(repr=False)
    config_hash: str = ""
    engine_version: str = __version__


def _frame(rows: Sequence[Mapping[str, object]] | Mapping[str, object] | None) -> pd.DataFrame:
    if rows is None:
        return pd.DataFrame()
    if isinstance(rows, Mapping):
        rows = [rows]
    return pd.DataFrame(list(rows))


def measure_trace(
    trace: np.ndarray,
    dt_ms: float,
    kind: str,
    *,
    pulses_ms: np.ndarray | Sequence[float] | None = None,
    window: tuple[int, int] | None = None,
    time_anchor: tuple[int, float] = (0, 0.0),
    reference_events: ReferenceEvents | None = None,
    excluded_beats: Mapping[int, str] | None = None,
    rhythm_override: str | None = None,
    confirmed_frequency_hz: float | None = None,
    nominal_frequency_hz: float | None = None,
    config: EngineConfig | Mapping | str | Path | None = None,
) -> TraceResult:
    """Measure one raw fluorescence trace of signal ``kind`` (``"voltage"`` or ``"calcium"``).

    Parameters
    ----------
    trace:
        The whole raw trace (camera counts), one value per frame. It is
        normalised as a whole (median, p1-p99 range) before measuring.
    dt_ms:
        Frame period in milliseconds.
    pulses_ms:
        Stimulus pulse times on the pulse clock (see ``time_anchor``); only
        pulses inside the window are used. ``None`` for unpaced traces.
    window:
        ``(start_frame, end_frame)``, inclusive, of the frames to analyse;
        the whole trace by default.
    time_anchor:
        ``(frame, time_ms)``: frame ``f`` occurs at
        ``time_ms + (f - frame) * dt_ms`` on the pulse clock. The default
        ``(0, 0.0)`` puts frame 0 at time 0.
    reference_events:
        Event times of a reference trace of the same preparation (for example
        ``TraceResult.reference`` of the voltage trace when measuring calcium).
        When the reference followed the pacing 1:1 and this trace's own
        detection finds fewer than 80% of its events, the events are taken
        from the reference times refined onto this trace's peaks.
    excluded_beats:
        ``{event_frame_trace: reason}``: beats whose metrics are withheld
        (rows kept, status ``not_measured``). The frame must be one of the
        events first detected on this trace.
    rhythm_override:
        A reviewed rhythm class that replaces the automatic one; the automatic
        class is kept in ``automatic_rhythm_class``.
    confirmed_frequency_hz:
        Pacing frequency reported in the rhythm row (descriptive only).
    nominal_frequency_hz:
        Nominal pacing frequency, needed by transient detectability.
    config:
        An ``EngineConfig`` from ``load_config``, or overrides (mapping or JSON
        path) of the packaged defaults.
    """

    kind = str(kind).lower()
    engine = config if isinstance(config, EngineConfig) else load_config(kind, config)
    if engine.kind != kind:
        raise ValueError(f"config was resolved for kind {engine.kind!r}, not {kind!r}")
    raw = np.asarray(trace, dtype=float)
    if raw.ndim != 1 or len(raw) < 4:
        raise ValueError("trace must be a 1-D array of at least 4 frames")
    start, end = (0, len(raw) - 1) if window is None else (int(window[0]), int(window[1]))
    anchor_frame, anchor_time_ms = int(time_anchor[0]), float(time_anchor[1])
    pulses = None if pulses_ms is None else np.asarray(pulses_ms, dtype=float)
    excluded = None if excluded_beats is None else {int(frame) - start: reason for frame, reason in excluded_beats.items()}
    measured = measure_window(
        raw, float(dt_ms), kind, start=start, end=end, anchor_frame=anchor_frame, anchor_time_ms=anchor_time_ms,
        pulse_times_ms=pulses, measurement_config=engine.measurement, qc_profile=engine.signal_qc,
        paced_recovery_parameters=engine.paced_recovery, reference=reference_events,
        excluded_frames=excluded, confirmed_frequency_hz=confirmed_frequency_hz,
        nominal_frequency_hz=nominal_frequency_hz,
        transient_detectability_config=engine.transient_detectability,
        adc_min=engine.adc_min, adc_max=engine.adc_max, duration_prefix=engine.duration_prefix,
        lower_percentile=engine.lower_percentile, upper_percentile=engine.upper_percentile,
    )
    events = _frame(measured.events).rename(columns={
        "event_frame_segment": "event_frame", "event_frame_recording": "event_frame_trace",
        "event_time_ms_segment": "event_time_ms", "event_time_ms_recording": "event_time_ms_clock",
    })
    beats = _frame(measured.beats).rename(columns={
        "segment_start_frame": "window_start_frame", "event_frame_recording": "event_frame_trace",
    })
    rhythm = {key: value for key, value in measured.rhythm.items() if key not in ("start_frame", "end_frame")}
    rhythm = {
        **{key: value for key, value in rhythm.items()
           if key not in ("segment_start_frame", "segment_end_frame", "pulse_count_in_segment")},
        "window_start_frame": rhythm["segment_start_frame"], "window_end_frame": rhythm["segment_end_frame"],
        "pulse_count_in_window": rhythm["pulse_count_in_segment"],
    }
    metric_quality = dict(measured.metric_quality)
    automatic = rhythm["rhythm_class"]
    for row in (rhythm, metric_quality):
        row["automatic_rhythm_class"] = automatic
        row["rhythm_class_source"] = "automatic"
        if rhythm_override:
            row["rhythm_class"] = str(rhythm_override)
            row["rhythm_class_source"] = "override"
    recovery = None if measured.recovery is None else {
        key.replace("_segment_json", "_json"): value for key, value in measured.recovery.items()
    }
    return TraceResult(
        kind=kind,
        events=events,
        beats=beats,
        beat_metrics=_frame(measured.beat_metrics),
        rhythm=_frame(rhythm),
        signal_quality=_frame({"kind": kind, **measured.signal_quality}),
        qc=_frame([assertion.as_dict() for assertion in measured.qc_assertions]),
        detectability=_frame(None if measured.detectability is None else {"kind": kind, **measured.detectability}),
        metric_quality=_frame({"kind": kind, **metric_quality}),
        recovery=_frame(recovery),
        reference=measured.reference,
        normalization=measured.normalization,
        parameters=engine.parameters,
        config_hash=engine.config_hash,
        engine_version=__version__,
    )
