"""Events, beats, per-beat metrics, rhythm and signal quality of one trace.

This is the per-trace body of the measurement engine: whole-trace
normalisation, event detection with optional stimulus pulses, optional
refinement of the events on the event times of a reference trace, paced-gap
recovery, per-beat measurement, signal quality and transient detectability.
It reads no files and knows no study layout.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .analysis import detect_events, raw_event_amplitudes, recover_paced_gap_events
from .measurements import DURATION_PREFIX, TraceMeasurementConfig, measure_beats
from .qc import QCAssertion
from .signal_qc import compute_signal_quality, evaluate_signal_qc
from .trace_processing import derive_duration_trace
from .transient_detectability import TransientDetectabilityConfig, measure_transient_detectability


@dataclass(frozen=True)
class ReferenceEvents:
    """Event times of a reference trace of the same preparation and clock.

    ``times_ms`` are on the pulse clock shared with the target trace;
    ``paced_1_to_1`` says whether the reference followed the pacing 1:1.
    """

    times_ms: np.ndarray
    paced_1_to_1: bool


def refine_target_events_from_reference(
    target_signal: np.ndarray,
    *,
    target_dt_ms: float,
    target_start_time_ms: float,
    reference_event_times_ms: np.ndarray,
    independent_event_frames: np.ndarray,
) -> np.ndarray:
    """Refine reference event times onto the target trace's peaks, including small alternant beats."""

    signal = np.asarray(target_signal, dtype=float)
    reference = np.asarray(reference_event_times_ms, dtype=float)
    independent = np.asarray(independent_event_frames, dtype=int)
    if len(reference) < 3 or signal.ndim != 1:
        return independent
    independent_times = target_start_time_ms + independent * target_dt_ms
    latencies = []
    for target_time in independent_times:
        preceding = reference[reference <= target_time]
        if len(preceding):
            latency = float(target_time - preceding[-1])
            if 0 <= latency <= 200:
                latencies.append(latency)
    latency_ms = float(np.median(latencies)) if latencies else 0.0
    centres_ms = reference + latency_ms
    median_interval = float(np.median(np.diff(reference)))
    radius_ms = min(100.0, 0.36 * median_interval)
    refined: list[int] = []
    for centre_ms in centres_ms:
        centre = int(round((centre_ms - target_start_time_ms) / target_dt_ms))
        radius = max(2, int(round(radius_ms / target_dt_ms)))
        lo, hi = max(0, centre - radius), min(len(signal), centre + radius + 1)
        if hi - lo < 3 or not np.isfinite(signal[lo:hi]).any():
            continue
        window = signal[lo:hi]
        candidates, properties = find_peaks(window, prominence=0)
        if len(candidates):
            frame = lo + int(candidates[int(np.argmax(properties["prominences"]))])
        else:
            frame = lo + int(np.nanargmax(window))
        if not refined or frame > refined[-1]:
            refined.append(frame)
    return np.asarray(refined, dtype=int)


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return frame.where(pd.notna(frame), None).to_dict(orient="records") if not frame.empty else []


@dataclass(frozen=True)
class WindowMeasurement:
    events: list[dict[str, object]]
    beats: list[dict[str, object]]
    beat_metrics: list[dict[str, object]]
    rhythm: dict[str, object]
    signal_quality: dict[str, object]
    qc_assertions: list[QCAssertion]
    metric_quality: dict[str, object]
    detectability: dict[str, object] | None
    recovery: dict[str, object] | None
    normalization: dict[str, object]
    reference: ReferenceEvents
    duration_values: np.ndarray


def measure_window(
    raw: np.ndarray,
    dt_ms: float,
    kind: str,
    *,
    start: int,
    end: int,
    anchor_frame: int,
    anchor_time_ms: float,
    pulse_times_ms: np.ndarray | None,
    measurement_config: TraceMeasurementConfig,
    qc_profile: Mapping[str, object],
    paced_recovery_parameters: Mapping[str, object] | None,
    reference: ReferenceEvents | None,
    excluded_frames: Mapping[int, str] | None,
    confirmed_frequency_hz: float | None,
    nominal_frequency_hz: float | None,
    transient_detectability_config: TransientDetectabilityConfig | None,
    adc_min: float | None = 0,
    adc_max: float | None = 65535,
    duration_prefix: str | None = None,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> WindowMeasurement:
    """Measure frames ``start..end`` (inclusive) of a whole raw trace of signal ``kind``.

    The time of frame ``f`` on the pulse clock is
    ``anchor_time_ms + (f - anchor_frame) * dt_ms``. ``excluded_frames`` maps
    event frames of the window (as first detected, before paced-gap recovery)
    to a reason.
    """

    raw = np.asarray(raw, dtype=float)
    if not (0 <= start < end < len(raw)):
        raise ValueError(f"Invalid protocol window: {start}:{end} of {len(raw)}")
    duration = derive_duration_trace(raw, lower_percentile=lower_percentile, upper_percentile=upper_percentile)
    prefix = DURATION_PREFIX[kind] if duration_prefix is None else str(duration_prefix)
    segment_signal = duration.values[start:end + 1]
    segment_raw = raw[start:end + 1]
    start_time_ms = anchor_time_ms + (start - anchor_frame) * dt_ms
    end_time_ms = anchor_time_ms + (end - anchor_frame) * dt_ms
    absolute_pulses = np.asarray(sorted(pulse_times_ms if pulse_times_ms is not None else []), dtype=float)
    absolute_pulses = absolute_pulses[(absolute_pulses >= start_time_ms) & (absolute_pulses <= end_time_ms)]
    relative_pulses = absolute_pulses - start_time_ms if len(absolute_pulses) else None
    independently_detected = detect_events(
        segment_signal, dt_ms, pulse_times_ms=relative_pulses,
        **measurement_config.detection.__dict__,
    )
    detected = independently_detected
    event_source = "independent_detection"
    if reference is not None:
        reference_events = np.asarray(reference.times_ms, dtype=float)
        if bool(reference.paced_1_to_1) and len(independently_detected) < 0.80 * len(reference_events):
            refined = refine_target_events_from_reference(
                segment_signal, target_dt_ms=dt_ms, target_start_time_ms=start_time_ms,
                reference_event_times_ms=reference_events,
                independent_event_frames=independently_detected,
            )
            if len(refined) == len(reference_events):
                detected = refined
                event_source = "reference_peak_refinement"
    pulse_count_for_reference = 0 if relative_pulses is None else len(relative_pulses)
    expected_for_reference = max(0, pulse_count_for_reference - 1)
    tolerance_for_reference = max(1, int(np.ceil(0.10 * expected_for_reference)))
    own_reference = ReferenceEvents(
        times_ms=start_time_ms + detected * dt_ms,
        paced_1_to_1=bool(expected_for_reference > 0 and abs(len(detected) - expected_for_reference) <= tolerance_for_reference),
    )
    # Keep the events as first detected: recovery must not alter the
    # reference events another trace may be refined on.
    original_detected = detected.copy()
    recovery = None
    if paced_recovery_parameters is not None and relative_pulses is not None:
        detected = recover_paced_gap_events(
            segment_signal, dt_ms, relative_pulses, original_detected,
            **paced_recovery_parameters,
        )
        recovery = {
            "original_event_count": len(original_detected),
            "recovered_event_count": len(detected) - len(original_detected),
            "recovered_frames_segment_json": json.dumps([int(frame) for frame in sorted(set(detected) - set(original_detected))]),
            "recovery_status": "events_added" if len(detected) > len(original_detected) else "unchanged",
            "recovery_parameter_hash": hashlib.sha256(json.dumps(
                dict(paced_recovery_parameters), sort_keys=True, separators=(",", ":")
            ).encode()).hexdigest(),
        }
    original_frames = set(original_detected)

    def source_for_frame(frame: int) -> str:
        return event_source if frame in original_frames else "paced_gap_recovery"

    excluded_beats: dict[int, str] = {}
    for frame, reason in (excluded_frames or {}).items():
        if int(frame) not in original_frames:
            raise ValueError(f"Beat exclusion at frame {frame} does not match a detected event")
        # Exclusions stay attached to the event frame, even when added
        # events change its ordinal position.
        current_index = int(np.searchsorted(detected, int(frame))) + 1
        excluded_beats[current_index] = str(reason)
    result = measure_beats(
        segment_signal, dt_ms, kind, confirmed_frequency_hz=confirmed_frequency_hz,
        pulse_times_ms=relative_pulses, config=measurement_config, event_frames=detected,
        excluded_beats=excluded_beats, duration_prefix=prefix,
    )
    raw_amplitudes = raw_event_amplitudes(
        segment_raw, detected, dt_ms, pre_event_ms=measurement_config.pre_event_ms,
        post_event_ms=measurement_config.post_event_ms,
        trough_lookback_ms=measurement_config.trough_lookback_ms,
        trough_skip_leading_ms=measurement_config.trough_skip_leading_ms,
    )
    events = [
        {"event_index": event_index, "event_frame_segment": int(frame),
         "event_frame_recording": int(start + frame), "event_time_ms_segment": float(frame * dt_ms),
         "event_time_ms_recording": float(start_time_ms + frame * dt_ms),
         "event_source": source_for_frame(frame)}
        for event_index, frame in enumerate(detected, 1)
    ]
    beat_records = _records(result.beats)
    for item in beat_records:
        item.update({"segment_start_frame": start, "event_frame_recording": start + int(item["event_frame"]),
                     "event_source": source_for_frame(int(item["event_frame"]))})
    detectability = None
    if transient_detectability_config is not None:
        detectability = {
            "sampling_period_ms": dt_ms,
            **measure_transient_detectability(
                duration.values,
                np.asarray([int(item["event_frame_recording"]) for item in beat_records], dtype=int),
                dt_ms=dt_ms, nominal_frequency_hz=nominal_frequency_hz,
                config=transient_detectability_config,
            ),
        }
    metric_records = _records(result.beat_metrics)
    pulse_count = 0 if relative_pulses is None else len(relative_pulses)
    rhythm = {**result.rhythm_window, "segment_start_frame": start, "segment_end_frame": end,
              "pulse_count_in_segment": pulse_count, "event_source": event_source,
              "independent_event_count": len(independently_detected)}
    amplitude_values = raw_amplitudes.get("amplitude_raw", pd.Series(dtype=float)).to_numpy(dtype=float)
    trough_values = raw_amplitudes.get("diastolic_raw", pd.Series(dtype=float)).to_numpy(dtype=float)
    quality = compute_signal_quality(segment_raw, event_amplitudes=amplitude_values,
                                     trough_values=trough_values, adc_min=adc_min, adc_max=adc_max)
    quality_row = {**quality.as_dict(), "event_count": len(detected), "pulse_count": pulse_count,
                   "event_minus_pulse_count": len(detected) - pulse_count}
    assertions = evaluate_signal_qc("trace", quality, qc_profile)
    per_trace_metrics = result.beat_metrics
    if "metric_name" not in per_trace_metrics.columns:  # no beat measured: an empty table without columns
        per_trace_metrics = pd.DataFrame(columns=["metric_name", "measurement_status", "metric_value"])
    primary_duration = f"{prefix}75"
    duration_rows = per_trace_metrics[per_trace_metrics["metric_name"] == primary_duration]
    tau_rows = per_trace_metrics[per_trace_metrics["metric_name"] == "tau_r2"]
    tau_values = tau_rows.loc[tau_rows["measurement_status"] == "measured", "metric_value"].to_numpy(dtype=float)
    expected_responses = max(0, pulse_count - 1) if pulse_count else 0
    metric_quality = {
        "primary_duration_metric": primary_duration,
        "primary_duration_measured_count": int((duration_rows["measurement_status"] == "measured").sum()),
        "primary_duration_total_count": int(len(duration_rows)),
        "primary_duration_resolved_fraction": float((duration_rows["measurement_status"] == "measured").mean()) if len(duration_rows) else np.nan,
        "tau_r2_measured_count": int(len(tau_values)),
        "tau_r2_median": float(np.nanmedian(tau_values)) if len(tau_values) else np.nan,
        "tau_r2_ge_0_8_fraction": float(np.mean(tau_values >= 0.8)) if len(tau_values) else np.nan,
        "event_count": int(len(detected)), "pulse_count": int(pulse_count),
        "independent_event_count": int(len(independently_detected)), "event_source": event_source,
        "expected_response_count_excluding_boundary_pulse": int(expected_responses),
        "event_minus_expected_response_count": int(len(detected) - expected_responses),
        "rhythm_class": result.rhythm_window["rhythm_class"],
    }
    return WindowMeasurement(
        events=events, beats=beat_records, beat_metrics=metric_records, rhythm=rhythm,
        signal_quality=quality_row, qc_assertions=assertions, metric_quality=metric_quality,
        detectability=detectability, recovery=recovery, normalization=duration.audit,
        reference=own_reference, duration_values=duration.values,
    )
