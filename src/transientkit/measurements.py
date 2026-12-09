"""Per-beat measurement of one trace: landmarks, durations, amplitudes, rates and rhythm."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

from .analysis import (
    _alternans_parity,
    apd_table,
    classify_alternans,
    detect_events,
    event_landmarks,
    raw_event_amplitudes,
)
from .rhythm import rhythm_group
from .signals import classify_stimulus_synchrony


KINDS = ("voltage", "calcium")
# Duration metric prefix per signal kind: action-potential duration (APD) and
# calcium-transient duration (CTD).
DURATION_PREFIX = {"voltage": "APD", "calcium": "CTD"}


def unresolved_reason(quality: object) -> str:
    """The beat's own cause for an unresolved duration/derived metric.

    A beat whose landmark quality names a cause (``incomplete_repolarization``,
    ``unresolved_peak``, ``insufficient_window``, ``low_amplitude``) keeps it; a beat of
    quality ``ok`` has no crossing of this level inside its window. Any other
    quality is kept verbatim so no information is lost.
    """

    text = str(quality)
    return "level_not_reached_in_window" if text in {"ok", ""} else text


@dataclass(frozen=True)
class EventDetectionConfig:
    prominence_factor: float = 1.0
    min_distance_ms: float = 250.0
    smooth_window_ms: float = 112.0
    local_window_ms: float = 2000.0
    shoulder_weight: float = 0.0
    min_concentration: float = 0.80


@dataclass(frozen=True)
class TraceMeasurementConfig:
    detection: EventDetectionConfig = field(default_factory=EventDetectionConfig)
    pre_event_ms: float = 100.0
    post_event_ms: float = 200.0
    max_apd_search_ms: float = 1200.0
    turning_noise_sigma: float = 20.0
    trough_lookback_ms: float | None = 300.0
    trough_skip_leading_ms: float = 0.0
    principal_low_fraction: float | None = 0.15
    principal_margin_samples: int = 1
    principal_extend_continuous: bool = True
    principal_slope_noise_sigma: float = 1.0
    principal_boundary_margin_samples: int = 1
    principal_reject_pre_rise_peak: bool = True
    small_alternans_threshold: float = 0.15
    large_alternans_threshold: float = 0.50
    alternans_phase_reversal_min_run: int = 5
    alternation_consistency_min: float = 0.80
    peak_promotion_fraction: float | None = 0.05
    onset_rule: str = "rise_fraction"
    onset_rise_fraction: float = 0.10
    trough_polarity: str = "upward"
    spike_trough_median_ms: float | None = 40.0
    spike_trough_amplitude_fraction: float = 0.25
    spike_trough_noise_sigma: float = 5.0
    # Maximum full width at half depth of an F2 V, in samples; None = no cap.
    spike_trough_max_width_samples: int | None = 2
    crossing_stops_at_next_trough: bool = True
    # What happens when a beat's own peak lands on the own-peak window start
    # (``apd_table``'s "Window edge"); "legacy" rejected it as low_amplitude.
    peak_window_edge_rule: str = "edge_retry_highest"
    # Traces without stimulus pulses only: an event whose amplitude is below
    # this fraction of the median amplitude of the trace's other beats is not
    # accepted (quality ``low_relative_amplitude``). None = rule off.
    unpaced_min_relative_amplitude: float | None = None

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> "TraceMeasurementConfig":
        event = dict(payload.get("event_detection", {}))  # type: ignore[arg-type]
        duration = dict(payload.get("landmarks_and_duration", {}))  # type: ignore[arg-type]
        alternans = dict(payload.get("alternans", {}))  # type: ignore[arg-type]
        acceptance = dict(payload.get("beat_acceptance", {}) or {})  # type: ignore[arg-type]
        relative = acceptance.get("unpaced_min_relative_amplitude")
        if relative is not None and not 0.0 < float(relative) < 1.0:
            raise ValueError("beat_acceptance.unpaced_min_relative_amplitude must be between 0 and 1, or null")
        return cls(
            detection=EventDetectionConfig(**event),
            pre_event_ms=float(duration["pre_event_ms"]),
            post_event_ms=float(duration["post_event_ms"]),
            max_apd_search_ms=float(duration["max_apd_search_ms"]),
            turning_noise_sigma=float(duration["turning_noise_sigma"]),
            trough_lookback_ms=None if duration["trough_lookback_ms"] is None else float(duration["trough_lookback_ms"]),
            trough_skip_leading_ms=float(duration["trough_skip_leading_ms"]),
            principal_low_fraction=(None if duration.get("principal_low_fraction", 0.15) is None
                                    else float(duration.get("principal_low_fraction", 0.15))),
            principal_margin_samples=int(duration.get("principal_margin_samples", 1)),
            principal_extend_continuous=bool(duration.get("principal_extend_continuous", True)),
            principal_slope_noise_sigma=float(duration.get("principal_slope_noise_sigma", 1.0)),
            principal_boundary_margin_samples=int(duration.get("principal_boundary_margin_samples", 1)),
            principal_reject_pre_rise_peak=bool(duration.get("principal_reject_pre_rise_peak", True)),
            small_alternans_threshold=float(alternans["small_threshold"]),
            large_alternans_threshold=float(alternans["large_threshold"]),
            alternans_phase_reversal_min_run=int(alternans.get("phase_reversal_min_run", 5)),
            alternation_consistency_min=float(alternans.get("alternation_consistency_min", 0.80)),
            peak_promotion_fraction=(None if duration.get("peak_promotion_fraction") is None
                                     else float(duration["peak_promotion_fraction"])),
            onset_rule=str(duration.get("onset_rule", "curvature")),
            onset_rise_fraction=float(duration.get("onset_rise_fraction", 0.10)),
            trough_polarity=str(duration.get("trough_polarity", "local_slope")),
            spike_trough_median_ms=(None if duration.get("spike_trough_median_ms") is None
                                    else float(duration["spike_trough_median_ms"])),
            spike_trough_amplitude_fraction=float(duration.get("spike_trough_amplitude_fraction", 0.25)),
            spike_trough_noise_sigma=float(duration.get("spike_trough_noise_sigma", 5.0)),
            spike_trough_max_width_samples=(None if duration.get("spike_trough_max_width_samples") is None
                                            else int(duration["spike_trough_max_width_samples"])),
            crossing_stops_at_next_trough=bool(duration.get("crossing_stops_at_next_trough", False)),
            peak_window_edge_rule=str(duration.get("peak_window_edge_rule", "edge_retry_highest")),
            unpaced_min_relative_amplitude=None if relative is None else float(relative),
        )


@dataclass(frozen=True)
class TraceMeasurementResult:
    event_frames: np.ndarray
    rhythm_window: dict[str, object]
    beats: pd.DataFrame
    beat_metrics: pd.DataFrame


def _beat_strata(
    classification: str,
    raw: pd.DataFrame,
    pulse_times_ms: np.ndarray | None,
) -> dict[int, str]:
    if classification == "uniform":
        return {int(event): "all" for event in raw.get("event", [])}
    if classification not in {"small_alternans", "large_alternans"} or raw.empty:
        return {int(event): "unresolved" for event in raw.get("event", [])}
    times = raw["event_time_ms"].to_numpy(dtype=float)
    amplitudes = raw["amplitude_raw"].to_numpy(dtype=float)
    parity, _ = _alternans_parity(times, pulse_times_ms)
    medians = [np.nanmedian(amplitudes[parity == value]) if np.any(parity == value) else np.nan for value in (0, 1)]
    if not np.isfinite(medians).all():
        return {int(event): "unresolved" for event in raw["event"]}
    large_parity = int(medians[1] > medians[0])
    return {
        int(event): ("large" if int(group) == large_parity else "small")
        for event, group in zip(raw["event"], parity)
    }


LOW_RELATIVE_AMPLITUDE = "low_relative_amplitude"
# Qualities whose beat metrics are withheld (besides user exclusions).
WITHHELD_QUALITIES = frozenset({"selected_peak_before_principal_rise", "preceding_optical_response_missing_from_events"})


def low_relative_amplitude_beats(amplitudes: Mapping[int, float], fraction: float | None) -> dict[int, float]:
    """Beats whose amplitude is below ``fraction`` x the median amplitude of the other beats.

    ``amplitudes`` maps beat index -> amplitude (peak minus its own trough) of
    the beats eligible (a measured amplitude, not otherwise withheld). Each
    beat is compared, in one pass, with the median of the *other* beats'
    absolute amplitudes, so the rule never feeds on its own decisions; at
    least two other beats are needed. Returns ``{beat_index: amplitude /
    median of the others}`` for the beats that fall below ``fraction``.
    """

    if fraction is None:
        return {}
    values = {int(k): abs(float(v)) for k, v in amplitudes.items() if np.isfinite(v)}
    low: dict[int, float] = {}
    for index, amplitude in values.items():
        others = [v for k, v in values.items() if k != index]
        if len(others) < 2:
            continue
        reference = float(np.median(others))
        if reference > 0 and amplitude < float(fraction) * reference:
            low[index] = amplitude / reference
    return low


def measure_beats(
    signal: np.ndarray,
    dt_ms: float,
    kind: str,
    *,
    confirmed_frequency_hz: float | None = None,
    pulse_times_ms: np.ndarray | None = None,
    config: TraceMeasurementConfig | None = None,
    event_frames: np.ndarray | None = None,
    excluded_beats: dict[int, str] | None = None,
    duration_prefix: str | None = None,
) -> TraceMeasurementResult:
    """Measure one already-extracted trace without I/O or cohort selection."""

    kind = str(kind).lower()
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or len(values) < 4 or not np.isfinite(values).any():
        raise ValueError("signal must be a finite, non-empty 1-D trace")
    if not np.isfinite(dt_ms) or dt_ms <= 0:
        raise ValueError("dt_ms must be positive and finite")
    measurement_config = config or TraceMeasurementConfig()
    pulses = None if pulse_times_ms is None else np.asarray(pulse_times_ms, dtype=float)
    if event_frames is None:
        events = detect_events(values, dt_ms, pulse_times_ms=pulses, **asdict(measurement_config.detection))
        event_source = "detected"
    else:
        events = np.asarray(event_frames, dtype=int)
        if np.any(events < 0) or np.any(events >= len(values)) or np.any(np.diff(events) <= 0):
            raise ValueError("event_frames must be sorted, unique and inside signal")
        event_source = "provided_for_validation"

    trough_options = {
        "trough_lookback_ms": measurement_config.trough_lookback_ms,
        "trough_skip_leading_ms": measurement_config.trough_skip_leading_ms,
    }
    landmarks = event_landmarks(values, events, dt_ms, **trough_options)
    raw = raw_event_amplitudes(
        values, events, dt_ms,
        pre_event_ms=measurement_config.pre_event_ms,
        post_event_ms=measurement_config.post_event_ms,
        **trough_options,
    )
    durations = apd_table(
        {"GLOBAL": values}, events, dt_ms,
        pre_event_ms=measurement_config.pre_event_ms,
        post_event_ms=measurement_config.post_event_ms,
        max_apd_search_ms=measurement_config.max_apd_search_ms,
        turning_noise_sigma=measurement_config.turning_noise_sigma,
        principal_low_fraction=measurement_config.principal_low_fraction,
        principal_margin_samples=measurement_config.principal_margin_samples,
        principal_extend_continuous=measurement_config.principal_extend_continuous,
        principal_slope_noise_sigma=measurement_config.principal_slope_noise_sigma,
        principal_boundary_margin_samples=measurement_config.principal_boundary_margin_samples,
        principal_reject_pre_rise_peak=measurement_config.principal_reject_pre_rise_peak,
        excluded_beats=excluded_beats,
        peak_promotion_fraction=measurement_config.peak_promotion_fraction,
        onset_rule=measurement_config.onset_rule,
        onset_rise_fraction=measurement_config.onset_rise_fraction,
        trough_polarity=measurement_config.trough_polarity,
        spike_trough_median_ms=measurement_config.spike_trough_median_ms,
        spike_trough_amplitude_fraction=measurement_config.spike_trough_amplitude_fraction,
        spike_trough_noise_sigma=measurement_config.spike_trough_noise_sigma,
        spike_trough_max_width_samples=measurement_config.spike_trough_max_width_samples,
        crossing_stops_at_next_trough=measurement_config.crossing_stops_at_next_trough,
        peak_window_edge_rule=measurement_config.peak_window_edge_rule,
        **trough_options,
    )
    durations = durations[durations["sector"] == "GLOBAL"].copy()
    rhythm = classify_alternans(
        values, events, dt_ms, pulse_times_ms=pulses,
        small_threshold=measurement_config.small_alternans_threshold,
        large_threshold=measurement_config.large_alternans_threshold,
        phase_reversal_min_run=measurement_config.alternans_phase_reversal_min_run,
        alternation_consistency_min=measurement_config.alternation_consistency_min,
    )
    strata = _beat_strata(str(rhythm["classification"]), raw, pulses)

    sync_by_event: dict[int, str] = {}
    if pulses is not None and len(pulses):
        synchrony, _ = classify_stimulus_synchrony(
            landmarks, values, np.arange(len(values), dtype=float) * dt_ms, pulses,
        )
        sync_by_event = {int(row.event): str(row.classification) for row in synchrony.itertuples()}

    duration_by_event = {int(row.event): row for row in durations.itertuples()}
    low_relative: dict[int, float] = {}
    if pulses is None or len(pulses) == 0:
        # Every event with a measured amplitude takes part (whatever its
        # duration quality), except beats already withheld for another reason.
        low_relative = low_relative_amplitude_beats(
            {index: float(getattr(row, "amplitude", np.nan)) for index, row in duration_by_event.items()
             if index not in (excluded_beats or {}) and str(getattr(row, "quality", "")) not in WITHHELD_QUALITIES},
            measurement_config.unpaced_min_relative_amplitude,
        )
    raw_by_event = {int(row.event): row for row in raw.itertuples()}
    landmark_events = set(int(value) for value in landmarks.get("event", []))
    beat_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    duration_prefix = DURATION_PREFIX[kind] if duration_prefix is None else str(duration_prefix)
    metric_specs = [
        *( (f"{duration_prefix}{level}", f"apd{level}_ms", "ms") for level in (25, 50, 75, 90) ),
        *( (f"RT{level}", f"relaxed_time{level}_ms", "ms") for level in (25, 50, 75, 90) ),
        ("DI", "di_ms", "ms"),
        ("tau", "tau_ms", "ms"),
        ("tau_r2", "tau_r2", "dimensionless"),
        ("tau_n_points", "tau_n_points", "samples"),
        # ``amplitude`` is measured on the trace normalised by its p1-p99 range (values near 1);
        # ``raw_amplitude`` below is the one in camera counts.
        ("amplitude", "amplitude", "normalized"),
        ("amplitude_1", "amplitude_1", "camera_counts"),
        ("amplitude_2", "amplitude_2", "camera_counts"),
        ("amplitude_1_onset", "amplitude_1_onset", "camera_counts"),
        ("amplitude_2_onset", "amplitude_2_onset", "camera_counts"),
        ("repolarization_at_next_beat_pct", "repolarization_at_next_beat_pct", "percent"),
    ]
    for index, frame in enumerate(events, 1):
        duration = duration_by_event.get(index)
        raw_row = raw_by_event.get(index)
        quality = str(getattr(duration, "quality", "unresolved")) if duration is not None else "unresolved"
        if index in low_relative:
            quality = LOW_RELATIVE_AMPLITUDE
        withheld = index in (excluded_beats or {}) or index in low_relative or quality in WITHHELD_QUALITIES
        landmark_values = {
            name: (float(getattr(duration, name)) if duration is not None and np.isfinite(getattr(duration, name, np.nan)) else np.nan)
            for name in (
                "activation_time_ms", "onset_time_ms", "onset_tangent_time_ms", "onset_curvature_time_ms",
                "trough_time_ms", "trough_value", "peak_time_ms",
            )
        }
        beat_rows.append({
            "kind": kind,
            "beat_index": index,
            "event_frame": int(frame),
            "event_time_ms": float(frame * dt_ms),
            "event_source": event_source,
            "capture_status": sync_by_event.get(index, "not_assessed"),
            "beat_stratum": strata.get(index, "unresolved"),
            "landmark_status": "resolved" if index in landmark_events else "unresolved",
            "quality": quality,
            **landmark_values,
            "peak_rule": (str(getattr(duration, "peak_rule", "") or "") if duration is not None
                          and isinstance(getattr(duration, "peak_rule", ""), str) else ""),
            "peak_promotion_ms": (float(getattr(duration, "peak_promotion_ms"))
                                  if duration is not None and np.isfinite(getattr(duration, "peak_promotion_ms", np.nan))
                                  else np.nan),
        })
        for metric_name, source_column, unit in metric_specs:
            value = getattr(duration, source_column, np.nan) if duration is not None else np.nan
            if withheld:
                value = np.nan
            metric_rows.append({
                "kind": kind,
                "beat_index": index,
                "metric_name": metric_name,
                "metric_value": float(value) if np.isfinite(value) else np.nan,
                "unit": unit,
                "measurement_status": "not_measured" if withheld else ("measured" if np.isfinite(value) else "unresolved"),
                "measurement_reason": quality if withheld else ("" if np.isfinite(value) else unresolved_reason(quality)),
            })
        amplitude = getattr(raw_row, "amplitude_raw", np.nan) if raw_row is not None else np.nan
        if withheld:
            amplitude = np.nan
        metric_rows.append({
            "kind": kind,
            "beat_index": index,
            "metric_name": "raw_amplitude",
            "metric_value": float(amplitude) if np.isfinite(amplitude) else np.nan,
            "unit": "camera_counts",
            "measurement_status": "not_measured" if withheld else ("measured" if np.isfinite(amplitude) else "unresolved"),
            "measurement_reason": quality if withheld else ("" if np.isfinite(amplitude) else "unresolved_raw_amplitude"),
        })

        if duration is not None:
            onset = getattr(duration, "onset_time_ms", np.nan)
            peak = getattr(duration, "peak_time_ms", np.nan)
            trough = getattr(duration, "trough_time_ms", np.nan)
            amplitude_1 = getattr(duration, "amplitude_1", np.nan)
            tau = getattr(duration, "tau_ms", np.nan)
            apd25 = getattr(duration, "apd25_ms", np.nan)
            apd50 = getattr(duration, "apd50_ms", np.nan)
            apd90 = getattr(duration, "apd90_ms", np.nan)
            derived = {
                "rise_time": (peak - onset, "ms"),
                "trough_to_peak_time": (peak - trough, "ms"),
                "triangulation_90_50": (apd90 - apd50, "ms"),
                "triangulation_90_25": (apd90 - apd25, "ms"),
                "inverse_tau": (1000.0 / tau if np.isfinite(tau) and tau > 0 else np.nan, "per_s"),
            }
            start = int(round(trough / dt_ms)) if np.isfinite(trough) else None
            apex = int(round(peak / dt_ms)) if np.isfinite(peak) else None
            if start is not None and apex is not None and 0 <= start < apex < len(values):
                polarity = 1.0 if not np.isfinite(amplitude_1) or amplitude_1 >= 0 else -1.0
                upstroke = polarity * np.diff(values[start:apex + 1]) / dt_ms * 1000.0
                rate_rise = float(np.nanmax(upstroke)) if np.isfinite(upstroke).any() else np.nan
            else:
                rate_rise = np.nan
            next_trough = (
                int(round(float(getattr(duration_by_event.get(index + 1), "trough_time_ms")) / dt_ms))
                if duration_by_event.get(index + 1) is not None
                and np.isfinite(getattr(duration_by_event.get(index + 1), "trough_time_ms", np.nan))
                else min(len(values) - 1, int(events[index]) if index < len(events) else len(values) - 1)
            )
            if apex is not None and 0 <= apex < next_trough < len(values):
                polarity = 1.0 if not np.isfinite(amplitude_1) or amplitude_1 >= 0 else -1.0
                decay = -polarity * np.diff(values[apex:next_trough + 1]) / dt_ms * 1000.0
                rate_relax = float(np.nanmax(decay)) if np.isfinite(decay).any() else np.nan
            else:
                rate_relax = np.nan
            magnitude = abs(float(amplitude_1)) if np.isfinite(amplitude_1) else np.nan
            derived.update({
                "max_rate_of_rise_raw": (rate_rise, "camera_counts_per_s"),
                "max_rate_of_relaxation_raw": (rate_relax, "camera_counts_per_s"),
                "max_rate_of_rise_normalized": (
                    rate_rise / magnitude if np.isfinite(rate_rise) and magnitude > 0 else np.nan, "per_s",
                ),
                "max_rate_of_relaxation_normalized": (
                    rate_relax / magnitude if np.isfinite(rate_relax) and magnitude > 0 else np.nan, "per_s",
                ),
            })
            for metric_name, (value, unit) in derived.items():
                if withheld:
                    value = np.nan
                metric_rows.append({
                    "kind": kind,
                    "beat_index": index,
                    "metric_name": metric_name,
                    "metric_value": float(value) if np.isfinite(value) else np.nan,
                    "unit": unit,
                        "measurement_status": "not_measured" if withheld else ("measured" if np.isfinite(value) else "unresolved"),
                    "measurement_reason": quality if withheld else ("" if np.isfinite(value) else unresolved_reason(quality)),
                })

    rhythm_window = {
        "kind": kind,
        "confirmed_frequency_hz": confirmed_frequency_hz,
        "start_frame": 0,
        "end_frame": len(values) - 1,
        "rhythm_class": rhythm["classification"],
        "rhythm_group": rhythm_group(rhythm["classification"]),
        "alt_ratio": rhythm["alt_ratio"],
        "n_pairs": rhythm["n_pairs"],
        "alternation_consistency": rhythm["alternation_consistency"],
        "rhythm_rule": rhythm["rhythm_rule"],
        "parity_source": rhythm["parity_source"],
        "phase_reversals": rhythm["phase_reversals"],
    }
    return TraceMeasurementResult(
        events,
        rhythm_window,
        pd.DataFrame(beat_rows),
        pd.DataFrame(metric_rows),
    )
