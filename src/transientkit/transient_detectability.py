"""Transient detectability of a trace: band-matched beat-to-beat correlation.

``beat_corr_bw`` is the median, over beats, of the Pearson r between each beat
window and the mean of the other beat windows, after a zero-phase low-pass
filter that brings every frame period to a common bandwidth. It was defined
in a blind visual-review panel as a transient-detectability measure; a pass
threshold, if any, belongs to the caller's QC profile. This module only measures.

Definition (parameters in ``TransientDetectabilityConfig``):

* input: the whole-trace normalised raw trace (``derive_duration_trace``:
  median, p1-p99 range) and the beat event frames of the trace (frames of
  the whole trace);
* filter: Butterworth low-pass, order 4, cutoff 20 Hz, applied forward and
  backward (``sosfiltfilt``) to the whole trace; interior non-finite samples
  are linearly interpolated for the filter and set back to NaN afterwards;
* beat windows: ``[-0.35, +0.65)`` nominal cycle around each event
  (``round(0.35 * cycle / dt)`` samples before, ``round(0.65 * cycle / dt)``
  from the event on); windows that leave the trace are dropped;
* at least 3 windows are needed; otherwise the value is missing.

The measure reads events and the raw array only, never a trough.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt


TRANSIENT_DETECTABILITY_VERSION = "beat_corr_bw_v1"


@dataclass(frozen=True)
class TransientDetectabilityConfig:
    cutoff_hz: float = 20.0
    filter_order: int = 4
    window_before_cycle: float = 0.35
    window_after_cycle: float = 0.65
    minimum_windows: int = 3

    def parameter_hash(self) -> str:
        text = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def lowpass(signal: np.ndarray, dt_ms: float, cutoff_hz: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth low-pass of a whole trace; NaN samples stay NaN."""

    signal = np.asarray(signal, dtype=float)
    sos = butter(order, cutoff_hz, btype="low", fs=1000.0 / dt_ms, output="sos")
    out = signal.copy()
    ok = np.isfinite(signal)
    if not ok.all():
        index = np.arange(len(signal))
        out = np.interp(index, index[ok], signal[ok])
    out = sosfiltfilt(sos, out)
    out[~ok] = np.nan
    return out


def beat_correlation(signal: np.ndarray, events: np.ndarray, dt_ms: float, cycle_ms: float,
                     *, before: float = 0.35, after: float = 0.65, minimum_windows: int = 3) -> tuple[float, int]:
    """Median leave-one-out Pearson r of the beat windows, and the number of windows."""

    lo, hi = int(round(before * cycle_ms / dt_ms)), int(round(after * cycle_ms / dt_ms))
    windows = [signal[e - lo:e + hi] for e in np.asarray(events, dtype=int) if e - lo >= 0 and e + hi <= len(signal)]
    if len(windows) < minimum_windows:
        return float("nan"), len(windows)
    stack = np.vstack(windows)
    correlations = []
    for i in range(len(stack)):
        others = np.nanmean(np.delete(stack, i, axis=0), axis=0)
        a, b = stack[i], others
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 3 and np.nanstd(a[ok]) > 0 and np.nanstd(b[ok]) > 0:
            correlations.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
    return (float(np.median(correlations)) if correlations else float("nan")), len(windows)


def measure_transient_detectability(
    normalised_trace: np.ndarray, event_frames_recording: np.ndarray, *, dt_ms: float,
    nominal_frequency_hz: float | None, config: TransientDetectabilityConfig,
) -> dict[str, object]:
    """``beat_corr_bw`` of one trace with an explicit status and reason."""

    row: dict[str, object] = {
        "nominal_frequency_hz": nominal_frequency_hz if nominal_frequency_hz else np.nan,
        "cycle_ms": np.nan, "beat_count": int(len(event_frames_recording)), "window_count": 0,
        "beat_corr_bw": np.nan, "measurement_status": "not_measured", "measurement_reason": "",
        "measure_version": TRANSIENT_DETECTABILITY_VERSION, "parameter_hash": config.parameter_hash(),
    }
    if not nominal_frequency_hz or not np.isfinite(nominal_frequency_hz) or nominal_frequency_hz <= 0:
        row["measurement_reason"] = "no_nominal_frequency"
        return row
    cycle_ms = 1000.0 / float(nominal_frequency_hz)
    row["cycle_ms"] = cycle_ms
    if config.cutoff_hz >= 500.0 / dt_ms:
        row["measurement_reason"] = "cutoff_not_below_nyquist"
        return row
    if not np.isfinite(normalised_trace).any():
        row["measurement_reason"] = "no_finite_samples"
        return row
    filtered = lowpass(normalised_trace, dt_ms, config.cutoff_hz, config.filter_order)
    value, windows = beat_correlation(
        filtered, event_frames_recording, dt_ms, cycle_ms, before=config.window_before_cycle,
        after=config.window_after_cycle, minimum_windows=config.minimum_windows)
    row["window_count"] = windows
    row["beat_corr_bw"] = value
    if np.isfinite(value):
        row["measurement_status"] = "measured"
    else:
        row["measurement_reason"] = "fewer_than_minimum_windows" if windows < config.minimum_windows else "correlation_undefined"
    return row

