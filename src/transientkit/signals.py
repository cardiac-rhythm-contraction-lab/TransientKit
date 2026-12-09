"""Stimulus pulse detection on an analog channel and stimulus-synchrony classification of optical events."""

from __future__ import annotations

import numpy as np
import pandas as pd



def detect_stimulus_pulses(
    signal: np.ndarray,
    sample_period_ms: float = 0.01,
    min_interval_ms: float = 50.0,
    min_samples: int = 1000,
    max_plausible_amplitude: float = 1000.0,
) -> np.ndarray:
    """Detect the onset (rising edge) of each stimulus pulse.

    ESTM pulses are simple ON/OFF steps of fixed amplitude and width (see the
    acquisition log), not narrow peaks. Detecting them with
    ``scipy.signal.find_peaks`` has two failure modes, both confirmed on real
    recordings: a pulse whose plateau is already active in the very first
    sample (a protocol with zero start delay) has no earlier, lower neighbour
    and is never reported as a peak at all; and for any wider plateau,
    ``find_peaks`` reports the *middle* of the flat top, not its onset - on a
    12 ms-wide pulse this is a systematic ~6 ms offset on every single pulse.
    Both are wrong for a stimulus that fires causally at its onset.

    This instead thresholds the signal at the midpoint between its extremes
    and reports the sample of every rising edge into the pulse's active
    state - including one already active at sample 0. The active polarity
    (high or low) is inferred from which state occupies less than half the
    recording, since pulses are assumed to be brief relative to the
    inter-pulse interval. Edges closer together than ``min_interval_ms`` are
    merged (debounced), keeping only the first sample of each cluster.

    ``min_interval_ms`` must stay comfortably below the *fastest* real pacing
    period in use, not just the pulse width: an earlier default of 500 ms
    (carried over from this project's old peak-based detector, whose
    ``distance`` parameter was only ever exercised on a 1 Hz/1000 ms
    protocol) silently discarded every other pulse on any protocol paced
    faster than 2 Hz - confirmed on real 3 Hz (333 ms period) and 4 Hz
    (250 ms period) recordings, where it hid *half* of the true, correctly
    configured pulse train (verified against the acquisition log and by
    thresholding the raw channel independently). The pulse plateau itself is
    only ~12 ms wide, so 50 ms still gives a wide safety margin against
    sub-pulse noise while easily resolving pacing well beyond anything used
    in this dataset (up to ~20 Hz).

    Some acquisitions (confirmed on a real "spontaneous", unpaced recording)
    write a near-empty stub `.dat` file for the ESTM channel - a handful of
    samples of uninitialised memory (values like ``1e252``) rather than a
    real ~10 s capture at 0.01 ms/sample (~1e6 samples). Naively
    threshold-detecting edges in that noise reports a spurious "pulse" that
    does not correspond to any real stimulation. Two independent sanity
    checks guard against this: the channel must have at least
    ``min_samples`` samples (a real capture at this acquisition's sampling
    rate is orders of magnitude longer; 1000 samples = 10 ms is already a
    generous floor), and its swing must stay within
    ``max_plausible_amplitude`` (ESTM channels are configured for a few
    volts; anything reaching hundreds of volts is not a real voltage
    reading). Failing either check reports zero pulses rather than guessing.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.size < max(2, min_samples):
        return np.array([], dtype=int)
    finite = signal[np.isfinite(signal)]
    if not finite.size:
        return np.array([], dtype=int)
    low, high = float(np.nanmin(finite)), float(np.nanmax(finite))
    if high - low < 1e-9:
        return np.array([], dtype=int)
    if max(abs(low), abs(high)) > max_plausible_amplitude:
        return np.array([], dtype=int)
    above_threshold = signal > (low + high) / 2
    active = above_threshold if bool(np.nanmean(above_threshold) <= 0.5) else ~above_threshold
    onsets = np.flatnonzero(np.diff(active.astype(int)) == 1) + 1
    if active[0]:
        onsets = np.r_[0, onsets]
    if len(onsets) > 1:
        min_gap = max(1, int(round(min_interval_ms / sample_period_ms)))
        merged = [onsets[0]]
        for onset in onsets[1:]:
            if onset - merged[-1] >= min_gap:
                merged.append(onset)
        onsets = np.array(merged, dtype=int)
    return onsets


def classify_stimulus_synchrony(
    landmarks: pd.DataFrame,
    signal: np.ndarray,
    time_ms: np.ndarray,
    pulse_times_ms: np.ndarray,
    max_fraction: float = 0.80,
    max_latency_ms: float = 250.0,
    max_latency_fraction_of_period: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify events from each ESTM pulse towards the *following* event.

    A pulse is accepted only if the first optical peak after it is still in
    its low-amplitude phase at pulse time and its optical upstroke follows
    within the configured latency window.  This intentionally avoids fitting
    an arbitrary clock offset to periodic data.

    The latency window is capped at ``max_latency_fraction_of_period`` of the
    pulse period, not just the fixed ``max_latency_ms``. ``max_latency_ms``
    (250 ms) was only ever validated against 1 Hz pacing (1000 ms period),
    where it is exactly 25% of the period - a reasonably selective window.
    Kept as a fixed value, that same 250 ms is 75% of a 3 Hz period (333 ms)
    and the *entire* period at 4 Hz (250 ms): confirmed on real recordings,
    at 4 Hz this made every single optical event "synchronised" regardless
    of any real relationship to the pulses, because a pulse is now
    guaranteed to exist within 250 ms of literally any event just from the
    pulses repeating that often - the window stopped requiring anything.
    Scaling the cap by the same 25%-of-period ratio validated at 1 Hz keeps
    1 Hz behaviour byte-for-byte unchanged (250 ms is already the tighter of
    the two there) while automatically tightening the window at faster
    pacing so it keeps meaning "soon after this specific pulse" rather than
    "somewhere in the last full cycle".

    Known issue (kept unchanged on purpose): on many paced traces this
    classifies no event as synchronised, so its output (``capture_status`` of
    the beats table) is descriptive only and feeds no other measurement.
    """
    columns = ["event", "frame", "time_ms", "baseline_frame", "baseline_time_ms", "activation_frame", "activation_time_ms", "classification", "pulse_index", "pulse_time_ms", "aligned_pulse_time_ms", "latency_ms"]
    result = landmarks.rename(columns={"peak_frame": "frame", "peak_time_ms": "time_ms"}).copy()
    result["classification"] = "spontaneous_or_unsynchronised"
    result["pulse_index"] = np.nan; result["pulse_time_ms"] = np.nan; result["aligned_pulse_time_ms"] = np.nan; result["latency_ms"] = np.nan
    pulses = np.asarray(pulse_times_ms, dtype=float)
    candidate_columns = ["pulse_index", "pulse_time_ms", "event", "event_time_ms", "pulse_amplitude_fraction", "activation_latency_ms", "accepted", "reason"]
    candidates: list[dict[str, float | int | bool | str]] = []
    if not len(result) or not len(pulses):
        return result.reindex(columns=columns), pd.DataFrame(columns=candidate_columns)
    if len(pulses) >= 2:
        period_ms = float(np.median(np.diff(np.sort(pulses))))
        effective_max_latency_ms = min(max_latency_ms, max_latency_fraction_of_period * period_ms) if period_ms > 0 else max_latency_ms
    else:
        effective_max_latency_ms = max_latency_ms
    signal = np.asarray(signal, dtype=float); time_ms = np.asarray(time_ms, dtype=float)
    for pulse_index, pulse_time in enumerate(pulses, 1):
        following = result[result["time_ms"] >= pulse_time]
        if not len(following):
            candidates.append({"pulse_index": pulse_index, "pulse_time_ms": pulse_time, "event": np.nan, "event_time_ms": np.nan, "pulse_amplitude_fraction": np.nan, "activation_latency_ms": np.nan, "accepted": False, "reason": "no_following_event"})
            continue
        row = following.iloc[0]; event_index = int(row.name)
        pulse_value = float(np.interp(pulse_time, time_ms, signal))
        baseline_value = float(np.interp(row["baseline_time_ms"], time_ms, signal))
        peak_value = float(np.interp(row["time_ms"], time_ms, signal))
        fraction = abs(pulse_value - baseline_value) / (abs(peak_value - baseline_value) + 1e-9)
        latency = float(row["activation_time_ms"] - pulse_time)
        accepted = bool(fraction <= max_fraction and 0 <= latency <= effective_max_latency_ms)
        reason = "accepted" if accepted else ("pulse_not_in_low_phase" if fraction > max_fraction else "activation_too_late_or_before_pulse")
        candidates.append({"pulse_index": pulse_index, "pulse_time_ms": pulse_time, "event": int(row["event"]), "event_time_ms": float(row["time_ms"]), "pulse_amplitude_fraction": fraction, "activation_latency_ms": latency, "accepted": accepted, "reason": reason})
        if accepted:
            result.loc[event_index, ["classification", "pulse_index", "pulse_time_ms", "aligned_pulse_time_ms", "latency_ms"]] = ["stimulus_synchronised", pulse_index, pulse_time, pulse_time, latency]
    return result.reindex(columns=columns), pd.DataFrame(candidates, columns=candidate_columns)

