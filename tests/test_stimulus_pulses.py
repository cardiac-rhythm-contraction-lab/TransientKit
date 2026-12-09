from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transientkit.analysis import event_landmarks  # noqa: E402
from transientkit.signals import classify_stimulus_synchrony, detect_stimulus_pulses  # noqa: E402


def test_latency_window_scales_with_fast_pacing_period_5hz() -> None:
    """Confirmed on real recordings: a fixed 250 ms latency window is
    already loose at 3 Hz and covers the *entire* pulse period at 4 Hz,
    accepting every single event regardless of any real relationship to the
    pulses. At 5 Hz (200 ms period) it would be even worse - the window
    would exceed a full period. The window must instead scale with the
    pulse period (25% of it, the same ratio validated at 1 Hz where 250 ms
    already is 25% of the 1000 ms period), so a latency of 120 ms - well
    within the old fixed 250 ms cap - must now be rejected at 5 Hz (cap
    becomes 0.25 * 200 = 50 ms), while a tight 40-45 ms latency is still
    accepted."""
    signal = np.zeros(700)
    pulses = np.array([30.0, 230.0, 430.0, 630.0])  # 200 ms period = 5 Hz
    # activation lands at (peak - 20) for this linear-ramp construction, so
    # peak = pulse + desired_latency + 20 places the activation exactly
    # `desired_latency` ms after that pulse.
    peaks = np.array([30 + 40 + 20, 230 + 120 + 20, 430 + 45 + 20])  # latencies: 40, 120, 45 ms
    for peak in peaks:
        signal[peak - 20:peak + 1] = np.linspace(0, 1, 21)
    landmarks = event_landmarks(signal, peaks, 1.0)
    classes, candidates = classify_stimulus_synchrony(landmarks, signal, np.arange(len(signal), dtype=float), pulses)

    accepted_by_event = candidates.set_index("event")["accepted"]
    assert accepted_by_event[1] == True  # noqa: E712 - latency 40ms <= 50ms cap
    assert accepted_by_event[2] == False  # noqa: E712 - latency 120ms > 50ms cap (would pass under the old fixed 250ms rule)
    assert accepted_by_event[3] == True  # noqa: E712 - latency 45ms <= 50ms cap
    assert classes.loc[0, "classification"] == "stimulus_synchronised"
    assert classes.loc[1, "classification"] == "spontaneous_or_unsynchronised"
    assert classes.loc[2, "classification"] == "stimulus_synchronised"


def test_latency_window_unchanged_at_1hz() -> None:
    """1 Hz pacing (1000 ms period) must behave exactly as before: 250 ms
    is already 25% of 1000 ms, so the period-aware cap must not tighten it
    any further."""
    signal = np.zeros(5200)
    peaks = np.array([150, 1150, 2150, 3150, 4700])
    for peak in peaks[:4]:
        signal[peak - 20:peak + 1] = np.linspace(0, 1, 21)
    landmarks = event_landmarks(signal, peaks, 1.0)
    classes, candidates = classify_stimulus_synchrony(landmarks, signal, np.arange(len(signal), dtype=float), np.array([130.0, 1130.0, 2130.0, 3130.0]))
    assert candidates["accepted"].all()
    assert (classes.loc[:3, "classification"] == "stimulus_synchronised").all()
    assert classes.loc[4, "classification"] == "spontaneous_or_unsynchronised"


def test_near_empty_garbage_channel_reports_no_pulses() -> None:
    """A near-empty acquisition stub (confirmed on a real spontaneous,
    unpaced recording: 13 samples of uninitialised memory instead of a real
    ~1e6-sample capture) must report zero pulses, not a spurious edge found
    in noise."""
    garbage = np.array([2.1e-314, 0.0, 1e-5, 0.0, 5.0, 1e-226, 4.1e209, -1.5e208, -1.5e208, 4.5e-313, 9.4e77, 9.8e252, 9.7e-94])
    assert len(detect_stimulus_pulses(garbage)) == 0


def test_implausible_amplitude_channel_reports_no_pulses() -> None:
    """A channel whose swing reaches values no real few-volt ESTM signal
    could produce (uninitialised memory, not a genuine reading) must not be
    treated as a pulse train even if it otherwise has plenty of samples."""
    signal = np.zeros(200_000)
    signal[50_000:50_100] = 1e12
    assert len(detect_stimulus_pulses(signal)) == 0


def test_fast_pacing_below_the_old_500ms_floor_is_not_decimated() -> None:
    """Confirmed on real 3 Hz (333 ms) and 4 Hz (250 ms) recordings: an
    earlier 500 ms debounce distance (inherited from the old peak-based
    detector, only ever exercised on a 1 Hz protocol) silently discarded
    every other pulse whenever the true period was under 500 ms. A 12 ms
    pulse train paced at 4 Hz (250 ms period) must report every pulse."""
    period_samples = 25_000  # 250 ms at 0.01 ms/sample = 4 Hz
    n_pulses = 20
    signal = np.zeros(period_samples * n_pulses + 5000)
    for i in range(n_pulses):
        onset = i * period_samples
        signal[onset:onset + 1200] = 5.0  # 12 ms pulse width
    pulses = detect_stimulus_pulses(signal)
    assert len(pulses) == n_pulses
    assert np.array_equal(pulses, np.arange(n_pulses) * period_samples)


def test_pulse_already_active_at_sample_zero_is_detected() -> None:
    """A protocol with zero start delay (pulse already high in sample 0) must
    still be reported - it was previously lost entirely because it has no
    earlier, lower neighbour for a local-maximum peak detector to compare
    against."""
    signal = np.zeros(300_000)
    signal[0:1200] = 5.0  # pulse already active at t=0, 12 ms wide
    signal[100_000:101_200] = 5.0  # a normal pulse 1000 ms later
    pulses = detect_stimulus_pulses(signal)
    assert len(pulses) == 2
    assert pulses[0] == 0


def test_pulse_onset_is_reported_not_plateau_midpoint() -> None:
    """A wide flat-top pulse must be timed at its rising edge, not its
    midpoint - the stimulus fires causally at onset."""
    signal = np.zeros(200_000)
    onset = 50_000
    width = 1200  # 12 ms
    signal[onset:onset + width] = 5.0
    pulses = detect_stimulus_pulses(signal)
    assert len(pulses) == 1
    assert pulses[0] == onset


def test_negative_polarity_pulses_are_detected_at_their_onset() -> None:
    signal = np.full(200_000, 5.0)
    onset = 80_000
    signal[onset:onset + 1200] = 0.0
    pulses = detect_stimulus_pulses(signal)
    assert len(pulses) == 1
    assert pulses[0] == onset
