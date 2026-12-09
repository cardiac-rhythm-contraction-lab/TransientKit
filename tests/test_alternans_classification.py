from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transientkit.analysis import classify_alternans, detect_events  # noqa: E402


def _paced_train(n_pulses: int, period_ms: float, dt_ms: float, latency_ms: float,
                 amplitudes: list[float], noise: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic paced recording: one beat per pulse at a fixed latency.

    Mirrors the equivalent helper in ``test_event_detection.py``.
    ``amplitudes`` is cycled over the pulses, so ``[1.0, x]`` reproduces the
    amplitude alternans the development dataset's real recordings show.
    """
    pulses = np.arange(n_pulses) * period_ms
    n = int(round((n_pulses + 1) * period_ms / dt_ms))
    signal = np.zeros(n)
    rise = max(2, int(round(40.0 / dt_ms)))
    decay = max(3, int(round(0.55 * period_ms / dt_ms)))
    for index, pulse in enumerate(pulses):
        amplitude = amplitudes[index % len(amplitudes)]
        start = int(round((pulse + latency_ms) / dt_ms)) - rise
        if start < 0 or start + rise + decay >= n:
            continue
        signal[start:start + rise] += np.linspace(0.0, amplitude, rise)
        signal[start + rise:start + rise + decay] += np.linspace(amplitude, 0.0, decay)
    if noise:
        signal = signal + np.random.default_rng(seed).normal(0.0, noise, n)
    return signal, pulses


def test_classify_alternans_uniform_recording() -> None:
    """Equal-amplitude beats (only sensor-noise-scale variation) must land
    below the small-alternans threshold. Calibrated against real 1-2 Hz
    recordings in the development dataset's batch (median ALT ratio 0.009-0.010 across
    40 channels checked), which show no real amplitude difference between
    consecutive beats - unlike 4-5 Hz recordings, which do (see the other
    tests in this file)."""
    dt_ms, period_ms = 9.346, 1000.0
    signal, pulses = _paced_train(20, period_ms, dt_ms, latency_ms=350.0,
                                  amplitudes=[1.0, 1.0], noise=0.01, seed=1)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)
    assert result["classification"] == "uniform"
    assert result["alt_ratio"] < 0.15
    assert result["parity_source"] == "pulse_phase"


def test_classify_alternans_small_alternans_recording() -> None:
    """A moderate, consistent amplitude difference (~35%) must land in the
    middle bucket. Calibrated against real 4 Hz recordings in this
    project's batch (median ALT ratio ~0.16, e.g. a 4 Hz paced recording
    calcium at 0.16, a 4 Hz paced recording calcium at 0.15)."""
    dt_ms, period_ms = 9.346, 250.0
    signal, pulses = _paced_train(40, period_ms, dt_ms, latency_ms=160.0,
                                  amplitudes=[1.0, 0.5], noise=0.01, seed=2)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)
    assert result["classification"] == "small_alternans"
    assert 0.15 <= result["alt_ratio"] < 0.5


def test_classify_alternans_large_alternans_recording() -> None:
    """A large, consistent amplitude difference must land in the top
    bucket. Calibrated against the real recording that motivated this
    whole redesign (a 5 Hz paced recording, calcium,
    ALT ratio 0.73 on the corrected amplitude)."""
    dt_ms, period_ms = 9.346, 200.0
    signal, pulses = _paced_train(40, period_ms, dt_ms, latency_ms=160.0,
                                  amplitudes=[1.0, 0.15], noise=0.004, seed=3)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)
    assert result["classification"] == "large_alternans"
    assert result["alt_ratio"] >= 0.5
    assert result["n_events"] >= 30


def test_classify_alternans_reports_insufficient_data_on_too_few_events() -> None:
    dt_ms = 9.346
    signal, pulses = _paced_train(2, 1000.0, dt_ms, latency_ms=350.0, amplitudes=[1.0])
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)
    assert result["classification"] == "insufficient_data"
    assert np.isnan(result["alt_ratio"])


def test_classify_alternans_falls_back_to_event_order_without_pulses() -> None:
    """Spontaneous recordings have no pulse train, so parity must fall back
    to plain alternating event order rather than failing."""
    dt_ms, period_ms = 9.346, 1000.0
    signal, pulses = _paced_train(20, period_ms, dt_ms, latency_ms=350.0,
                                  amplitudes=[1.0, 1.0], noise=0.01, seed=4)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=None)
    assert result["parity_source"] == "event_order"
    assert result["classification"] == "uniform"


def test_classify_alternans_pulse_phase_survives_a_missed_beat() -> None:
    """A dropped beat must not silently flip every later event's parity -
    exactly the failure mode plain event-order parity has, and the reason
    pulse-phase anchoring exists. Remove one beat from an otherwise
    perfectly alternating train and the remaining beats must still group
    correctly by their real cycle, not by their new position in a shorter
    event list."""
    dt_ms, period_ms = 9.346, 200.0
    signal, pulses = _paced_train(40, period_ms, dt_ms, latency_ms=160.0,
                                  amplitudes=[1.0, 0.15], noise=0.004, seed=5)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    # Drop one small beat partway through to desynchronise event-order
    # parity from the true pulse cycle.
    dropped = events[events != events[5]]
    result_pulse = classify_alternans(signal, dropped, dt_ms, pulse_times_ms=pulses)
    result_order = classify_alternans(signal, dropped, dt_ms, pulse_times_ms=None)
    assert result_pulse["classification"] == "large_alternans"
    # The naive fallback is not required to fail, but the pulse-anchored
    # ratio must stay close to the undropped case's ~0.73, which the
    # event-order fallback is not guaranteed to do.
    assert result_pulse["alt_ratio"] >= 0.5


def test_classify_alternans_uses_beat_order_with_two_beats_per_pulse() -> None:
    """Pulse parity must not merge both consecutive beats in a 2:1 cycle."""
    dt_ms, period_ms = 1.0, 1000.0
    pulses = np.arange(12, dtype=float) * period_ms
    signal = np.zeros(13000)
    events = []
    for pulse in pulses:
        for offset, amplitude in ((180, 1.0), (580, 0.2)):
            start = int(pulse + offset)
            signal[start:start + 20] = np.linspace(0.0, amplitude, 20)
            signal[start + 20:start + 180] = amplitude * np.exp(-np.arange(160) / 60)
            events.append(start + 20)
    result = classify_alternans(signal, np.asarray(events), dt_ms, pulse_times_ms=pulses)
    assert result["parity_source"] == "event_order_multi_response"
    assert result["classification"] == "large_alternans"


def test_classify_alternans_uses_beat_order_with_two_to_one_capture() -> None:
    """A beat every two pulses still has a meaningful consecutive parity."""
    dt_ms, period_ms = 1.0, 500.0
    pulses = np.arange(24, dtype=float) * period_ms
    signal, _ = _paced_train(12, 1000.0, dt_ms, latency_ms=180.0, amplitudes=[1.0, 1.0], noise=0.001, seed=11)
    events = detect_events(signal, dt_ms, pulse_times_ms=None)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)
    assert result["parity_source"] == "event_order_sparse_capture"
    assert result["classification"] == "uniform"


def test_classify_alternans_survives_a_phase_reversal() -> None:
    """Large and small beats swap places half-way: pulse parity alone cancels
    the two halves, the re-anchored groups keep the alternans."""
    dt_ms, period_ms = 9.346, 250.0
    amplitudes = [1.0, 0.4] * 10 + [0.4, 1.0] * 10
    signal, pulses = _paced_train(40, period_ms, dt_ms, latency_ms=160.0,
                                  amplitudes=amplitudes, noise=0.005, seed=21)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    fixed = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses, phase_reversal_min_run=None)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)
    assert fixed["classification"] == "uniform"
    assert result["classification"] in {"small_alternans", "large_alternans"}
    assert result["alt_ratio"] >= 0.15
    assert result["phase_reversals"] == 1


def test_classify_alternans_noise_does_not_reanchor() -> None:
    """Uniform beats with noise change phase sign every beat or two, never for
    five beats, so the parity and the ratio stay those of the pulse phase."""
    dt_ms, period_ms = 9.346, 500.0
    signal, pulses = _paced_train(30, period_ms, dt_ms, latency_ms=200.0,
                                  amplitudes=[1.0, 1.0], noise=0.02, seed=22)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    result = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)
    fixed = classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses, phase_reversal_min_run=None)
    assert result["classification"] == fixed["classification"] == "uniform"
