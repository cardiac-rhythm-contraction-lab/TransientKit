from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transientkit.analysis import _high_frequency_noise, detect_events  # noqa: E402


def _asymmetric_beat(n: int, peak_frame: int, decay_frames: int) -> np.ndarray:
    signal = np.zeros(n)
    signal[peak_frame - 3:peak_frame + 1] = np.linspace(0, 1, 4)
    signal[peak_frame:peak_frame + decay_frames] = np.linspace(1, 0, decay_frames)
    return signal


def test_detect_events_smoothing_window_scales_at_coarse_sampling() -> None:
    """Confirmed on a real 19 ms/frame recording (a pair of 4-5 Hz recordings):
    the old fixed 31-sample smoothing window became ~589 ms wide at that
    sampling rate and shifted the detected peak by ~76-190 ms from the
    trace's true maximum, which then made apd_table's own bounded
    peak-search window miss it entirely. The detected peak must stay much
    closer to the true one now that the smoothing window is expressed in
    milliseconds instead of a fixed sample count."""
    dt_ms = 19.0
    true_peak_frame = 1000
    signal = _asymmetric_beat(n=2000, peak_frame=true_peak_frame, decay_frames=150)
    peaks = detect_events(signal, dt_ms)
    assert len(peaks) == 1
    assert abs(int(peaks[0]) - true_peak_frame) <= 4  # well under the ~10-frame shift the old fixed window produced


def test_detect_events_smoothing_window_unchanged_at_3_61ms() -> None:
    """3.61 ms/frame is what this smoothing window was originally
    calibrated on (112 ms / 3.61 ms rounds to exactly the old hardcoded 31
    samples)."""
    dt_ms = 3.61
    true_peak_frame = 1000
    signal = _asymmetric_beat(n=2000, peak_frame=true_peak_frame, decay_frames=80)
    peaks = detect_events(signal, dt_ms)
    assert len(peaks) == 1
    # Before the post-hoc peak-location refinement (2026-08-26) this same
    # shape at this sampling rate always came back shifted by 9 frames from
    # the true maximum, due to the heavy pre-smoothing biasing the detected
    # peak towards the beat's slow-decay side. The refinement snaps the
    # accepted peak back onto the true (unsmoothed) extremum.
    assert int(peaks[0]) == true_peak_frame


def _paced_train(n_pulses: int, period_ms: float, dt_ms: float, latency_ms: float,
                 amplitudes: list[float], noise: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic paced recording: one beat per pulse at a fixed latency.

    ``amplitudes`` is cycled over the pulses, so ``[1.0, 0.15]`` reproduces
    the amplitude alternans that the development dataset's real 4-5 Hz calcium recordings
    show, where the small beat is a small fraction of its neighbours.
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


def test_paced_route_recovers_small_alternating_beat_at_5hz() -> None:
    """The bottom-up path cannot resolve 1:1 capture at 5 Hz at all:
    min_distance_ms=250 is 27 frames at 9.346 ms/frame while a 5 Hz cycle is
    21.4 frames, so find_peaks can never return two consecutive beats.
    Confirmed on real recordings (a 5 Hz paced recording
    calcium: 25 events for 50 pulses, while voltage of the same experiment resolved
    49). With the pulse train supplied, every cycle must be resolved even
    though the alternating beat is a small fraction of its neighbours."""
    dt_ms, period_ms = 9.346, 200.0
    signal, pulses = _paced_train(40, period_ms, dt_ms, latency_ms=160.0,
                                  amplitudes=[1.0, 0.15], noise=0.004)
    assert len(detect_events(signal, dt_ms)) < 30  # bottom-up cannot do it
    peaks = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    assert 38 <= len(peaks) <= 40


def test_paced_route_rejects_decay_ripple_off_the_expected_phase() -> None:
    """The four confirmed false positives of
    a 5 Hz paced recording (calcium, frames 349/420/519/677)
    are noise ripples on a large beat's decay, sitting 58-69 ms off the
    expected phase - 2.5x further out than the worst genuine weak beat
    (20 ms). A ripple planted mid-decay must not become an event, and must
    not displace the real beat of its own cycle either."""
    dt_ms, period_ms = 9.346, 200.0
    signal, pulses = _paced_train(30, period_ms, dt_ms, latency_ms=160.0,
                                  amplitudes=[1.0], noise=0.002)
    ripple = max(2, int(round(30.0 / dt_ms)))
    for index in range(2, 28, 2):
        # 65 ms past this cycle's own beat: inside the cycle, outside the
        # +-20%-of-period acceptance window around the latency.
        start = int(round((index * period_ms + 160.0 + 65.0) / dt_ms))
        if start + 2 * ripple < len(signal):
            signal[start:start + ripple] += np.linspace(0.0, 0.18, ripple)
            signal[start + ripple:start + 2 * ripple] += np.linspace(0.18, 0.0, ripple)
    peaks = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    assert len(peaks) <= 30  # one per cycle at most, ripples excluded
    phases = np.mod(peaks * dt_ms - pulses[0], period_ms)
    deviations = np.abs((phases - np.median(phases) + period_ms / 2) % period_ms - period_ms / 2)
    assert deviations.max() <= 0.2 * period_ms


def test_paced_route_recovers_a_second_genuine_beat_inside_the_cycle() -> None:
    """A preparation whose intrinsic rate outruns the pacing rate beats more
    than once per cycle, and a strict one-event-per-cycle rule drops exactly
    half of those beats. Confirmed on real 1 Hz recordings
    (a 1 Hz paced recording, a 1 Hz paced recording,
    a 1 Hz paced recording, all six channels): ~20 full action potentials
    under 10 pacing cycles, reported as 10. The second beat here is a full
    beat well clear of its cycle's response, so both must be reported."""
    dt_ms, period_ms = 9.346, 1000.0
    signal, pulses = _paced_train(10, period_ms, dt_ms, latency_ms=150.0,
                                  amplitudes=[1.0], noise=0.004)
    rise = max(2, int(round(40.0 / dt_ms)))
    decay = max(3, int(round(0.30 * period_ms / dt_ms)))
    for index in range(10):
        # 550 ms past this cycle's own beat: same cycle, far outside both the
        # phase window and the 250 ms refractory band.
        start = int(round((index * period_ms + 150.0 + 550.0) / dt_ms)) - rise
        if start < 0 or start + rise + decay >= len(signal):
            continue
        signal[start:start + rise] += np.linspace(0.0, 0.85, rise)
        signal[start + rise:start + rise + decay] += np.linspace(0.85, 0.0, decay)
    peaks = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    assert len(peaks) >= 18  # both beats of (almost) every cycle, not 10


def test_paced_route_second_beat_rejected_when_it_is_only_baseline_ripple() -> None:
    """The upstroke test alone is not enough to admit a second beat, and
    that was measured rather than assumed: on this dataset an upstroke-only
    criterion admitted 42 extra detections across 12 otherwise-correct
    channels, every one of them on baseline ripple between beats rather than
    on a beat, because a slow broad response has a modest upstroke rate that
    noise easily reaches a third of. A candidate that never rises anywhere
    near the recording's own response level must stay rejected."""
    dt_ms, period_ms = 9.346, 1000.0
    signal, pulses = _paced_train(10, period_ms, dt_ms, latency_ms=150.0,
                                  amplitudes=[1.0], noise=0.004)
    rise = max(2, int(round(40.0 / dt_ms)))
    decay = max(3, int(round(0.30 * period_ms / dt_ms)))
    for index in range(10):
        start = int(round((index * period_ms + 150.0 + 550.0) / dt_ms)) - rise
        if start < 0 or start + rise + decay >= len(signal):
            continue
        # A quarter of the real response's height: same position and shape as
        # the genuine second beat above, only much shorter.
        signal[start:start + rise] += np.linspace(0.0, 0.25, rise)
        signal[start + rise:start + rise + decay] += np.linspace(0.25, 0.0, decay)
    peaks = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    assert len(peaks) <= 11  # the paced responses, not the ripples


def test_paced_route_does_not_invent_beats_when_tissue_blocks() -> None:
    """A prior that forced one beat per pulse would fabricate the very
    alternans the development dataset measures. When the tissue genuinely responds to
    only every other pulse (2:1 block - real physiology, and the reason the
    per-cycle acceptance stays data-driven), the unanswered cycles must stay
    empty rather than be filled in from the pulse train."""
    dt_ms, period_ms = 9.346, 200.0
    signal, pulses = _paced_train(40, period_ms, dt_ms, latency_ms=160.0,
                                  amplitudes=[1.0, 0.0], noise=0.004)
    peaks = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    assert len(peaks) <= 22  # ~20 real beats, never ~40


def test_paced_route_keeps_beats_after_the_pulse_train_ends() -> None:
    """Confirmed on a real recording (a 2 Hz paced recording, both
    channels): pacing stops at 9500 ms but the video runs to 11982 ms and the
    tissue keeps beating - three full-amplitude beats at 10393/10907/11402 ms
    with no pulse to be assigned to. The per-cycle path owns only the
    train's own span; outside it the bottom-up result must survive."""
    dt_ms, period_ms = 9.346, 500.0
    signal, pulses = _paced_train(16, period_ms, dt_ms, latency_ms=350.0,
                                  amplitudes=[1.0], noise=0.002)
    tail = np.zeros(int(round(2000.0 / dt_ms)))
    rise = max(2, int(round(40.0 / dt_ms)))
    for centre_ms in (600.0, 1400.0):
        start = int(round(centre_ms / dt_ms))
        tail[start:start + rise] = np.linspace(0.0, 1.0, rise)
        tail[start + rise:start + 3 * rise] = np.linspace(1.0, 0.0, 2 * rise)
    extended = np.concatenate([signal, tail])
    span_stop_ms = pulses[-1] + period_ms
    peaks = detect_events(extended, dt_ms, pulse_times_ms=pulses)
    assert int((peaks * dt_ms > span_stop_ms).sum()) >= 2


def test_paced_route_leaves_unpaced_recordings_untouched() -> None:
    """Every spontaneous recording in this dataset (20 of the 112 audited
    channels) has no pulse train, so it must never reach the per-cycle path
    - the previously validated bottom-up behaviour has to be preserved
    byte-for-byte."""
    dt_ms = 9.346
    signal, _ = _paced_train(12, 500.0, dt_ms, latency_ms=350.0, amplitudes=[1.0], noise=0.003)
    baseline = detect_events(signal, dt_ms)
    for empty in (None, np.array([]), np.array([0.0, 500.0])):
        assert np.array_equal(detect_events(signal, dt_ms, pulse_times_ms=empty), baseline)


def test_high_frequency_noise_ignores_the_beats_themselves() -> None:
    """The bottom-up MAD is measured on a component that contains the beats,
    so at 4-5 Hz - where a beat fills the whole cycle - it measures the
    signal rather than the noise (measured 0.084 versus a real noise floor
    of 0.019 on a 5 Hz paced recording, calcium). The
    successive-difference estimate must track the injected noise instead,
    with or without beats on top of it."""
    dt_ms = 9.346
    signal, _ = _paced_train(40, 200.0, dt_ms, latency_ms=160.0, amplitudes=[1.0], noise=0.01)
    estimated = _high_frequency_noise(signal)
    assert 0.005 <= estimated <= 0.02


def test_event_landmarks_baseline_never_crosses_the_previous_peak() -> None:
    """Confirmed on real 4-5 Hz recordings with amplitude alternans
    (a 4 Hz paced recording and a 4 Hz paced recording, both
    calcium): the fixed 300 ms lookback reaches past the previous event's own
    peak whenever consecutive beats are closer together than that (routine
    at these rates - gaps as short as ~150 ms), and can grab a deeper trough
    from the previous cycle instead of the one true valley between the two
    peaks. There is exactly one valley between any two consecutive peaks;
    the reported baseline must be it, never something from an earlier
    cycle."""
    from transientkit.analysis import event_landmarks

    dt_ms = 9.346
    # Two peaks 150 ms apart (fast alternans-like spacing), preceded by a
    # deeper trough further back than 300 ms/dt_ms would otherwise reach.
    n = 400
    signal = np.zeros(n)
    deep_trough_frame = 5
    signal[deep_trough_frame] = -1.0
    first_peak = int(round(200.0 / dt_ms))
    second_peak = first_peak + int(round(150.0 / dt_ms))
    signal[first_peak] = 0.5
    signal[second_peak] = 0.3
    # a shallow (but real) valley strictly between the two peaks
    real_valley = first_peak + (second_peak - first_peak) // 2
    signal[real_valley] = -0.1
    signal[deep_trough_frame:first_peak] = np.linspace(-1.0, 0.5, first_peak - deep_trough_frame)
    signal[first_peak:real_valley] = np.linspace(0.5, -0.1, real_valley - first_peak)
    signal[real_valley:second_peak] = np.linspace(-0.1, 0.3, second_peak - real_valley)

    landmarks = event_landmarks(signal, np.array([first_peak, second_peak]), dt_ms)
    second_baseline = landmarks.iloc[1]["baseline_frame"]
    assert second_baseline > first_peak
    assert abs(int(second_baseline) - real_valley) <= 2


def test_min_concentration_reaches_the_paced_detector():
    """``detect_events`` must pass ``min_concentration`` to the paced path.

    The real case is a 5 Hz paced recording (voltage): the tissue
    answers all 31 pulses 13.5 sigma above the noise, but the phase
    concentration is 0.765 against a minimum of 0.80, so the paced path was
    rejected whole and fell back to the generic detector -- 25 beats, 7 cycles
    without a response and one false positive. Lowering the threshold for that
    recording needs the parameter to travel end to end.
    """
    import numpy as np

    from transientkit.analysis import detect_events

    dt_ms = 4.0
    periodo_ms = 200.0
    n_ciclos = 25
    n = int(n_ciclos * periodo_ms / dt_ms)
    tiempo = np.arange(n) * dt_ms
    pulsos = np.arange(n_ciclos) * periodo_ms
    signal = np.zeros(n)
    generador = np.random.default_rng(0)
    # Deliberately scattered latency: it sinks the phase concentration
    # while the responses stay unmistakable.
    for indice, pulso in enumerate(pulsos):
        latencia = 30.0 + (60.0 if indice % 4 == 0 else 0.0)
        centro = pulso + latencia
        signal += np.exp(-0.5 * ((tiempo - centro) / 12.0) ** 2)
    signal += generador.normal(0, 0.01, n)

    strict = detect_events(signal, dt_ms, pulse_times_ms=pulsos, min_concentration=0.99)
    permissive = detect_events(signal, dt_ms, pulse_times_ms=pulsos, min_concentration=0.50)
    # The permissive threshold must find at least as many beats as the
    # strict one: if the parameter did not arrive, both would give the same.
    assert len(permissive) >= len(strict)
    assert len(permissive) >= n_ciclos - 2
