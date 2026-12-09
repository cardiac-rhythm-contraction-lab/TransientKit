"""Paced-gap recovery on synthetic paced trains."""

import numpy as np
import pytest

from transientkit.analysis import detect_events, recover_paced_gap_events
from transientkit.config import load_config


def recover(signal, dt, pulses, base):
    return recover_paced_gap_events(signal, dt, pulses, base, **load_config("voltage").paced_recovery)


def synthetic(hz, mode):
    dt = 5.0
    pulses = np.arange(40) * 1000 / hz
    t = np.arange(0, pulses[-1] + 1000 / hz, dt)
    centres = pulses + 40 + np.where(np.arange(40) % 2 == 0, -8, 8)
    if mode != "small_alternating":
        centres[20:] += 70
    amplitudes = (np.where(np.arange(40) % 2 == 0, 1., 0.) if mode == "true_2_to_1"
                  else np.where(np.arange(40) % 2 == 0, 1., .2) if mode == "small_alternating"
                  else np.ones(40))
    signal = sum(a * np.exp(-.5 * ((t - c) / 20)**2) for c, a in zip(centres, amplitudes))
    signal += np.random.default_rng(1032).normal(0, .004, len(t))
    return signal, dt, pulses, centres[amplitudes > 0]


@pytest.mark.parametrize("hz", [4, 5])
@pytest.mark.parametrize("mode", ["full_responses", "true_2_to_1", "small_alternating"])
def test_fast_responses_and_true_block_are_distinguished(hz, mode):
    signal, dt, pulses, expected = synthetic(hz, mode)
    base = detect_events(signal, dt, pulse_times_ms=pulses)
    result = recover(signal, dt, pulses, base)
    assert len(result) == len(expected)
    assert set(base) <= set(result)
    assert all(np.min(np.abs(result * dt - peak)) <= 3 * dt for peak in expected)
    if mode == "full_responses":
        assert np.min(np.diff(expected)) < 250
        assert len(base) < len(result)
    elif mode == "true_2_to_1":
        assert len(result) == len(pulses) // 2
    else:
        np.testing.assert_array_equal(base, result)


def test_absent_pulses_preserve_event_bytes():
    signal, dt, _, _ = synthetic(5, "full_responses")
    base = detect_events(signal, dt)
    assert recover(signal, dt, None, base).tobytes() == base.tobytes()


def test_noise_only_cannot_force_one_response_per_pulse():
    pulses = np.arange(40) * 200.
    signal = np.random.default_rng(1032).normal(0, .004, 1600)
    base = detect_events(signal, 5, pulse_times_ms=pulses)
    np.testing.assert_array_equal(recover(signal, 5, pulses, base), base)
