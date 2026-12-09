"""Transient-detectability measure ``beat_corr_bw``."""

import numpy as np

from transientkit.transient_detectability import (
    TransientDetectabilityConfig, beat_correlation,
    lowpass, measure_transient_detectability,
)

from transientkit.config import load_config


def _paced_trace(dt=3.61, hz=2.0, beats=20, noise=0.0, seed=0):
    cycle = 1000.0 / hz
    n = int(round((beats + 1) * cycle / dt))
    t = np.arange(n) * dt
    events = (np.arange(1, beats + 1) * cycle / dt).round().astype(int)
    signal = np.zeros(n)
    for e in events:
        rel = t - e * dt
        signal += np.where(rel >= 0, np.exp(-np.clip(rel, 0, None) / 80.0), 0.0)
    signal += np.random.default_rng(seed).normal(0, noise, n)
    return signal, events


def test_clean_repeated_transients_correlate_and_noise_does_not() -> None:
    clean, events = _paced_trace()
    value, windows = beat_correlation(clean, events, 3.61, 500.0)
    assert windows >= 18 and value > 0.99
    noise = np.random.default_rng(1).normal(0, 1, len(clean))
    value_noise, _ = beat_correlation(noise, events, 3.61, 500.0)
    assert value_noise < 0.3


def test_fewer_than_three_windows_is_missing_with_reason() -> None:
    signal, events = _paced_trace(beats=2)
    row = measure_transient_detectability(signal, events, dt_ms=3.61, nominal_frequency_hz=2.0,
                                          config=TransientDetectabilityConfig())
    assert np.isnan(row["beat_corr_bw"])
    assert row["measurement_status"] == "not_measured"
    assert row["measurement_reason"] == "fewer_than_minimum_windows"


def test_no_nominal_frequency_is_missing_with_reason() -> None:
    signal, events = _paced_trace()
    row = measure_transient_detectability(signal, events, dt_ms=3.61, nominal_frequency_hz=None,
                                          config=TransientDetectabilityConfig())
    assert np.isnan(row["beat_corr_bw"]) and row["measurement_reason"] == "no_nominal_frequency"


def test_lowpass_keeps_gaps_and_band_matching_raises_noisy_correlation() -> None:
    signal, events = _paced_trace(noise=0.4, seed=3)
    with_gap = signal.copy()
    with_gap[100:105] = np.nan
    filtered = lowpass(with_gap, 3.61, 20.0, 4)
    assert np.isnan(filtered[100:105]).all() and np.isfinite(filtered[:100]).all()
    raw_value, _ = beat_correlation(signal, events, 3.61, 500.0)
    row = measure_transient_detectability(signal, events, dt_ms=3.61, nominal_frequency_hz=2.0,
                                          config=TransientDetectabilityConfig())
    assert row["measurement_status"] == "measured" and row["beat_corr_bw"] > raw_value


def test_packaged_defaults_hold_the_definition() -> None:
    assert load_config("calcium").transient_detectability == TransientDetectabilityConfig(20.0, 4, 0.35, 0.65, 3)
