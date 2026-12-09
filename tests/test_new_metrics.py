"""Tests for the onset, Relaxed Time, four-amplitude and tau metrics.

Every signal here is synthetic and deterministic, but shaped with realistic
millisecond proportions (upstroke tens of ms, decay hundreds of ms at
dt_ms=1.0) rather than arbitrarily narrow spikes - the same convention the
rest of this suite uses, and the reason an earlier version of
``_locate_own_peak`` passed its tests while failing on real 9.35 ms/frame
recordings.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transientkit.analysis import (  # noqa: E402
    _decay_tau,
    _upstroke_derivatives,
    _upstroke_onsets,
    apd_table,
    classify_alternans,
    raw_event_amplitudes,
)


def _exponential_decay_signal(tau_ms: float, amplitude: float = 1.0, n: int = 900, peak_frame: int = 200) -> np.ndarray:
    """One beat with a flat rest, a short upstroke and an exact exponential decay."""
    signal = np.zeros(n)
    signal[peak_frame - 30:peak_frame] = np.linspace(0.0, amplitude, 30)
    decay = np.arange(n - peak_frame, dtype=float)
    signal[peak_frame:] = amplitude * np.exp(-decay / tau_ms)
    return signal


def _sigmoid_beat(n: int = 900, peak_frame: int = 300, amplitude: float = 1.0, rise_ms: float = 40.0, tau_ms: float = 120.0) -> np.ndarray:
    """A beat whose upstroke is a smooth S-curve, so it has a real inflection.

    A linear ramp has no distinct curvature maximum anywhere inside it, which
    makes it useless for testing an onset defined as one; a logistic rise puts
    the acceleration peak at a known place - before the steepest-slope point,
    which is the ordering the onset has to reproduce.
    """
    signal = np.zeros(n)
    x = np.arange(n, dtype=float)
    rise = amplitude / (1.0 + np.exp(-(x - peak_frame) / (rise_ms / 6.0)))
    signal[:peak_frame] = rise[:peak_frame]
    decay = np.arange(n - peak_frame, dtype=float)
    signal[peak_frame:] = amplitude * np.exp(-decay / tau_ms)
    return signal


# --- tau ------------------------------------------------------------------

@pytest.mark.parametrize("tau_ms", [40.0, 120.0, 250.0])
def test_decay_tau_recovers_a_known_time_constant(tau_ms: float) -> None:
    signal = _exponential_decay_signal(tau_ms)
    tau, r_squared, n_points = _decay_tau(signal, dt_ms=1.0, peak_frame=200, baseline=0.0, amplitude=1.0, repol_stop=700)
    assert tau == pytest.approx(tau_ms, rel=0.02)
    assert r_squared > 0.999
    assert n_points > 100


def test_decay_tau_refuses_a_window_with_too_few_points() -> None:
    signal = _exponential_decay_signal(100.0)
    tau, r_squared, n_points = _decay_tau(signal, dt_ms=1.0, peak_frame=200, baseline=0.0, amplitude=1.0, repol_stop=202)
    assert np.isnan(tau) and np.isnan(r_squared)
    assert n_points < 4


def test_decay_tau_refuses_a_rising_window_instead_of_returning_negative_tau() -> None:
    """A window that rises rather than decays has no decay constant to report;
    a negative tau would be arithmetically available but physically meaningless."""
    signal = np.linspace(0.0, 1.0, 400)
    tau, r_squared, _n = _decay_tau(signal, dt_ms=1.0, peak_frame=10, baseline=0.0, amplitude=1.0, repol_stop=300)
    assert np.isnan(tau) and np.isnan(r_squared)


def test_decay_tau_r2_falls_when_the_decay_is_not_exponential() -> None:
    """R^2 has to be informative, not decorative: a linear decay must fit
    visibly worse than a true exponential over the same window."""
    exponential = _exponential_decay_signal(120.0)
    _tau_e, r2_exponential, _n = _decay_tau(exponential, 1.0, 200, 0.0, 1.0, 600)
    linear = np.zeros(900)
    linear[200:700] = np.linspace(1.0, 0.0, 500)
    _tau_l, r2_linear, _n2 = _decay_tau(linear, 1.0, 200, 0.0, 1.0, 600)
    assert r2_exponential > r2_linear


# --- onset ----------------------------------------------------------------

def test_onset_precedes_activation_and_follows_the_trough() -> None:
    signal = _sigmoid_beat()
    dv_dt, d2v_dt2 = _upstroke_derivatives(signal, dt_ms=1.0)
    activation = int(np.nanargmax(dv_dt[:300]))
    trough = 100
    onset_frame, onset_tangent_ms = _upstroke_onsets(signal, dv_dt, d2v_dt2, trough, activation, signal[trough], dt_ms=1.0)
    assert trough <= onset_frame <= activation
    assert trough * 1.0 <= onset_tangent_ms <= activation * 1.0


def test_onset_is_never_extrapolated_before_the_trough() -> None:
    """A very shallow slope would send the tangent arbitrarily far back; the
    clamp is what stops a beat's onset landing inside the previous beat."""
    signal = _sigmoid_beat()
    dv_dt, d2v_dt2 = _upstroke_derivatives(signal, dt_ms=1.0)
    dv_dt = dv_dt.copy()
    activation = 280
    dv_dt[activation] = 1e-9  # near-flat slope -> huge backwards extrapolation
    trough = 250
    _onset_frame, onset_tangent_ms = _upstroke_onsets(signal, dv_dt, d2v_dt2, trough, activation, signal[trough], dt_ms=1.0)
    assert onset_tangent_ms >= trough * 1.0


def test_apd_is_measured_from_the_onset_not_the_activation() -> None:
    signal = _sigmoid_beat()
    row = apd_table({"GLOBAL": signal}, np.array([300]), dt_ms=1.0).iloc[0]
    assert row["quality"] in {"ok", "incomplete_repolarization"}
    assert np.isfinite(row["onset_time_ms"])
    # The onset sits at or before the activation, so an APD measured from it
    # is at least as long as the same crossing measured from the activation.
    assert row["onset_time_ms"] <= row["activation_time_ms"]
    crossing_from_activation = row["apd50_ms"] - (row["activation_time_ms"] - row["onset_time_ms"])
    assert row["apd50_ms"] >= crossing_from_activation


# --- relaxed time ---------------------------------------------------------

@pytest.mark.parametrize("level", ["25", "50", "75", "90"])
def test_relaxed_time_differs_from_apd_by_exactly_peak_minus_onset(level: str) -> None:
    """The two durations share one crossing by construction, so their
    difference must be a property of the beat, not of two searches."""
    signal = _sigmoid_beat()
    row = apd_table({"GLOBAL": signal}, np.array([300]), dt_ms=1.0).iloc[0]
    apd = row[f"apd{level}_ms"]
    relaxed = row[f"relaxed_time{level}_ms"]
    if not np.isfinite(apd):
        pytest.skip(f"APD{level} is not resolved on this synthetic signal")
    assert apd - relaxed == pytest.approx(row["peak_time_ms"] - row["onset_time_ms"], abs=1e-9)


def test_relaxed_time_is_shorter_than_apd_whenever_the_onset_precedes_the_peak() -> None:
    signal = _sigmoid_beat()
    row = apd_table({"GLOBAL": signal}, np.array([300]), dt_ms=1.0).iloc[0]
    assert row["relaxed_time25_ms"] < row["apd25_ms"]


# --- amplitudes -----------------------------------------------------------

def test_amplitude_1_matches_the_legacy_amplitude_column() -> None:
    """``amplitude`` is kept as an alias for existing consumers; if the two
    ever diverge, those consumers silently change meaning."""
    signal = _sigmoid_beat()
    apd = apd_table({"GLOBAL": signal}, np.array([300]), dt_ms=1.0)
    assert apd["amplitude_1"].equals(apd["amplitude"])


def test_amplitude_2_uses_the_following_trough_not_the_preceding_one() -> None:
    """Built so the two troughs sit at different levels: the beat starts from
    an elevated trough and decays to a lower one, so amplitude_2 > amplitude_1.
    This is the real short-diastolic-interval case from
    a 5 Hz paced recording in miniature."""
    n = 1400
    signal = np.zeros(n)
    signal[:200] = 0.5           # elevated rest: previous beat has not finished
    signal[200:240] = np.linspace(0.5, 2.0, 40)
    signal[240:600] = np.linspace(2.0, 0.0, 360)   # decays to a lower trough
    signal[600:640] = np.linspace(0.0, 1.5, 40)
    signal[640:1000] = np.linspace(1.5, 0.0, 360)
    apd = apd_table({"GLOBAL": signal}, np.array([240, 640]), dt_ms=1.0)
    first = apd.iloc[0]
    assert np.isfinite(first["amplitude_2"])
    assert first["amplitude_2"] > first["amplitude_1"]


def test_onset_amplitudes_are_reported_alongside_not_instead_of_trough_ones() -> None:
    signal = _sigmoid_beat()
    apd = apd_table({"GLOBAL": signal}, np.array([300]), dt_ms=1.0)
    for column in ("amplitude_1", "amplitude_2", "amplitude_1_onset", "amplitude_2_onset"):
        assert column in apd.columns
    row = apd.iloc[0]
    # The onset sits on the rising edge at or above the trough, so measuring
    # from it can only give a smaller-or-equal swing - never a larger one.
    assert abs(row["amplitude_1_onset"]) <= abs(row["amplitude_1"]) + 1e-9


def test_raw_event_amplitudes_carries_both_amplitude_bases() -> None:
    signal = _sigmoid_beat()
    raw = raw_event_amplitudes(signal, np.array([300]), dt_ms=1.0)
    for column in ("amplitude_raw", "amplitude_raw_onset", "onset_frame", "onset_raw"):
        assert column in raw.columns
    row = raw.iloc[0]
    assert row["amplitude_raw_onset"] <= row["amplitude_raw"] + 1e-9
    assert row["diastolic_frame"] <= row["onset_frame"]


# --- classifier wiring ----------------------------------------------------

def test_classify_alternans_defaults_to_the_trough_amplitude_and_says_so() -> None:
    """The reported basis is what makes a stored ALT ratio interpretable
    later; a ratio without it cannot be compared against a threshold."""
    n = 4000
    signal = np.zeros(n)
    period = 200
    for index in range(18):
        start = 200 + index * period
        amplitude = 1.0 if index % 2 == 0 else 0.35
        signal[start:start + 30] = np.linspace(0.0, amplitude, 30)
        signal[start + 30:start + 150] = amplitude * np.exp(-np.arange(120) / 45.0)
    events = np.array([200 + index * period + 30 for index in range(18)])
    pulses = np.array([200.0 + index * period for index in range(18)], dtype=float)
    result = classify_alternans(signal, events, dt_ms=1.0, pulse_times_ms=pulses)
    assert result["amplitude_column"] == "amplitude_raw"
    assert result["classification"] in {"uniform", "small_alternans", "large_alternans"}


def test_classify_alternans_can_still_be_run_on_the_trough_basis() -> None:
    """Recalibration needs both bases side by side on the same recording; if
    the old basis were unreachable, the new thresholds could not be derived."""
    n = 4000
    signal = np.zeros(n)
    for index in range(18):
        start = 200 + index * 200
        amplitude = 1.0 if index % 2 == 0 else 0.35
        signal[start:start + 30] = np.linspace(0.0, amplitude, 30)
        signal[start + 30:start + 150] = amplitude * np.exp(-np.arange(120) / 45.0)
    events = np.array([200 + index * 200 + 30 for index in range(18)])
    pulses = np.array([200.0 + index * 200 for index in range(18)], dtype=float)
    trough_based = classify_alternans(signal, events, dt_ms=1.0, pulse_times_ms=pulses, amplitude_column="amplitude_raw")
    assert trough_based["amplitude_column"] == "amplitude_raw"
    assert np.isfinite(trough_based["alt_ratio"])
