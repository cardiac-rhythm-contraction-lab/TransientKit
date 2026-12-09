"""Landmark rules (F1 polarity, F2 spike trough, F3 crossing ceiling) on synthetic traces."""
from __future__ import annotations

import numpy as np
import pytest
import pandas as pd

from transientkit.analysis import _diastolic_trough, apd_table
from transientkit.config import load_config
from transientkit.measurements import TraceMeasurementConfig, measure_beats

DT = 9.346


def ap_train(n_beats: int = 6, cycle_ms: float = 1000.0, dt: float = DT, tau_ms: float = 250.0,
             first_ms: float = 400.0, spike: float = 0.0) -> tuple[np.ndarray, list[int]]:
    """Upward APs: 2-sample upstroke to 1, then exp(-t/tau) decay (APD75 = tau ln 4 from the top).

    Returns the trace and the AP-top frames. ``spike`` > 0 adds a one-sample negative stimulus
    artefact two frames before each upstroke.
    """
    n = int(round((first_ms + n_beats * cycle_ms) / dt))
    t = np.arange(n) * dt
    signal = np.zeros(n)
    tops = []
    for k in range(n_beats):
        start = int(round((first_ms + k * cycle_ms) / dt))
        top = start + 2
        tops.append(top)
        signal[start + 1] = 0.5
        signal[top:] = np.exp(-(t[top:] - t[top]) / tau_ms)
        if spike:
            signal[start - 1] -= spike
    return signal, tops


def test_diastolic_trough_upward_ignores_late_event_slope():
    signal, tops = ap_train()
    event = tops[1] + 2  # event two frames after the top: the AP is already decaying there
    legacy = _diastolic_trough(signal, event, tops[0] + 2, DT)
    upward = _diastolic_trough(signal, event, tops[0] + 2, DT, polarity_rule="upward")
    assert legacy[2] == -1.0 and legacy[1] >= signal[tops[1]] - 1e-9  # a1: trough on the AP top
    assert upward[2] == 1.0 and upward[1] == np.min(signal[tops[0] + 3:event + 1]) and upward[0] < tops[1]


def test_apd_table_f1_measures_late_event_beats():
    signal, tops = ap_train()
    events = np.array(tops) + 2
    legacy = apd_table({"GLOBAL": signal}, events, DT)
    upward = apd_table({"GLOBAL": signal}, events, DT, trough_polarity="upward")
    inner = slice(1, -1)
    # Legacy: the trough sits on the AP top, the own-peak window is monotonic.
    assert (legacy.quality.iloc[inner] == "unresolved_peak").all()
    assert (upward.quality.iloc[inner] == "ok").all()
    assert (upward.amplitude.iloc[inner] > 0.9).all()
    # APD75 is about tau ln 4 = 347 ms (+ the rise), never about the 1000 ms cycle.
    assert upward.apd75_ms.iloc[inner].between(330, 380).all()


def test_f1_off_is_legacy_and_on_changes_nothing_for_on_time_events():
    signal, tops = ap_train()
    events = np.array(tops)
    legacy = apd_table({"GLOBAL": signal}, events, DT)
    explicit_off = apd_table({"GLOBAL": signal}, events, DT, trough_polarity="local_slope")
    upward = apd_table({"GLOBAL": signal}, events, DT, trough_polarity="upward")
    pd.testing.assert_frame_equal(legacy, explicit_off)
    pd.testing.assert_frame_equal(legacy, upward)  # on-time upward beats: the slope test already said +1


def test_f1_never_measures_a_non_positive_amplitude():
    rng = np.random.default_rng(7)
    signal = rng.normal(0, 0.05, 900)
    events = np.arange(40, 880, 37)
    table = apd_table({"GLOBAL": signal}, events, DT, trough_polarity="upward")
    measured = table[table.quality.isin(["ok", "incomplete_repolarization"])]
    assert len(measured) and (measured.amplitude > 0).all()


def test_f1_config_switch():
    off = TraceMeasurementConfig(trough_polarity="local_slope", spike_trough_median_ms=None, crossing_stops_at_next_trough=False)
    assert TraceMeasurementConfig().trough_polarity == "upward"  # default = packaged defaults
    assert off.trough_polarity == "local_slope"
    assert load_config("voltage").measurement.trough_polarity == "upward"
    payload = {"event_detection": {}, "alternans": {"small_threshold": 0.15, "large_threshold": 0.5},
               "landmarks_and_duration": {"pre_event_ms": 100.0, "post_event_ms": 200.0, "max_apd_search_ms": 1200.0,
                                          "turning_noise_sigma": 20.0, "trough_lookback_ms": 300.0,
                                          "trough_skip_leading_ms": 0.0, "peak_promotion_fraction": 0.05,
                                          "onset_rule": "rise_fraction", "onset_rise_fraction": 0.1}}
    assert TraceMeasurementConfig.from_mapping(payload).trough_polarity == "local_slope"  # key absent = off
    payload["landmarks_and_duration"]["trough_polarity"] = "upward"
    assert TraceMeasurementConfig.from_mapping(payload).trough_polarity == "upward"


# --- F2: spike-trough guard -------------------------------------------------------------------

SPIKE_ON = dict(spike_trough_median_ms=40.0, spike_trough_amplitude_fraction=0.25, spike_trough_noise_sigma=5.0)


def test_spike_median_span_per_frame_period():
    from transientkit.analysis import _spike_median_span
    assert [_spike_median_span(dt, 40.0) for dt in (3.61, 9.346, 9.434, 19.0, 1.0)] == [11, 5, 5, 3, 41]


def test_diastolic_trough_spike_guard_moves_trough_before_the_artefact():
    signal, tops = ap_train(spike=0.6)
    artefact = tops[1] - 3
    legacy = _diastolic_trough(signal, tops[1], tops[0], DT)
    guarded = _diastolic_trough(signal, tops[1], tops[0], DT, spike_guard=(40.0, 0.25, 5.0), noise=0.0)
    assert legacy[0] == artefact and legacy[1] < -0.55
    # New trough: before the artefact, on the previous beat's decayed tail (~0.02), not on the spike.
    assert guarded[0] <= artefact - 2 and 0 < guarded[1] < 0.03
    assert guarded[1] == pytest.approx(signal[guarded[0]], abs=0.005)


def test_apd_table_f2_measures_from_the_diastolic_floor():
    signal, tops = ap_train(spike=0.6)
    events = np.array(tops)
    legacy = apd_table({"GLOBAL": signal}, events, DT)
    guarded = apd_table({"GLOBAL": signal}, events, DT, **SPIKE_ON)
    inner = slice(1, -1)
    # Legacy (a2): amplitude inflated by the spike, the 75 % target below the floor, crossing on the next spike.
    assert (legacy.amplitude.iloc[inner] > 1.5).all()
    assert (legacy.apd75_ms.iloc[inner].isna() | (legacy.apd75_ms.iloc[inner] > 800)).all()
    assert guarded.amplitude.iloc[inner].between(0.95, 1.05).all()
    assert guarded.apd75_ms.iloc[inner].between(330, 380).all()


def test_f2_does_not_touch_troughs_without_a_sharp_v():
    signal, tops = ap_train()
    signal = signal + np.random.default_rng(3).normal(0, 0.003, len(signal))
    events = np.array(tops)
    legacy = apd_table({"GLOBAL": signal}, events, DT)
    guarded = apd_table({"GLOBAL": signal}, events, DT, **SPIKE_ON)
    pd.testing.assert_frame_equal(legacy, guarded)


def test_f2_config_switch():
    assert TraceMeasurementConfig().spike_trough_median_ms == 40.0
    assert load_config("voltage").measurement.spike_trough_median_ms == 40.0
    assert load_config("calcium").measurement.spike_trough_median_ms is None


# --- F3: crossing ceiling at the next trough --------------------------------------------------

ALL_ON = dict(trough_polarity="upward", **SPIKE_ON)


def premature_train(spike: float = 0.6, tau_ms: float = 250.0) -> tuple[np.ndarray, list[int]]:
    """Beat 2 is followed after only 250 ms by beat 3, so it has not reached 75 % recovery (exp(-1) = 0.37
    of its amplitude left) when beat 3's stimulus spike dips below its 75 % target."""
    starts_ms = [400.0, 1400.0, 1650.0, 2650.0, 3650.0]
    n = int(round(4700.0 / DT))
    t = np.arange(n) * DT
    signal = np.zeros(n)
    tops = []
    for start_ms in starts_ms:
        start = int(round(start_ms / DT))
        top = start + 2
        tops.append(top)
        signal[start + 1] = (signal[start] + 1.0) / 2
        signal[top:] = np.exp(-(t[top:] - t[top]) / tau_ms)
        signal[start - 1] -= spike
    return signal, tops


def test_f3_no_crossing_on_the_next_beats_spike():
    signal, tops = premature_train()
    events = np.array(tops)
    without = apd_table({"GLOBAL": signal}, events, DT, **ALL_ON)
    with_f3 = apd_table({"GLOBAL": signal}, events, DT, **ALL_ON, crossing_stops_at_next_trough=True)
    beat2_without, beat2 = without.iloc[1], with_f3.iloc[1]
    next_trough_ms = with_f3.iloc[2].trough_time_ms
    # Without F3 the 75 % level is "reached" on beat 3's spike, after beat 3's trough.
    assert np.isfinite(beat2_without.apd75_ms)
    assert beat2_without.onset_time_ms + beat2_without.apd75_ms > next_trough_ms
    # With F3 it is not reached before the next trough: NaN, incomplete; the earlier levels are unchanged.
    assert np.isnan(beat2.apd75_ms) and np.isnan(beat2.apd90_ms)
    assert beat2.quality == "incomplete_repolarization"
    assert beat2.apd25_ms == beat2_without.apd25_ms and beat2.apd50_ms == beat2_without.apd50_ms
    assert beat2.tau_ms == beat2_without.tau_ms
    assert beat2.repolarization_at_next_beat_pct == beat2_without.repolarization_at_next_beat_pct
    # Beats that repolarise before their next trough are unchanged.
    for i in (0, 2, 3, 4):
        pd.testing.assert_series_equal(with_f3.iloc[i], without.iloc[i], check_names=False)


def test_f3_crossing_never_after_next_trough():
    signal, tops = premature_train()
    table = apd_table({"GLOBAL": signal}, np.array(tops), DT, **ALL_ON, crossing_stops_at_next_trough=True)
    for i in range(len(table) - 1):
        row, next_trough = table.iloc[i], table.iloc[i + 1].trough_time_ms
        for level in (25, 50, 75, 90):
            crossing = row.peak_time_ms + row[f"relaxed_time{level}_ms"]
            assert not np.isfinite(crossing) or crossing <= next_trough + 1e-9


def test_f3_off_is_legacy_and_changes_the_config_hash():
    signal, tops = premature_train()
    events = np.array(tops)
    pd.testing.assert_frame_equal(apd_table({"GLOBAL": signal}, events, DT),
                                  apd_table({"GLOBAL": signal}, events, DT, crossing_stops_at_next_trough=False))
    assert TraceMeasurementConfig().crossing_stops_at_next_trough is True
    assert load_config("voltage", {"landmarks_and_duration": {"crossing_stops_at_next_trough": False}}).config_hash         != load_config("voltage").config_hash


# --- F2 per signal kind (voltage only by default) ---------------------------------------------

def _measure(kind, signal, events, overrides=None):
    config = load_config(kind, overrides).measurement
    return measure_beats(signal, DT, kind, confirmed_frequency_hz=1.0,
                         event_frames=np.asarray(events), config=config).beats


def test_f2_applies_to_voltage_only_by_default():
    signal, tops = ap_train(spike=0.6)
    events = np.array(tops)
    artefact_ms = (tops[1] - 3) * DT
    voltage = _measure("voltage", signal, events)
    calcium = _measure("calcium", signal, events)
    calcium_on = _measure("calcium", signal, events, {"kinds": {"calcium": {"landmarks_and_duration": {"spike_trough_median_ms": 40.0}}}})
    assert voltage.trough_time_ms.iloc[1] < artefact_ms - DT  # F2 moved the voltage trough before the artefact
    assert calcium.trough_time_ms.iloc[1] == pytest.approx(artefact_ms)  # calcium keeps the F1 trough
    assert calcium_on.trough_time_ms.iloc[1] == pytest.approx(voltage.trough_time_ms.iloc[1])  # switched on per kind


# --- F2b (own-peak window after the artefact) ---------------------------------------

def test_f2b_late_event_with_spike_is_measured_not_low_amplitude():
    # The event is 2 frames after the AP top (a1) and a sampled spike precedes the upstroke.
    # F1 takes the spike as the window minimum, F2 moves the trough before it; without F2b the spike,
    # now right of the trough, is the first prominent |signal - trough| excursion (negative amplitude).
    # As in the reviewed case (spike excursion 0.42 > AP 0.40) the spike is deeper than the AP is tall.
    signal, tops = ap_train(spike=1.3)
    events = np.array(tops) + 2
    table = apd_table({"GLOBAL": signal}, events, DT, **ALL_ON)
    inner = slice(1, -1)
    assert (table.quality.iloc[inner] == "ok").all()
    assert table.amplitude.iloc[inner].between(0.95, 1.05).all()
    assert table.peak_time_ms.iloc[inner].to_numpy() == pytest.approx(np.array(tops[1:-1]) * DT)
    assert table.apd75_ms.iloc[inner].between(330, 380).all()


def test_f2b_records_the_artefact_only_when_f2_fires():
    signal, tops = ap_train(spike=0.6)
    found = {}
    _diastolic_trough(signal, tops[1], tops[0], DT, spike_guard=(40.0, 0.25, 5.0), artefacts=found)
    assert found == {tops[1]: tops[1] - 3}
    clean, clean_tops = ap_train()
    found = {}
    _diastolic_trough(clean, clean_tops[1], clean_tops[0], DT, spike_guard=(40.0, 0.25, 5.0), artefacts=found)
    assert found == {}


# --- cap A (maximum V width, 2 samples) ----------------------------------------------

def test_valley_width_samples():
    from transientkit.analysis import _valley_width_samples
    x = np.array([0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0])
    assert _valley_width_samples(x, 4) == 1
    y = np.array([0.0, 0.0, 0.0, -0.6, -1.0, -0.6, 1.0])
    assert _valley_width_samples(y, 4) == 3  # L = mean(y[1], y[2]) = 0, half depth -0.5: y[3..5]


def wide_v_train():
    """ap_train with, before beat 2's upstroke, a V three samples wide (-0.4, -0.7, -0.4) instead of a spike."""
    signal, tops = ap_train()
    start = tops[1] - 2
    signal[start - 4:start - 1] += np.array([-0.4, -0.7, -0.4])
    return signal, tops


def test_cap_keeps_one_sample_spike_and_leaves_a_wide_v():
    from transientkit.analysis import _valley_width_samples
    spike, tops = ap_train(spike=0.6)
    found = {}
    capped = _diastolic_trough(spike, tops[1], tops[0], DT, spike_guard=(40.0, 0.25, 5.0, 2), artefacts=found)
    assert found and capped[0] < tops[1] - 3  # 1-sample spike: still replaced
    wide, wtops = wide_v_train()
    v_frame = wtops[1] - 2 - 3
    assert _valley_width_samples(wide, v_frame) == 3
    uncapped = _diastolic_trough(wide, wtops[1], wtops[0], DT, spike_guard=(40.0, 0.25, 5.0))
    found = {}
    capped = _diastolic_trough(wide, wtops[1], wtops[0], DT, spike_guard=(40.0, 0.25, 5.0, 2), artefacts=found)
    assert uncapped[0] != v_frame  # v1 F2 fires on the wide V
    assert capped[0] == v_frame and not found  # cap A leaves it as the real minimum


def test_cap_none_is_v1_and_config():
    signal, tops = wide_v_train()
    events = np.array(tops)
    v1 = apd_table({"GLOBAL": signal}, events, DT, **ALL_ON)
    pd.testing.assert_frame_equal(v1, apd_table({"GLOBAL": signal}, events, DT, **ALL_ON, spike_trough_max_width_samples=None))
    assert not v1.equals(apd_table({"GLOBAL": signal}, events, DT, **ALL_ON, spike_trough_max_width_samples=2))
    assert TraceMeasurementConfig().spike_trough_max_width_samples == 2
