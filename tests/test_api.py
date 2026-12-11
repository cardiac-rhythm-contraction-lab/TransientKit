"""End-to-end behaviour of ``measure_trace`` on synthetic paced traces."""

import numpy as np
import pandas as pd
import pytest

from transientkit import ReferenceEvents, load_config, measure_trace

DT = 5.0


def paced(n_beats=30, cycle_ms=500.0, latency_ms=20.0, amplitudes=(1.0,), tau_ms=120.0, noise=0.01, seed=0,
          baseline=1000.0, gain=100.0, lead_ms=300.0):
    n = int(round((lead_ms + (n_beats + 1) * cycle_ms) / DT))
    t = np.arange(n) * DT
    pulses = lead_ms + np.arange(n_beats) * cycle_ms
    signal = np.zeros(n)
    for k, pulse in enumerate(pulses):
        rel = t - (pulse + latency_ms)
        amplitude = amplitudes[k % len(amplitudes)]
        rise = np.clip(rel / 15.0, 0, 1)
        signal += amplitude * np.where(rel >= 0, rise * np.exp(-np.clip(rel - 15.0, 0, None) / tau_ms), 0.0)
    signal += np.random.default_rng(seed).normal(0, noise, n)
    return baseline + gain * signal, pulses


def test_tables_and_provenance():
    trace, pulses = paced()
    result = measure_trace(trace, DT, "voltage", pulses_ms=pulses, nominal_frequency_hz=2.0, confirmed_frequency_hz=2.0)
    assert len(result.events) == len(result.beats) > 20
    assert set(result.beat_metrics["kind"]) == {"voltage"}
    assert "APD75" in set(result.beat_metrics.metric_name)
    for table in (result.rhythm, result.signal_quality, result.detectability, result.metric_quality, result.recovery):
        assert len(table) == 1
    assert set(result.qc.rule_id) == {"finite_fraction", "signal_dynamic_range", "snr_global_min",
                                      "saturation_fraction", "terminal_frame_artifact"}
    assert result.rhythm.rhythm_class.iloc[0] == "uniform"
    assert result.detectability.measurement_status.iloc[0] == "measured"
    assert result.config_hash == load_config("voltage").config_hash
    assert result.parameters["kind"] == "voltage"
    np.testing.assert_array_equal(result.reference.times_ms, result.events.event_time_ms_clock.to_numpy())


def test_window_and_time_anchor_shift_frames_and_pulses_consistently():
    trace, pulses = paced()
    whole = measure_trace(trace, DT, "voltage", pulses_ms=pulses)
    start = 200
    window = measure_trace(trace, DT, "voltage", pulses_ms=pulses + 1000.0, window=(start, len(trace) - 1),
                           time_anchor=(0, 1000.0))
    inside = whole.events[whole.events.event_frame_trace >= start + 20]
    got = window.events.set_index("event_frame_trace").loc[inside.event_frame_trace]
    np.testing.assert_array_equal(got.event_frame.to_numpy(), inside.event_frame_trace.to_numpy() - start)
    assert (window.beats.window_start_frame == start).all()
    assert window.rhythm.window_start_frame.iloc[0] == start
    assert window.rhythm.pulse_count_in_window.iloc[0] == int(np.sum(pulses * DT / DT >= start * DT))


def test_without_pulses_recovery_is_not_applied_and_results_match_disabled_recovery():
    trace, _ = paced()
    on = measure_trace(trace, DT, "calcium")
    off = measure_trace(trace, DT, "calcium", config={"paced_event_recovery": {"enabled": False}})
    assert on.recovery.empty and off.recovery.empty
    pd.testing.assert_frame_equal(on.beat_metrics, off.beat_metrics)
    assert on.config_hash != off.config_hash


def test_exclusion_is_attached_to_the_event_frame_and_keeps_every_row():
    trace, pulses = paced()
    first = measure_trace(trace, DT, "voltage", pulses_ms=pulses)
    frame = int(first.events.event_frame_trace.iloc[5])
    result = measure_trace(trace, DT, "voltage", pulses_ms=pulses, excluded_beats={frame: "reviewer_rejected"})
    index = int(result.events.loc[result.events.event_frame_trace == frame, "event_index"].iloc[0])
    rows = result.beat_metrics[result.beat_metrics.beat_index == index]
    assert len(rows) == result.beat_metrics.metric_name.nunique()
    assert rows.metric_value.isna().all()
    assert set(rows.measurement_status) == {"not_measured"}
    assert set(rows.measurement_reason) == {"reviewer_rejected"}
    with pytest.raises(ValueError):
        measure_trace(trace, DT, "voltage", pulses_ms=pulses, excluded_beats={frame + 3: "not_an_event"})


def test_rhythm_override_keeps_the_automatic_class():
    trace, pulses = paced()
    result = measure_trace(trace, DT, "voltage", pulses_ms=pulses, rhythm_override="small_alternans")
    row = result.rhythm.iloc[0]
    assert row.rhythm_class == "small_alternans"
    assert row.automatic_rhythm_class == "uniform"
    assert row.rhythm_class_source == "override"
    assert result.metric_quality.rhythm_class.iloc[0] == "small_alternans"


def test_calcium_small_alternant_beats_are_refined_on_voltage_reference_times():
    voltage_trace, pulses = paced(seed=1)
    calcium_trace, _ = paced(amplitudes=(1.0, 0.05), latency_ms=40.0, tau_ms=200.0, seed=2, noise=0.01)
    voltage = measure_trace(voltage_trace, DT, "voltage", pulses_ms=pulses)
    assert voltage.reference.paced_1_to_1
    alone = measure_trace(calcium_trace, DT, "calcium", pulses_ms=pulses,
                          config={"paced_event_recovery": {"enabled": False}})
    refined = measure_trace(calcium_trace, DT, "calcium", pulses_ms=pulses, reference_events=voltage.reference,
                            config={"paced_event_recovery": {"enabled": False}})
    assert len(alone.events) < 0.8 * len(voltage.events)  # independent detection misses the small beats
    assert set(refined.events.event_source) == {"reference_peak_refinement"}
    assert len(refined.events) == len(voltage.events)
    assert refined.rhythm.event_source.iloc[0] == "reference_peak_refinement"
    not_paced = ReferenceEvents(times_ms=voltage.reference.times_ms, paced_1_to_1=False)
    unrefined = measure_trace(calcium_trace, DT, "calcium", pulses_ms=pulses, reference_events=not_paced,
                              config={"paced_event_recovery": {"enabled": False}})
    assert set(unrefined.events.event_source) == {"independent_detection"}


def test_config_kind_mismatch_is_rejected():
    trace, _ = paced(n_beats=5)
    with pytest.raises(ValueError):
        measure_trace(trace, DT, "voltage", config=load_config("calcium"))


def test_flat_trace_without_beats_measures():
    """A trace with no beat (flat) used to raise KeyError 'metric_name' (empty per-trace metric table)."""

    result = measure_trace(np.full(1000, 1000.0), DT, "voltage")
    assert len(result.beats) == 0
    quality = result.metric_quality if isinstance(result.metric_quality, dict) else result.metric_quality.iloc[0]
    assert quality["primary_duration_total_count"] == 0 and quality["tau_r2_measured_count"] == 0
