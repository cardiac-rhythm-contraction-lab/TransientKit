"""The relative-amplitude rule for beats in traces without stimulus pulses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from transientkit import load_config, measure_trace
from transientkit.measurements import LOW_RELATIVE_AMPLITUDE, low_relative_amplitude_beats
from transientkit.report import plain_beat_reason

DT = 5.0
SMALL = 6  # 0-based index of the small beat


def trace_with_small_beat(n_beats=14, cycle_ms=900.0, small=0.4, noise=0.005, seed=1):
    lead = 300.0
    n = int(round((lead + (n_beats + 1) * cycle_ms) / DT))
    t = np.arange(n) * DT
    pulses = lead + np.arange(n_beats) * cycle_ms
    signal = np.zeros(n)
    for k, pulse in enumerate(pulses):
        rel = t - (pulse + 20.0)
        shape = np.where(rel >= 0, np.clip(rel / 15.0, 0, 1) * np.exp(-np.clip(rel - 15.0, 0, None) / 90.0), 0.0)
        signal += (small if k == SMALL else 1.0) * shape
    signal += np.random.default_rng(seed).normal(0, noise, n)
    return 1000.0 + 100.0 * signal, pulses


def rule(f):
    return {"beat_acceptance": {"unpaced_min_relative_amplitude": f}}


def small_beat_row(result, pulses):
    target = (pulses[SMALL] + 20.0) / DT
    beats = result.beats
    return beats.iloc[int(np.argmin(np.abs(beats.event_frame.to_numpy() - target)))]


def test_low_event_without_pulses_is_kept_but_not_accepted_with_its_reason():
    trace, pulses = trace_with_small_beat()
    off = measure_trace(trace, DT, "voltage", config=rule(None))
    on = measure_trace(trace, DT, "voltage", config=rule(0.5))
    assert len(on.events) == len(off.events) == len(on.beats) == len(off.beats) == len(pulses)
    small = small_beat_row(on, pulses)
    assert small.quality == LOW_RELATIVE_AMPLITUDE
    assert small_beat_row(off, pulses).quality != LOW_RELATIVE_AMPLITUDE
    assert (on.beats.quality == LOW_RELATIVE_AMPLITUDE).sum() == 1
    metrics = on.beat_metrics[on.beat_metrics.beat_index == small.beat_index]
    assert set(metrics.measurement_status) == {"not_measured"}
    assert set(metrics.measurement_reason) == {LOW_RELATIVE_AMPLITUDE}
    assert metrics.metric_value.isna().all()
    # The other beats are untouched.
    others_on = on.beat_metrics[on.beat_metrics.beat_index != small.beat_index].reset_index(drop=True)
    others_off = off.beat_metrics[off.beat_metrics.beat_index != small.beat_index].reset_index(drop=True)
    pd.testing.assert_frame_equal(others_on, others_off)


def test_the_rule_never_applies_with_pulses():
    trace, pulses = trace_with_small_beat()
    off = measure_trace(trace, DT, "voltage", pulses_ms=pulses, config=rule(None))
    on = measure_trace(trace, DT, "voltage", pulses_ms=pulses, config=rule(0.9))
    assert not (on.beats.quality == LOW_RELATIVE_AMPLITUDE).any()
    pd.testing.assert_frame_equal(on.beats, off.beats)
    pd.testing.assert_frame_equal(on.beat_metrics, off.beat_metrics)


def test_fraction_comes_from_the_configuration_and_can_be_overridden(tmp_path):
    assert load_config("voltage").measurement.unpaced_min_relative_amplitude == 0.6
    assert load_config("calcium").measurement.unpaced_min_relative_amplitude == 0.6
    per_kind = {"kinds": {"calcium": {"beat_acceptance": {"unpaced_min_relative_amplitude": 0.2}}}}
    assert load_config("calcium", per_kind).measurement.unpaced_min_relative_amplitude == 0.2
    assert load_config("voltage", per_kind).measurement.unpaced_min_relative_amplitude == 0.6
    assert load_config("voltage", rule(None)).measurement.unpaced_min_relative_amplitude is None
    path = tmp_path / "overrides.json"
    path.write_text('{"beat_acceptance": {"unpaced_min_relative_amplitude": 0.1}}', encoding="utf-8")
    trace, pulses = trace_with_small_beat()
    # 0.4 of the others: rejected by the packaged default, accepted at 0.1 (JSON override).
    assert small_beat_row(measure_trace(trace, DT, "voltage"), pulses).quality == LOW_RELATIVE_AMPLITUDE
    assert small_beat_row(measure_trace(trace, DT, "voltage", config=path), pulses).quality != LOW_RELATIVE_AMPLITUDE
    with pytest.raises(ValueError):
        load_config("voltage", rule(1.5))
    with pytest.raises(KeyError):
        load_config("voltage", {"beat_acceptance": {"unpaced_min_relative_amplitud": 0.5}})


def test_user_exclusion_takes_precedence_and_is_not_a_reference():
    trace, pulses = trace_with_small_beat()
    first = measure_trace(trace, DT, "voltage", config=rule(0.5))
    frame = int(small_beat_row(first, pulses).event_frame)
    result = measure_trace(trace, DT, "voltage", config=rule(0.5), excluded_beats={frame: "reviewer_rejected"})
    assert small_beat_row(result, pulses).quality == "reviewer_rejected"
    assert not (result.beats.quality == LOW_RELATIVE_AMPLITUDE).any()


def test_leave_one_out_median_needs_two_other_beats():
    assert low_relative_amplitude_beats({1: 1.0, 2: 1.0, 3: 0.2}, 0.5) == {3: pytest.approx(0.2)}
    assert low_relative_amplitude_beats({1: 1.0, 2: 0.2}, 0.5) == {}
    assert low_relative_amplitude_beats({1: 1.0, 2: 1.0, 3: 0.2}, None) == {}
    assert low_relative_amplitude_beats({1: -1.0, 2: -1.1, 3: -0.1, 4: np.nan}, 0.5) == {3: pytest.approx(0.1 / 1.05)}


def test_plain_reason_names_the_fraction():
    text = plain_beat_reason(LOW_RELATIVE_AMPLITUDE, {"beat_acceptance": {"unpaced_min_relative_amplitude": 0.6}})
    assert "60%" in text and "without stimulus pulses" in text


def test_single_video_report_shows_the_excluded_beat_in_plain_words(tmp_path):
    from transientkit import analyze_video

    trace, pulses = trace_with_small_beat()
    np.save(tmp_path / "rec.npy", np.round(trace).astype(np.uint16)[:, None, None].repeat(4, 1).repeat(4, 2))
    result = analyze_video(tmp_path / "rec.npy", channels={"rec": "voltage"}, dt_ms=DT, roi="full_frame",
                           pulses=None, out_dir=tmp_path / "out")
    beats = pd.read_csv(result.out_dir / "beats.csv")
    assert (beats.quality == LOW_RELATIVE_AMPLITUDE).sum() == 1
    page = result.report.read_text(encoding="utf-8")
    assert "amplitude below the set fraction (60% by default) of the median of the trace" in page
    assert "without stimulus pulses" in page
