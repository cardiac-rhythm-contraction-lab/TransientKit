"""Peak promotion from the upstroke (M1) and the rise10 onset (M2) on synthetic beats."""

import numpy as np
import pandas as pd
import pytest

from transientkit.analysis import _promote_upstroke_peak, apd_table
from transientkit.config import load_config
from transientkit.measurements import TraceMeasurementConfig, measure_beats

DT = 3.6
CYCLE_MS = 1000.0


def _beat(t_ms: np.ndarray, notch: float, dip: float, polarity: float = 1.0) -> np.ndarray:
    """One beat starting at t=0: a first rise to ``notch``, a dip to ``dip``, then the
    principal rise to 1.0 at 120 ms and an exponential recovery."""
    y = np.zeros_like(t_ms)
    up1 = (t_ms >= 0) & (t_ms < 30)
    y[up1] = notch * t_ms[up1] / 30
    fall = (t_ms >= 30) & (t_ms < 60)
    y[fall] = notch + (dip - notch) * (t_ms[fall] - 30) / 30
    up2 = (t_ms >= 60) & (t_ms < 120)
    y[up2] = dip + (1.0 - dip) * (t_ms[up2] - 60) / 60
    decay = t_ms >= 120
    y[decay] = np.exp(-(t_ms[decay] - 120) / 120)
    return polarity * y


def _train(notch: float, dip: float, polarity: float = 1.0, beats: int = 4):
    n = int(beats * CYCLE_MS / DT) + 50
    t = np.arange(n) * DT
    signal = np.zeros(n)
    starts = [200.0 + k * CYCLE_MS for k in range(beats)]
    for start in starts:
        local = t - start
        piece = _beat(local, notch, dip, polarity)
        piece[local < 0] = 0
        signal += np.where(local < CYCLE_MS - 200, piece, 0)
    events = np.array([int(round((s + 40) / DT)) for s in starts])
    return signal, events


def _table(signal, events, fraction):
    return apd_table({"GLOBAL": signal}, events, DT, principal_low_fraction=.15, peak_promotion_fraction=fraction)


def test_notch_on_upstroke_is_promoted_to_the_true_maximum():
    # Positive polarity only: the rule works on |signal - trough|, so the sign enters
    # through the trough finder, which this test does not exercise.
    signal, events = _train(notch=.55, dip=.45)
    legacy = _table(signal, events, None)
    promoted = _table(signal, events, .05)
    inner = slice(1, len(events) - 1)
    # Without promotion the first prominent peak is the notch on the rise.
    assert (legacy.peak_rule.iloc[inner] == "first_prominent_peak").all()
    for row, start in zip(promoted.iloc[inner].itertuples(), [1200.0, 2200.0]):
        assert row.peak_rule == "promoted_from_upstroke"
        assert row.peak_time_ms == pytest.approx(start + 120, abs=DT)
        assert row.peak_promotion_ms == pytest.approx(90, abs=2 * DT)
        assert abs(row.amplitude) == pytest.approx(1.0, abs=.02)
    for old, new in zip(legacy.iloc[inner].itertuples(), promoted.iloc[inner].itertuples()):
        assert old.peak_time_ms == pytest.approx(new.peak_time_ms - new.peak_promotion_ms)
        # On the notch the recovery window closes at the dip: no duration at all.
        assert old.quality == "incomplete_repolarization" and np.isnan(old.apd75_ms)
        assert new.quality == "ok" and np.isfinite(new.apd75_ms)
    assert legacy.peak_promotion_ms.isna().all()


def test_promotion_is_refused_when_the_signal_recovers_between_the_peaks():
    # The dip falls to 0.10 < 0.15 of the maximum: two deflections, not a notch.
    signal, events = _train(notch=.55, dip=.10)
    legacy = _table(signal, events, None)
    candidate = _table(signal, events, .05)
    assert "promoted_from_upstroke" not in set(candidate.peak_rule)
    pd.testing.assert_frame_equal(legacy, candidate)


def test_promotion_is_refused_when_the_maximum_is_within_delta():
    window = np.array([0, .3, .6, .97, .96, .965, 1.0, .8, .4, .1])
    # 1.0 - 0.97 = 0.03 <= 0.05: keep the first peak; at delta 2 % it is promoted.
    assert _promote_upstroke_peak(window, 3, .05, .15) == (3, "first_prominent_peak")
    assert _promote_upstroke_peak(window, 3, .02, .15) == (6, "promoted_from_upstroke")
    # The window between p and M must stay strictly above low_fraction * w(M).
    dipped = np.array([0, .5, .15, 1.0, .5])
    assert _promote_upstroke_peak(dipped, 1, .05, .15)[0] == 1
    assert _promote_upstroke_peak(dipped, 1, .05, .10)[0] == 3
    # Already at the maximum, or NaN samples before the maximum: unchanged / NaN never wins.
    assert _promote_upstroke_peak(np.array([0, 1.0, .5, .2]), 1, .05, .15)[0] == 1
    assert _promote_upstroke_peak(np.array([0, .5, np.nan, 1.0]), 1, .05, .15)[0] == 1


def test_promotion_off_equals_legacy_table():
    signal, events = _train(notch=.55, dip=.45)
    default = apd_table({"GLOBAL": signal}, events, DT, principal_low_fraction=.15)
    off = _table(signal, events, None)
    pd.testing.assert_frame_equal(default, off, check_exact=True)
    assert TraceMeasurementConfig().peak_promotion_fraction == .05
    assert load_config("voltage", {"landmarks_and_duration": {"peak_promotion_fraction": None}}).config_hash         != load_config("voltage").config_hash


def test_beats_table_carries_peak_rule_and_metrics_use_the_promoted_peak():
    signal, events = _train(notch=.55, dip=.45)
    kwargs = dict(signal=signal, dt_ms=DT, kind="calcium", confirmed_frequency_hz=1.0, event_frames=events)
    off = measure_beats(**kwargs, config=TraceMeasurementConfig(peak_promotion_fraction=None))
    on = measure_beats(**kwargs, config=TraceMeasurementConfig())
    assert set(on.beats.peak_rule.iloc[1:3]) == {"promoted_from_upstroke"}
    assert set(off.beats.peak_rule.iloc[1:3]) == {"first_prominent_peak"}
    assert on.beats.peak_promotion_ms.iloc[1:3].notna().all()
    raw_off = off.beat_metrics[off.beat_metrics.metric_name.eq("raw_amplitude")].metric_value.to_numpy()
    raw_on = on.beat_metrics[on.beat_metrics.metric_name.eq("raw_amplitude")].metric_value.to_numpy()
    np.testing.assert_array_equal(raw_off, raw_on)
    ctd_off = off.beat_metrics[off.beat_metrics.metric_name.eq("CTD75")].metric_value.to_numpy()[1:3]
    ctd_on = on.beat_metrics[on.beat_metrics.metric_name.eq("CTD75")].metric_value.to_numpy()[1:3]
    assert np.isnan(ctd_off).all() and np.isfinite(ctd_on).all()


def test_packaged_defaults_switch_promotion_on():
    assert load_config("calcium").measurement.peak_promotion_fraction == pytest.approx(.05)


# --- M2: rise10 duration onset -------------------------------------------------

from transientkit.analysis import _rise_fraction_time  # noqa: E402


def test_rise_fraction_time_interpolates_the_last_crossing_before_the_peak():
    ramp = np.array([0, 0, .2, .4, .6, .8, 1.0])
    assert _rise_fraction_time(ramp, 0, 6, 0.0, 1.0, .10, 2.0) == pytest.approx(3.0)
    assert _rise_fraction_time(-ramp, 0, 6, 0.0, -1.0, .10, 2.0) == pytest.approx(3.0)
    # Crosses 10 % twice: the crossing nearest the peak is taken.
    twice = np.array([0, .3, .05, .05, .55, 1.0])
    assert _rise_fraction_time(twice, 0, 5, 0.0, 1.0, .10, 1.0) == pytest.approx(3 + .05 / .5)
    # Sub-frame onset at a coarser frame period lands at the same time.
    assert _rise_fraction_time(np.array([0, .25, .5, .75, 1.0]), 0, 4, 0.0, 1.0, .10, 4.0) == pytest.approx(1.6)
    assert np.isnan(_rise_fraction_time(np.array([0, np.nan, 1.0]), 0, 2, 0.0, 1.0, .10, 1.0))


def test_rise10_moves_only_the_onset_and_keeps_crossings_and_other_landmarks():
    signal, events = _train(notch=.55, dip=.45)
    kwargs = dict(principal_low_fraction=.15, peak_promotion_fraction=.05)
    curvature = apd_table({"GLOBAL": signal}, events, DT, **kwargs)
    rise = apd_table({"GLOBAL": signal}, events, DT, onset_rule="rise_fraction", onset_rise_fraction=.10, **kwargs)
    np.testing.assert_array_equal(curvature.onset_time_ms, curvature.onset_curvature_time_ms)
    np.testing.assert_array_equal(rise.onset_curvature_time_ms, curvature.onset_time_ms)
    unchanged = ["activation_time_ms", "onset_tangent_time_ms", "peak_time_ms", "trough_time_ms", "amplitude",
                 "amplitude_1_onset", "amplitude_2_onset", "di_ms", "tau_ms", "quality", "peak_rule",
                 *(f"relaxed_time{level}_ms" for level in (25, 50, 75, 90))]
    pd.testing.assert_frame_equal(curvature[unchanged], rise[unchanged], check_exact=True)
    for level in (25, 50, 75, 90):
        np.testing.assert_allclose(rise[f"apd{level}_ms"] + rise.onset_time_ms,
                                   curvature[f"apd{level}_ms"] + curvature.onset_time_ms, rtol=0, atol=1e-9)
        np.testing.assert_allclose(rise[f"apd{level}_ms"] - rise[f"relaxed_time{level}_ms"],
                                   rise.peak_time_ms - rise.onset_time_ms, rtol=0, atol=1e-9)
    # The synthetic first rise reaches 10 % of the 1.0 maximum 5.45 ms after the beat starts.
    for row, start in zip(rise.itertuples(), [200.0 + k * CYCLE_MS for k in range(len(events))]):
        assert row.onset_time_ms == pytest.approx(start + 0.10 / .55 * 30, abs=.5)


def test_rise10_reduces_the_frame_period_bias_of_the_duration():
    # One smooth beat sampled at 3.6 ms and at 5 x 3.6 ms with several sampling phases. The
    # curvature onset is quantised to the coarse frame (APD75 +20 ms on average here);
    # rise10 is interpolated and stays within a few ms.
    def smooth(t):
        y = np.zeros_like(t)
        for k in range(3):
            local = t - (300 + k * 1200)
            rise = 1 / (1 + np.exp(-(local - 30) / 6))
            y += np.where(local > -200, rise * np.exp(-np.clip(local - 60, 0, None) / 150), 0)
        return y

    def apd75(dt, rule, phase):
        t = np.arange(0, 4000, dt) + phase
        events = np.array([int(round((340 + k * 1200 - phase) / dt)) for k in range(3)])
        return apd_table({"GLOBAL": smooth(t)}, events, dt, principal_low_fraction=.15, onset_rule=rule).apd75_ms.iloc[1]

    phases = [0.0, 1.2, 2.4, 5.0, 7.3]
    bias = {rule: np.mean([apd75(5 * DT, rule, ph) - apd75(DT, rule, ph) for ph in phases])
            for rule in ("curvature", "rise_fraction")}
    assert bias["curvature"] > 10
    assert abs(bias["rise_fraction"]) < 8
    assert abs(bias["rise_fraction"]) < bias["curvature"] / 2


def test_unresolved_onset_and_invalid_rule():
    signal, events = _train(notch=.55, dip=.45)
    with pytest.raises(ValueError):
        apd_table({"GLOBAL": signal}, events, DT, onset_rule="rise50")
    with pytest.raises(ValueError):
        apd_table({"GLOBAL": signal}, events, DT, onset_rule="rise_fraction", onset_rise_fraction=1.0)
    gap = signal.copy()
    peak_frame = int(round(1320.0 / DT))
    gap[int(round(1200 / DT)): peak_frame - 2] = np.nan  # no bracketing pair before the peak
    table = apd_table({"GLOBAL": gap}, events, DT, principal_low_fraction=.15, onset_rule="rise_fraction")
    row = table.iloc[1]
    assert row.quality == "unresolved_onset"
    assert np.isnan(row.onset_time_ms) and np.isnan(row.apd75_ms) and np.isfinite(row.relaxed_time75_ms)


def test_packaged_defaults_switch_rise10_on():
    loaded = load_config("voltage").measurement
    assert (loaded.onset_rule, loaded.onset_rise_fraction) == ("rise_fraction", pytest.approx(.10))


# Edge guard: never promote to the window's last sample.

def test_promotion_to_the_window_last_sample_is_refused():
    # The maximum after p is the window's last sample: still rising at the edge, not a resolved maximum.
    rising = np.array([0, .3, .6, .55, .7, .9, 1.0])
    assert _promote_upstroke_peak(rising, 2, .05, .15) == (2, "promotion_refused_at_edge")
    # The same window with one more, lower sample is promoted as before.
    closed = np.append(rising, .8)
    assert _promote_upstroke_peak(closed, 2, .05, .15) == (6, "promoted_from_upstroke")


def test_window_ending_on_the_upstroke_keeps_the_first_peak_and_every_beat():
    # post_event_ms = 80 closes each own-peak window exactly at the true maximum (event + 80 ms).
    signal, events = _train(notch=.55, dip=.45)
    kwargs = dict(principal_low_fraction=.15, post_event_ms=80.0)
    legacy = apd_table({"GLOBAL": signal}, events, DT, **kwargs)
    guarded = apd_table({"GLOBAL": signal}, events, DT, peak_promotion_fraction=.05, **kwargs)
    assert len(guarded) == len(events)
    assert (guarded.peak_rule == "promotion_refused_at_edge").all()
    assert guarded.peak_promotion_ms.isna().all()
    pd.testing.assert_series_equal(guarded.peak_time_ms, legacy.peak_time_ms)
    pd.testing.assert_series_equal(guarded.quality, legacy.quality)


# 59 samples (rounded to 1e-3) of a voltage trace sampled at 19 ms that made the unguarded
# rule promote beat 2 to its window's last sample; the next beat's activation window was then empty
# and apd_table raised "attempt to get argmax of an empty sequence".
EDGE_CRASH_SEGMENT = np.array([
    0.117, 0.072, 0.089, 0.056, 0.005, -0.382, 0.262, 0.226, 0.289, 0.217, 0.127, 0.162, 0.046, 0.11,
    0.046, 0.099, 0.133, 0.061, -0.072, 0.162, 0.136, 0.047, 0.073, 0.185, 0.043, 0.03, -0.009, 0.13,
    0.145, 0.066, 0.086, -0.447, 0.457, 0.259, 0.297, 0.114, 0.253, 0.091, 0.165, 0.104, 0.079, -0.002,
    0.115, 0.032, 0.007, -0.017, 0.131, 0.071, 0.152, -0.041, -0.095, 0.07, 0.055, 0.099, 0.237, 0.003,
    -0.016, -0.359, -0.033,
])


def test_edge_maximum_no_longer_breaks_the_next_beat():
    kwargs = dict(signal=EDGE_CRASH_SEGMENT, dt_ms=19.0, kind="voltage", confirmed_frequency_hz=4.0,
                  event_frames=np.array([8, 23, 34]))
    # Peak rules in isolation: the trough rules are held off on both sides.
    trough_rules_off = dict(trough_polarity="local_slope", spike_trough_median_ms=None, crossing_stops_at_next_trough=False)
    on = measure_beats(**kwargs, config=TraceMeasurementConfig(**trough_rules_off)).beats
    off = measure_beats(**kwargs, config=TraceMeasurementConfig(peak_promotion_fraction=None, **trough_rules_off)).beats
    assert len(on) == 3
    assert on.peak_rule.tolist() == ["first_prominent_peak", "promotion_refused_at_edge", "first_prominent_peak"]
    # The refused beat keeps its first peak, and the next beat is still measured with the same landmarks.
    pd.testing.assert_series_equal(on.peak_time_ms, off.peak_time_ms)
    assert on.quality.iloc[2] == "ok" and on.quality.iloc[2] == off.quality.iloc[2]
    assert on.activation_time_ms.iloc[2] == off.activation_time_ms.iloc[2]
