"""Own-peak window edge (``peak_window_edge_rule``): a double-topped beat at a coarse frame period."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from transientkit.analysis import PEAK_WINDOW_EDGE_RULES, apd_table
from transientkit.config import load_config
from transientkit.measurements import TraceMeasurementConfig

DT = 36.32  # ms per frame: pre_event = round(100 / 36.32) = 3 frames
TAU_MS = 250.0


def train(double_top: int | None = 2, small: int | None = None, n_beats: int = 5,
          cycle_frames: int = 28) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Upward transients: trough 0 at t0 - 3, rise 0.3 / 0.7, top 1 at t0, exponential decay.

    Beat ``double_top`` (0-based) has a second, equal top 3 frames later (dip 0.9 / 0.92 between) and its
    event sits on that second top, so ``event - pre_event`` is the first top. Every other event sits on its
    beat's only top. Beat ``small`` is scaled to an amplitude of 0.005. Returns trace, events, first tops.
    """
    n = 8 + n_beats * cycle_frames + 10
    signal = np.zeros(n)
    events, tops = [], []
    for k in range(n_beats):
        top = 8 + k * cycle_frames
        scale = 0.005 if k == small else 1.0
        tail = np.exp(-np.arange(n - top) * DT / TAU_MS)
        if k == double_top:
            shape = np.array([1.0, 0.9, 0.92, 1.0])
            signal[top:top + 4] = shape * scale
            signal[top + 4:] = tail[1:n - top - 3] * scale
            events.append(top + 3)
        else:
            signal[top:] = tail * scale
            events.append(top)
        signal[top - 3:top] = np.array([0.0, 0.3, 0.7]) * scale
        tops.append(top)
    return signal, np.array(events), tops


def table(signal: np.ndarray, events: np.ndarray, rule: str, **options) -> pd.DataFrame:
    return apd_table({"GLOBAL": signal}, events, DT, peak_window_edge_rule=rule, **options)


def test_legacy_rejects_double_topped_beat_as_low_amplitude():
    signal, events, tops = train()
    legacy = table(signal, events, "legacy")
    assert legacy.quality.iloc[2] == "low_amplitude"
    assert legacy.amplitude.iloc[2] == pytest.approx(1.0)  # the amplitude is normal: the window edge rejects it
    assert (legacy.quality.iloc[[1, 3]] == "ok").all()


@pytest.mark.parametrize("rule", ["trough_start", "trough_start_relabel", "edge_retry", "edge_retry_highest"])
def test_window_rules_measure_double_topped_beat(rule):
    signal, events, tops = train()
    fixed = table(signal, events, rule)
    row = fixed.iloc[2]
    # Measured, not rejected. The 10 % dip between the tops closes the repolarisation search (its first
    # turning point), so the beat may read incomplete_repolarization; that is the existing rule, unchanged.
    assert row.quality in {"ok", "incomplete_repolarization"}
    assert np.isfinite(row.activation_time_ms) and np.isfinite(row.onset_time_ms)
    assert row.peak_time_ms == pytest.approx(tops[2] * DT)  # the first of the two equal tops
    assert row.trough_time_ms == pytest.approx((tops[2] - 3) * DT)
    assert row.amplitude == pytest.approx(1.0)


def test_edge_retry_changes_only_the_edge_beat():
    signal, events, _ = train()
    legacy, retry = table(signal, events, "legacy"), table(signal, events, "edge_retry")
    others = [0, 1, 3, 4]
    # The previous beat's amplitude_2_onset is measured to this beat's onset, which now exists.
    assert np.isnan(legacy.amplitude_2_onset.iloc[1]) and np.isfinite(retry.amplitude_2_onset.iloc[1])
    pd.testing.assert_frame_equal(legacy.iloc[others].drop(columns="amplitude_2_onset").reset_index(drop=True),
                                  retry.iloc[others].drop(columns="amplitude_2_onset").reset_index(drop=True))
    pd.testing.assert_series_equal(legacy.amplitude_2_onset.iloc[[0, 3, 4]].reset_index(drop=True),
                                   retry.amplitude_2_onset.iloc[[0, 3, 4]].reset_index(drop=True))


def test_relabel_reports_unresolved_peak_without_measuring():
    signal, events, _ = train()
    relabel = table(signal, events, "relabel")
    legacy = table(signal, events, "legacy")
    assert relabel.quality.iloc[2] == "unresolved_peak"
    assert np.isnan(relabel.apd50_ms.iloc[2])
    pd.testing.assert_frame_equal(relabel.drop(columns="quality"), legacy.drop(columns="quality"))


@pytest.mark.parametrize("rule", PEAK_WINDOW_EDGE_RULES)
def test_small_amplitude_stays_low_amplitude(rule):
    signal, events, _ = train(double_top=None, small=2)
    assert table(signal, events, rule).quality.iloc[2] == "low_amplitude"


def test_no_edge_case_every_window_rule_but_trough_start_is_legacy():
    signal, events, _ = train(double_top=None)
    legacy = table(signal, events, "legacy")
    for rule in ("relabel", "edge_retry", "edge_retry_highest"):
        pd.testing.assert_frame_equal(legacy, table(signal, events, rule))


def test_rule_parameter_default_validation_and_config():
    signal, events, _ = train()
    with pytest.raises(ValueError):
        table(signal, events, "nearest")
    assert TraceMeasurementConfig().peak_window_edge_rule == "edge_retry_highest"
    assert load_config("calcium").measurement.peak_window_edge_rule == "edge_retry_highest"
    override = load_config("calcium", {"landmarks_and_duration": {"peak_window_edge_rule": "legacy"}})
    assert override.measurement.peak_window_edge_rule == "legacy"
    assert override.config_hash != load_config("calcium").config_hash


def test_edge_retry_highest_refuses_an_early_bump():
    """A small bump sits on ``event - pre_event``; the beat's real top comes 7 frames later."""
    signal, events, tops = train(double_top=None)
    e = tops[2]
    shape = [0.0, 0.35, 0.1, 0.25, 0.1, 0.2, 0.3, 0.7, 1.0]  # frames e-4 .. e+4
    signal[e - 4:e + 5] = shape
    stop = tops[3] - 3
    signal[e + 5:stop] = np.exp(-np.arange(1, stop - e - 4) * DT / TAU_MS)
    legacy = table(signal, events, "legacy", trough_polarity="upward")
    assert legacy.quality.iloc[2] == "low_amplitude"  # the bump is on the window start
    plain, highest = table(signal, events, "edge_retry", trough_polarity="upward"), table(signal, events, "edge_retry_highest", trough_polarity="upward")
    assert plain.peak_time_ms.iloc[2] == pytest.approx((e - 3) * DT)  # the plain retry latches onto the bump
    assert highest.quality.iloc[2] == "unresolved_peak"
