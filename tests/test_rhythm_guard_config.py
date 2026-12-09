"""The alternation-consistency guard is configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transientkit.analysis import ALTERNATION_CONSISTENCY_MIN, classify_alternans, detect_events  # noqa: E402
from transientkit.config import default_parameters, load_config  # noqa: E402
from test_alternans_classification import _paced_train  # noqa: E402


def _alternating():
    dt_ms, period_ms = 9.346, 250.0
    signal, pulses = _paced_train(40, period_ms, dt_ms, latency_ms=160.0, amplitudes=[1.0, 0.55])
    return signal, detect_events(signal, dt_ms, pulse_times_ms=pulses), dt_ms, pulses


def test_guard_is_read_from_config_and_default_matches_legacy_value() -> None:
    config = load_config("voltage").measurement
    assert config.alternation_consistency_min == 0.80 == ALTERNATION_CONSISTENCY_MIN
    assert default_parameters()["alternans"]["alternation_consistency_min"] == 0.8


def test_default_guard_gives_the_same_class_and_rule_values() -> None:
    signal, events, dt, pulses = _alternating()
    default = classify_alternans(signal, events, dt, pulse_times_ms=pulses)
    explicit = classify_alternans(signal, events, dt, pulse_times_ms=pulses, alternation_consistency_min=0.80)
    assert default["classification"] == explicit["classification"] != "uniform"
    assert default["rhythm_rule"] == explicit["rhythm_rule"] in {"alt_in_small_range", "alt_in_large_range"}
    # raising the guard above any possible consistency makes the same window uniform, for the guard reason
    guarded = classify_alternans(signal, events, dt, pulse_times_ms=pulses, alternation_consistency_min=1.01)
    assert guarded["classification"] == "uniform"
    assert guarded["rhythm_rule"] == "low_alternation_consistency"


def test_uniform_and_insufficient_rules() -> None:
    dt_ms, period_ms = 9.346, 1000.0
    signal, pulses = _paced_train(20, period_ms, dt_ms, latency_ms=350.0, amplitudes=[1.0, 1.0], noise=0.01, seed=1)
    events = detect_events(signal, dt_ms, pulse_times_ms=pulses)
    assert classify_alternans(signal, events, dt_ms, pulse_times_ms=pulses)["rhythm_rule"] == "alt_below_small"
    assert classify_alternans(signal, events[:2], dt_ms)["rhythm_rule"] == "insufficient_data"


def test_guard_is_a_hashed_parameter() -> None:
    changed = load_config("voltage", {"alternans": {"alternation_consistency_min": 0.7}})
    assert changed.measurement.alternation_consistency_min == 0.7
    assert changed.config_hash != load_config("voltage").config_hash
