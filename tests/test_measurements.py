import json

import numpy as np
import pytest

from transientkit.config import default_parameters, load_config, resolve_parameters
from transientkit.measurements import TraceMeasurementConfig, measure_beats


def _trace(amplitudes):
    spacing = 200
    events = np.arange(100, 100 + spacing * len(amplitudes), spacing)
    signal = np.zeros(events[-1] + 180, dtype=float)
    for event, amplitude in zip(events, amplitudes):
        signal[event - 10:event + 1] = np.linspace(0, amplitude, 11)
        signal[event + 1:event + 101] = np.linspace(amplitude, 0, 100)
    return signal, events


def _measure(kind, amplitudes):
    signal, events = _trace(amplitudes)
    return measure_beats(signal, 1.0, kind, confirmed_frequency_hz=5.0, event_frames=events)


def test_voltage_emits_apd_and_kind() -> None:
    result = _measure("voltage", [1.0] * 6)
    assert len(result.beats) == 6
    assert set(result.beats["kind"]) == {"voltage"}
    assert "APD75" in set(result.beat_metrics["metric_name"])
    assert "CTD75" not in set(result.beat_metrics["metric_name"])
    assert result.rhythm_window["rhythm_group"] == "uniform"
    assert set(result.beats["beat_stratum"]) == {"all"}


def test_calcium_names_duration_as_ctd() -> None:
    result = _measure("calcium", [1.0] * 6)
    assert "CTD75" in set(result.beat_metrics["metric_name"])
    assert "APD75" not in set(result.beat_metrics["metric_name"])


def test_unknown_kind_is_rejected() -> None:
    with pytest.raises(ValueError):
        _measure("membrane", [1.0] * 6)


def test_preserves_legacy_and_explicit_ror_metrics() -> None:
    result = _measure("voltage", [1.0] * 6)
    names = set(result.beat_metrics["metric_name"])
    assert {
        "tau", "tau_r2", "tau_n_points", "amplitude_1", "amplitude_2",
        "amplitude_1_onset", "amplitude_2_onset", "repolarization_at_next_beat_pct",
        "rise_time", "triangulation_90_50", "inverse_tau",
        "max_rate_of_rise_raw", "max_rate_of_relaxation_raw",
        "max_rate_of_rise_normalized", "max_rate_of_relaxation_normalized",
    } <= names
    assert {"activation_time_ms", "onset_time_ms", "peak_time_ms", "trough_time_ms"} <= set(result.beats)


def test_alternant_trace_keeps_large_and_small_beats_separate() -> None:
    result = _measure("voltage", [1.0, 0.35, 1.0, 0.35, 1.0, 0.35])
    assert result.rhythm_window["rhythm_group"] == "alternant"
    assert set(result.beats["beat_stratum"]) == {"large", "small"}
    counts = result.beats.groupby("beat_stratum").size().to_dict()
    assert counts == {"large": 3, "small": 3}


def test_event_override_is_explicitly_marked_as_validation_input() -> None:
    result = _measure("voltage", [1.0] * 6)
    assert set(result.beats["event_source"]) == {"provided_for_validation"}


def test_any_parameter_change_changes_the_config_hash() -> None:
    default = load_config("voltage")
    changed = load_config("voltage", {"alternans": {"small_threshold": 0.20}})
    assert default.config_hash != changed.config_hash
    assert changed.measurement.small_alternans_threshold == 0.20


def test_packaged_defaults_match_the_engine_defaults() -> None:
    # The packaged unpaced amplitude fraction (0.6) is set in the
    # configuration only; the engine's own default leaves the rule off.
    assert load_config("voltage").measurement == TraceMeasurementConfig(unpaced_min_relative_amplitude=0.6)
    assert load_config("calcium").measurement == TraceMeasurementConfig(spike_trough_median_ms=None,
                                                                        unpaced_min_relative_amplitude=0.6)
    assert load_config("voltage").duration_prefix == "APD"
    assert load_config("calcium").duration_prefix == "CTD"


def test_overrides_by_json_path_and_unknown_keys(tmp_path) -> None:
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps({"kinds": {"calcium": {"duration_prefix": "CaTD"}}}), encoding="utf-8")
    assert load_config("calcium", path).duration_prefix == "CaTD"
    assert load_config("voltage", path).duration_prefix == "APD"
    with pytest.raises(KeyError):
        resolve_parameters("voltage", {"alternans": {"small_treshold": 0.2}})
    with pytest.raises(KeyError):
        resolve_parameters("voltage", {"kinds": {"membrane": {}}})


def test_paced_recovery_snr_threshold_is_an_explicit_default() -> None:
    assert default_parameters()["paced_event_recovery"]["min_snr"] == 6.0
    assert load_config("voltage").paced_recovery["min_snr"] == 6.0
    assert load_config("voltage", {"paced_event_recovery": {"enabled": False}}).paced_recovery is None
