import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transientkit.rhythm import (  # noqa: E402
    ALTERNANS, CELL_ALTERNANS, CELL_DISCORDANT, CELL_MIXED, CELL_UNIFORM, EXTRA_ACTIVITY, IRREGULAR,
    NON_INTERPRETABLE, TRANSITION, TWO_TO_ONE, UNIFORM, classify_cell, classify_trace, clopper_pearson,
    label_long_short, summarize_alternans_trace,
)


def test_technical_qc_failure_precedes_everything() -> None:
    category, reason = classify_trace("small_alternans", "stable_1_to_1_capture", False, "snr_global_min")
    assert category == NON_INTERPRETABLE
    assert reason == "qc_technical:snr_global_min"


def test_capture_only_block_lets_capture_phenotype_decide() -> None:
    assert classify_trace("alternans", "stable_2_to_1_capture", False, "stable_capture_1_to_1")[0] == TWO_TO_ONE
    assert classify_trace("uniform", "excess_optical_activity", True)[0] == EXTRA_ACTIVITY
    assert classify_trace("uniform", "intermittent_or_higher_degree_capture", True)[0] == NON_INTERPRETABLE
    assert classify_trace("uniform", "stable_1_to_1_capture", False, "stable_capture_1_to_1")[0] == NON_INTERPRETABLE


def test_manual_visual_acceptance_overrides_only_unresolved_capture() -> None:
    assert classify_trace("uniform", "unresolved_low_quality", True)[0] == NON_INTERPRETABLE
    category, reason = classify_trace("uniform", "unresolved_low_quality", True, visually_accepted=True)
    assert (category, reason) == (UNIFORM, "uniform_manual_visual_acceptance")
    assert classify_trace("uniform", "stable_2_to_1_capture", True, visually_accepted=True)[0] == TWO_TO_ONE
    assert classify_trace("uniform", "unresolved_low_quality", False, "snr_global_min", visually_accepted=True)[0] == NON_INTERPRETABLE


def test_rhythm_classes_after_capture() -> None:
    assert classify_trace("irregular", "stable_1_to_1_capture", True)[0] == IRREGULAR
    assert classify_trace("transition_alternans", "stable_1_to_1_capture", True)[0] == TRANSITION
    assert classify_trace("uniform", "stable_1_to_1_capture", True)[0] == UNIFORM
    assert classify_trace("small_alternans", "stable_1_to_1_capture", True)[0] == ALTERNANS
    assert classify_trace("insufficient_data", "stable_1_to_1_capture", True)[0] == NON_INTERPRETABLE


def test_cell_rules_are_mutually_exclusive() -> None:
    assert classify_cell([UNIFORM, UNIFORM]) == CELL_UNIFORM
    assert classify_cell([ALTERNANS]) == CELL_ALTERNANS
    assert classify_cell([UNIFORM, ALTERNANS, NON_INTERPRETABLE]) == CELL_MIXED
    assert classify_cell([UNIFORM, ALTERNANS, IRREGULAR]) == IRREGULAR
    assert classify_cell([UNIFORM, TWO_TO_ONE]) == CELL_DISCORDANT
    assert classify_cell([NON_INTERPRETABLE]) == NON_INTERPRETABLE
    assert classify_cell([]) == NON_INTERPRETABLE


def test_clopper_pearson_known_values() -> None:
    low, high = clopper_pearson(0, 5)
    assert low == 0.0 and math.isclose(high, 0.5218, abs_tol=1e-4)
    low, high = clopper_pearson(5, 5)
    assert math.isclose(low, 0.4782, abs_tol=1e-4) and high == 1.0
    assert all(math.isnan(value) for value in clopper_pearson(0, 0))


def test_phase_inversion_does_not_flip_the_rest_of_the_trace() -> None:
    # L S L S | S L S L: the phase inverts at beat 4.
    series = {0: 300, 1: 200, 2: 300, 3: 200, 4: 200, 5: 300, 6: 200, 7: 300}
    labels = label_long_short(series)
    assert [labels.get(i) for i in (0, 1, 2, 5, 6, 7)] == ["long", "short", "long", "long", "short", "long"]
    beats = {index: {"APD75": value, "APD90": value + 20} for index, value in series.items()}
    summary = summarize_alternans_trace(beats, metrics=("APD75", "APD90"), min_beats=3)
    assert summary.status == "ok"
    assert summary.metrics["APD75"]["long_ms"] == 300
    assert summary.metrics["APD75"]["short_ms"] == 200
    assert summary.metrics["APD90"]["long_minus_short_ms"] == 100
    assert summary.metrics["APD75"]["magnitude_ms"] == 100
    assert summary.phase_breaks >= 1


def test_missing_beats_break_neighbourhood() -> None:
    labels = label_long_short({0: 300, 2: 200})
    assert labels == {}
    summary = summarize_alternans_trace({0: {"APD75": 300}, 2: {"APD75": 200}}, metrics=("APD75",))
    assert summary.status == "insufficient_labelled_beats"


def test_rhythm_group_maps_classes_to_one_stratum() -> None:
    from transientkit.rhythm import rhythm_group

    assert rhythm_group("uniform") == "uniform"
    assert rhythm_group("small_alternans") == "alternant"
    assert rhythm_group("large_alternans") == "alternant"
    assert rhythm_group("insufficient_data") == "unresolved"
    assert rhythm_group(None) == "unresolved"
