"""Rhythm groups of one trace, rhythm phenotype per preparation and long/short beats.

Rules:

* Precedence per trace: technical QC failure or non-interpretable > 2:1 >
  extra activity > intermittent capture (non-interpretable) > irregular >
  transition > uniform / alternans.
* Rule per cell ``preparation × nominal frequency × condition`` over the
  interpretable traces: all uniform = stable uniform; all alternans = alternans;
  only uniform and alternans = mixed; any other combination = irregular if one
  trace is irregular, otherwise discordant.
* Long and short beats: each beat is compared with the mean of its immediate
  neighbours, so a phase reversal half-way through a recording does not flip
  the labels of the rest of the trace.

The functions are pure: they read no files and know no paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median
from typing import Iterable, Mapping

from scipy.stats import beta

UNIFORM_CLASSES = {"uniform"}
ALTERNANT_CLASSES = {"small_alternans", "large_alternans"}


def rhythm_group(value: object) -> str:
    """Map a detailed rhythm class to the binary stratum ``uniform``/``alternant``/``unresolved``."""

    label = "" if value is None else str(value).strip().casefold()
    if label in UNIFORM_CLASSES:
        return "uniform"
    if label in ALTERNANT_CLASSES:
        return "alternant"
    return "unresolved"

ALTERNANS_CLASSES = frozenset({"alternans", "small_alternans", "medium_alternans", "large_alternans"})
TRANSITION_CLASSES = frozenset({"transition", "transition_alternans"})
NON_INTERPRETABLE_CAPTURE = frozenset({
    "unresolved_low_quality", "irregular_capture_unresolved", "insufficient_or_absent_optical_response",
})
EXTRA_ACTIVITY_CAPTURE = frozenset({"excess_optical_activity", "paced_with_stable_interposed_activity"})
INTERMITTENT_CAPTURE = "intermittent_or_higher_degree_capture"
TWO_TO_ONE_CAPTURE = "stable_2_to_1_capture"
# A QC block caused only by the 1:1 capture rule is not a technical signal
# failure: the capture phenotype decides the category.
CAPTURE_ONLY_BLOCKING = frozenset({"stable_capture_1_to_1"})

UNIFORM = "uniform"
ALTERNANS = "alternans"
IRREGULAR = "irregular"
TRANSITION = "transition"
TWO_TO_ONE = "2:1"
EXTRA_ACTIVITY = "extra_activity"
NON_INTERPRETABLE = "non_interpretable"

CELL_UNIFORM = "stable_uniform"
CELL_ALTERNANS = "alternans"
CELL_MIXED = "mixed_uniform_alternans"
CELL_DISCORDANT = "discordant"
RHYTHM_DENOMINATOR = frozenset({CELL_UNIFORM, CELL_ALTERNANS, CELL_MIXED})
_SINGLE_CELL = {
    UNIFORM: CELL_UNIFORM, ALTERNANS: CELL_ALTERNANS, IRREGULAR: IRREGULAR,
    TRANSITION: TRANSITION, TWO_TO_ONE: TWO_TO_ONE, EXTRA_ACTIVITY: EXTRA_ACTIVITY,
}


def classify_trace(
    rhythm_class: str, capture_phenotype: str, qc_eligible: bool, blocking_reason_codes: str = "",
    visually_accepted: bool = False,
) -> tuple[str, str]:
    """Return ``(category, reason)`` of one trace under the precedence above.

    ``visually_accepted`` reflects an explicit, already approved visual
    acceptance (capture policy of the lock): it overrides an "unresolved" capture
    phenotype, but never 2:1 or extra activity.
    """
    rhythm = (rhythm_class or "").strip()
    capture = (capture_phenotype or "").strip()
    codes = {code for code in (blocking_reason_codes or "").split(";") if code.strip()}
    technical = sorted(codes - CAPTURE_ONLY_BLOCKING)
    if not qc_eligible and technical:
        return NON_INTERPRETABLE, "qc_technical:" + ";".join(technical)
    if rhythm == "insufficient_data":
        return NON_INTERPRETABLE, "insufficient_data"
    if capture in NON_INTERPRETABLE_CAPTURE and not (visually_accepted and qc_eligible):
        return NON_INTERPRETABLE, capture
    if capture == TWO_TO_ONE_CAPTURE:
        return TWO_TO_ONE, capture
    if capture in EXTRA_ACTIVITY_CAPTURE:
        return EXTRA_ACTIVITY, capture
    if capture == INTERMITTENT_CAPTURE:
        return NON_INTERPRETABLE, capture
    if not qc_eligible:
        return NON_INTERPRETABLE, "qc_capture_rule_without_capture_phenotype"
    if rhythm == "irregular":
        return IRREGULAR, rhythm
    if rhythm in TRANSITION_CLASSES:
        return TRANSITION, rhythm
    if rhythm == "uniform":
        return UNIFORM, "uniform_manual_visual_acceptance" if capture in NON_INTERPRETABLE_CAPTURE else rhythm
    if rhythm in ALTERNANS_CLASSES:
        return ALTERNANS, rhythm
    return NON_INTERPRETABLE, "unknown_rhythm:" + rhythm


def classify_cell(trace_categories: Iterable[str]) -> str:
    """Mutually exclusive category of a cell from its traces."""
    interpretable = {item for item in trace_categories if item != NON_INTERPRETABLE}
    if not interpretable:
        return NON_INTERPRETABLE
    if len(interpretable) == 1:
        return _SINGLE_CELL[next(iter(interpretable))]
    if interpretable == {UNIFORM, ALTERNANS}:
        return CELL_MIXED
    if IRREGULAR in interpretable:
        return IRREGULAR
    return CELL_DISCORDANT


def clopper_pearson(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval; ``(nan, nan)`` without a denominator."""
    if total <= 0:
        return float("nan"), float("nan")
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return low, high


def label_long_short(values: Mapping[int, float]) -> dict[int, str]:
    """Label each beat ``long`` or ``short`` against its immediate neighbours.

    Only contiguous beat indices (i-1, i+1) with a value count as neighbours;
    ties stay unlabelled.
    """
    labels: dict[int, str] = {}
    for index, value in values.items():
        neighbours = [values[item] for item in (index - 1, index + 1) if item in values]
        if not neighbours:
            continue
        reference = mean(neighbours)
        if value > reference:
            labels[index] = "long"
        elif value < reference:
            labels[index] = "short"
    return labels


@dataclass(frozen=True)
class AlternansSummary:
    status: str
    n_long: int
    n_short: int
    n_labelled_pairs: int
    alternation_concordance: float
    phase_breaks: int
    metrics: dict[str, dict[str, float]]


def summarize_alternans_trace(
    beats: Mapping[int, Mapping[str, float]], label_metric: str = "APD75",
    metrics: tuple[str, ...] = ("APD25", "APD50", "APD75", "APD90"), min_beats: int = 4,
) -> AlternansSummary:
    """Long-beat and short-beat APD and alternans magnitude of one trace.

    Labels are derived once from ``label_metric`` and applied to every level,
    so each APD level is not reordered separately. The magnitude is the median
    of |x(i) - x(i+1)| over contiguous beats.
    """
    reference = {index: float(row[label_metric]) for index, row in beats.items() if row.get(label_metric) is not None}
    labels = label_long_short(reference)
    pairs = [(index, index + 1) for index in sorted(labels) if index + 1 in labels]
    concordant = sum(1 for first, second in pairs if labels[first] != labels[second])
    n_long = sum(1 for item in labels.values() if item == "long")
    n_short = sum(1 for item in labels.values() if item == "short")
    summary: dict[str, dict[str, float]] = {}
    for metric in metrics:
        values = {index: float(row[metric]) for index, row in beats.items() if row.get(metric) is not None}
        long_values = [values[index] for index, label in labels.items() if label == "long" and index in values]
        short_values = [values[index] for index, label in labels.items() if label == "short" and index in values]
        steps = [abs(values[index] - values[index + 1]) for index in sorted(values) if index + 1 in values]
        long_median = median(long_values) if long_values else float("nan")
        short_median = median(short_values) if short_values else float("nan")
        summary[metric] = {
            "long_ms": long_median, "short_ms": short_median,
            "long_minus_short_ms": long_median - short_median,
            "magnitude_ms": median(steps) if steps else float("nan"),
            "n_long": float(len(long_values)), "n_short": float(len(short_values)),
        }
    status = "ok" if n_long >= min_beats and n_short >= min_beats else "insufficient_labelled_beats"
    return AlternansSummary(
        status=status, n_long=n_long, n_short=n_short, n_labelled_pairs=len(pairs),
        alternation_concordance=concordant / len(pairs) if pairs else float("nan"),
        phase_breaks=len(pairs) - concordant, metrics=summary,
    )
