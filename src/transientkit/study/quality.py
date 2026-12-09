"""QC: capture phenotype, confirmatory eligibility and the reviewer's decisions, per trace.

1. Capture phenotype of each trace against the stimulus pulses (1:1, 2:1,
   intermittent, absent, extra activity); a calcium trace whose events were
   taken from the voltage reference inherits the voltage trace's phenotype.
2. Confirmatory QC (``defaults/study_qc.json``): trace rules decide whether a
   trace is eligible; metric rules withhold single beat metrics (tau with a
   poor fit). ``decisions/qc_exclusions.csv`` excludes traces after review.
3. Manual review: ``observations.csv``, ``trace_windows.csv`` and
   ``reviews.csv`` set each trace's analysis role, manual rhythm class and
   review status for the uniform primary cohort.

Tables written: ``traces.csv`` (active traces), ``trace_eligibility.csv``
(every trace, with every QC field), ``beat_metrics.csv`` (every beat x
metric with its eligibility and the reason when withheld), ``beat_times.csv``,
``trace_windows.csv``, ``manual_exclusions.csv`` and ``capture_phenotypes.csv``.
Nothing is deleted: a failed trace or metric keeps its row and its reasons.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from ..qc import QCAssertion, QCRule, confirmatory_eligibility, evaluate_qc
from .design import Study
from .tables import read_table

TAU_DEPENDENT_METRICS = {"tau", "inverse_tau"}
AMPLITUDE_METRICS = {"amplitude", "raw_amplitude", "amplitude_1", "amplitude_1_onset", "amplitude_2", "amplitude_2_onset"}
REFINED_EVENT_SOURCE = "reference_peak_refinement"
TRACE_COLUMNS = [
    "protocol", "channel", "kind", "recording_id", "analysis_window_id", "analysis_role", "qc_eligible",
    "active_for_rhythm_analysis", "rhythm_class", "manual_rhythm_class", "manual_observation_codes",
    "manual_qc_accepted_despite_flags", "capture_phenotype", "blocking_reason_codes", "warning_reason_codes",
    "primary_uniform_review_status", "amplitude_reliability_status",
]
BEAT_COLUMNS = [
    "protocol", "channel", "kind", "recording_id", "analysis_window_id", "beat_index", "metric_name", "metric_value",
    "unit", "included_for_confirmatory", "measurement_status", "active_for_rhythm_analysis", "measurement_reason",
]
TRACE_KEY = ["recording_id", "channel", "analysis_window_id"]
METRIC_KEY = [*TRACE_KEY, "beat_index", "metric_name"]
BEAT_TIME_COLUMNS = ["recording_id", "channel", "analysis_window_id", "beat_index", "event_frame_trace",
                     "event_time_ms", "activation_time_ms", "peak_time_ms", "trough_time_ms"]
STAGE5_REASON_BY_CODE = (
    ("tau_r2_below_threshold", "tau_fit_r2_below_0.8"),
    ("manual_amplitude_unreliable", "trace_amplitude_unreliable_manual"),
)
REVIEW_DECISION = {"yes": "yes", "no": "no", "review": "review", "": ""}


def qc_profile() -> dict:
    return json.loads(resources.files("transientkit").joinpath("defaults/study_qc.json").read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _text(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    return "" if value is None else str(value).strip()


def _key(row: Mapping[str, object]) -> tuple[str, str, str]:
    return (_text(row, "recording_id"), _text(row, "channel"), _text(row, "analysis_window_id"))


def _boolean(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {"true", "1", "yes"}


def _number(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


# --- 1. capture phenotype -----------------------------------------------------------------------------------------

def classify_capture_phenotypes(event_rows, metric_quality_rows, rhythm_rows, pulses_by_recording, quality_rows, *,
                                tolerance_fraction: float = 0.10, minimum_snr: float = 6.0) -> list[dict]:
    """Classify 1:1, 2:1, intermittent, absent and excess-response patterns (nominal frequency is never relabelled)."""

    events_by: dict[tuple, list[float]] = {}
    for row in event_rows:
        events_by.setdefault(_key(row), []).append(float(row["event_time_ms_clock"]))
    rhythm_by = {_key(row): dict(row) for row in rhythm_rows}
    quality_by = {_key(row): dict(row) for row in quality_rows}
    rows: list[dict] = []
    for metric in metric_quality_rows:
        key = _key(metric)
        rhythm, signal = rhythm_by[key], quality_by[key]
        event_times = np.asarray(sorted(events_by.get(key, [])), dtype=float)
        pulse_times = np.asarray(sorted(pulses_by_recording.get(key[0], [])), dtype=float)
        event_intervals, pulse_intervals = np.diff(event_times), np.diff(pulse_times)
        median_event_interval = float(np.median(event_intervals)) if len(event_intervals) else np.nan
        median_pulse_interval = float(np.median(pulse_intervals)) if len(pulse_intervals) else np.nan
        interval_ratio = median_event_interval / median_pulse_interval if median_pulse_interval > 0 else np.nan
        event_cv = (float(np.std(event_intervals, ddof=1) / np.mean(event_intervals))
                    if len(event_intervals) >= 2 and np.mean(event_intervals) > 0 else np.nan)
        event_robust_cv = (
            float(1.4826 * np.median(np.abs(event_intervals - np.median(event_intervals))) / np.median(event_intervals))
            if len(event_intervals) >= 2 and np.median(event_intervals) > 0 else np.nan)
        detected = int(float(metric.get("event_count") or len(event_times)))
        expected = int(float(metric.get("expected_response_count_excluding_boundary_pulse") or max(0, len(pulse_times) - 1)))
        tolerance = max(1, int(np.ceil(tolerance_fraction * expected)))
        response_fraction = detected / expected if expected > 0 else np.nan
        snr = float(signal["snr"]) if _text(signal, "snr") else np.nan
        technically_interpretable = bool(np.isfinite(snr) and snr >= minimum_snr
                                         and _text(metric, "rhythm_class") not in {"", "insufficient_data", "unresolved"})
        # Robust dispersion keeps one boundary or extra event from turning a phase-stable train into another phenotype.
        regular = bool(np.isfinite(event_robust_cv) and event_robust_cv <= 0.25)
        if detected < 3:
            phenotype, reason = "insufficient_or_absent_optical_response", "fewer_than_three_detected_events"
        elif technically_interpretable and abs(detected - expected) <= tolerance and 0.80 <= interval_ratio <= 1.20 and regular:
            phenotype, reason = "stable_1_to_1_capture", "event_count_and_interval_match_pacing"
        elif technically_interpretable and 0.40 <= response_fraction <= 0.60 and 1.70 <= interval_ratio <= 2.30 and regular:
            phenotype, reason = "stable_2_to_1_capture", "approximately_every_second_stimulus_captured"
        elif technically_interpretable and 1.70 <= response_fraction <= 2.30 and 0.40 <= interval_ratio <= 0.60 and regular:
            phenotype, reason = ("paced_with_stable_interposed_activity",
                                 "approximately_one_additional_optical_event_between_consecutive_pacing_stimuli")
        elif detected > expected + tolerance or (np.isfinite(interval_ratio) and interval_ratio < 0.80):
            phenotype, reason = "excess_optical_activity", "more_optical_events_than_expected_from_pacing"
        elif detected < expected - tolerance:
            phenotype, reason = ("intermittent_or_higher_degree_capture",
                                 "fewer_optical_events_than_1_to_1_without_stable_2_to_1_pattern")
        elif not technically_interpretable:
            phenotype, reason = "unresolved_low_quality", "signal_or_rhythm_not_reliable_for_capture_phenotyping"
        else:
            phenotype, reason = "irregular_capture_unresolved", "count_or_timing_not_consistent_with_stable_capture"
        confidence = "high" if technically_interpretable and regular else "moderate" if technically_interpretable else "low"
        rows.append({
            "recording_id": key[0], "channel": key[1], "analysis_window_id": key[2], "kind": _text(metric, "kind"),
            "nominal_frequency_hz": rhythm.get("confirmed_frequency_hz"),
            "pulse_count": len(pulse_times), "expected_response_count": expected,
            "detected_event_count": detected, "response_fraction": response_fraction,
            "median_pulse_interval_ms": median_pulse_interval, "median_optical_interval_ms": median_event_interval,
            "optical_frequency_hz": 1000.0 / median_event_interval if median_event_interval > 0 else np.nan,
            "optical_to_pacing_interval_ratio": interval_ratio, "optical_interval_cv": event_cv,
            "optical_interval_robust_cv": event_robust_cv, "snr": snr,
            "capture_phenotype": phenotype, "phenotype_reason": reason,
            "interposed_activity_present": phenotype == "paced_with_stable_interposed_activity",
            "activity_interpretation": ("compatible_with_intrinsic_or_ectopic_activity_but_mechanism_not_proven"
                                        if phenotype == "paced_with_stable_interposed_activity" else ""),
            "phenotype_confidence": confidence, "event_source": metric.get("event_source"),
            "capture_reference_channel": key[1], "capture_inherited_from_reference": False,
            "nominal_frequency_relabelled": False,
            "confirmatory_1_to_1_eligible": phenotype == "stable_1_to_1_capture",
        })
    voltage = {(r["recording_id"], r["analysis_window_id"]): r for r in rows if r["kind"] == "voltage"}
    for row in rows:
        if row["kind"] != "calcium" or row.get("event_source") != REFINED_EVENT_SOURCE:
            continue
        reference = voltage.get((row["recording_id"], row["analysis_window_id"]))
        if reference is None:
            continue
        own = str(row["capture_phenotype"])
        row["channel_specific_capture_phenotype"] = own
        row["capture_phenotype"] = reference["capture_phenotype"]
        row["phenotype_reason"] = f"capture_inherited_from_reference;own_pattern:{own}"
        row["phenotype_confidence"] = reference["phenotype_confidence"]
        row["capture_reference_channel"] = reference["channel"]
        row["capture_inherited_from_reference"] = True
        row["confirmatory_1_to_1_eligible"] = row["capture_phenotype"] == "stable_1_to_1_capture"
    return rows


# --- 2. confirmatory QC -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class QCBundle:
    trace_eligibility: tuple[dict, ...]
    assertions: tuple[dict, ...]
    metric_eligibility: tuple[dict, ...]


def build_confirmatory_qc(signal_quality_rows, metric_quality_rows, beat_metric_rows, *, profile: Mapping,
                          capture_phenotype_rows=(), qc_exclusion_rows=()) -> QCBundle:
    """Gate traces and single metrics; every input row is kept."""

    quality_by = {_key(row): dict(row) for row in signal_quality_rows}
    metric_quality_by = {_key(row): dict(row) for row in metric_quality_rows}
    phenotype_by = {_key(row): dict(row) for row in capture_phenotype_rows}
    manual_exclusions: dict[tuple[str, str], dict] = {}
    for row in qc_exclusion_rows:
        key = (_text(row, "recording_id"), _text(row, "channel"))
        if key in manual_exclusions:
            raise ValueError(f"decisions/qc_exclusions.csv: {key} is excluded twice")
        manual_exclusions[key] = dict(row)
    rules = tuple(QCRule(**dict(item)) for item in profile["trace_rules"])
    trace_rows, assertion_rows, eligibility_by = [], [], {}
    for key in sorted(set(quality_by) | set(metric_quality_by)):
        signal, metric = quality_by.get(key, {}), metric_quality_by.get(key, {})
        expected = int(float(metric.get("expected_response_count_excluding_boundary_pulse") or 0))
        detected = int(float(metric.get("event_count") or signal.get("event_count") or 0))
        tolerance = max(int(profile["capture_rule"]["minimum_tolerance_beats"]),
                        int(np.ceil(float(profile["capture_rule"]["tolerance_fraction"]) * expected)))
        deviation = detected - expected
        phenotype = _text(phenotype_by.get(key, {}), "capture_phenotype")
        manual = manual_exclusions.get(key[:2], {})
        stable = phenotype == "stable_1_to_1_capture" if phenotype else bool(expected > 0 and abs(deviation) <= tolerance)
        observation = {
            **signal,
            "drift_percent": float(signal["drift_percent"]) if _text(signal, "drift_percent") else np.nan,
            "suspected_terminal_artifact": _boolean(signal.get("suspected_terminal_artifact")),
            "event_count": detected, "expected_response_count": expected,
            "capture_absolute_deviation": abs(deviation), "capture_tolerance_beats": tolerance,
            "stable_capture_1_to_1": stable,
            "rhythm_resolved": _text(metric, "rhythm_class") not in {"", "insufficient_data", "unresolved"},
            "primary_duration_resolved_fraction": (float(metric["primary_duration_resolved_fraction"])
                                                   if _text(metric, "primary_duration_resolved_fraction") else np.nan),
            "approved_manual_qc_exclusion": bool(manual),
        }
        entity = "|".join(key)
        assertions: list[QCAssertion] = evaluate_qc("trace", entity, observation, rules,
                                                    rule_set_version=str(profile["rule_set_version"]))
        eligible, blockers = confirmatory_eligibility(assertions)
        warnings = tuple(a.rule_id for a in assertions if a.severity == "review_required" and a.status != "pass")
        row = {
            "recording_id": key[0], "channel": key[1], "analysis_window_id": key[2],
            "kind": _text(signal, "kind") or _text(metric, "kind"), "protocol": _text(signal, "protocol") or _text(metric, "protocol"),
            "qc_eligible": eligible, "confirmatory_status": "eligible" if eligible else "excluded_from_confirmatory",
            "blocking_reason_codes": ";".join(blockers), "warning_reason_codes": ";".join(warnings),
            "event_count": detected, "expected_response_count": expected, "capture_deviation": deviation,
            "capture_tolerance_beats": tolerance, "stable_capture_1_to_1": stable,
            "capture_phenotype": phenotype or "count_rule_without_phenotype",
            "rhythm_class": _text(metric, "rhythm_class"), "snr": signal.get("snr"),
            "drift_percent": signal.get("drift_percent"), "saturation_fraction": signal.get("saturation_fraction"),
            "suspected_terminal_artifact": observation["suspected_terminal_artifact"],
            "primary_duration_resolved_fraction": observation["primary_duration_resolved_fraction"],
            "manual_qc_reason_code": _text(manual, "reason_code"), "manual_qc_reason": _text(manual, "reason"),
            "rule_set_version": profile["rule_set_version"],
        }
        trace_rows.append(row)
        eligibility_by[key] = row
        assertion_rows.extend(a.as_dict() for a in assertions)
    metrics = [dict(row) for row in beat_metric_rows]
    tau_r2_by_beat: dict[tuple, float] = {}
    for row in metrics:
        if _text(row, "metric_name") != "tau_r2" or _text(row, "measurement_status") != "measured":
            continue
        try:
            tau_r2_by_beat[(*_key(row), int(float(row["beat_index"])))] = float(row["metric_value"])
        except (TypeError, ValueError):
            continue
    tau_r2_min = float(profile["metric_rules"]["tau_r2_min"])
    metric_rows = []
    for row in metrics:
        key = _key(row)
        decision = eligibility_by.get(key)
        reasons: list[str] = []
        if decision is None or not decision["qc_eligible"]:
            reasons.append("trace_qc_not_eligible")
        if _text(row, "measurement_status") != "measured":
            reasons.append("metric_unresolved")
            if _text(row, "measurement_reason"):
                reasons.append(_text(row, "measurement_reason"))
        name = _text(row, "metric_name")
        tau_r2 = np.nan
        if name in TAU_DEPENDENT_METRICS:
            try:
                tau_r2 = tau_r2_by_beat.get((*key, int(float(row["beat_index"]))), np.nan)
            except (TypeError, ValueError):
                tau_r2 = np.nan
            if not np.isfinite(tau_r2) or tau_r2 < tau_r2_min:
                reasons.append("tau_r2_below_threshold")
        metric_rows.append({
            "recording_id": key[0], "channel": key[1], "analysis_window_id": key[2],
            "beat_index": row.get("beat_index"), "metric_name": name, "metric_value": row.get("metric_value"),
            "measurement_status": row.get("measurement_status"), "measurement_reason": _text(row, "measurement_reason"),
            "tau_r2_for_beat": tau_r2, "included_for_confirmatory": not reasons,
            "reason_codes": ";".join(reasons) if reasons else "all_rules_pass",
            "rule_set_version": profile["rule_set_version"],
        })
    return QCBundle(tuple(trace_rows), tuple(assertion_rows), tuple(metric_rows))


# --- 3. manual review ---------------------------------------------------------------------------------------------

def _add_reason(row: dict, code: str) -> None:
    existing = _text(row, "reason_codes")
    reasons = [] if existing in {"", "all_rules_pass"} else existing.split(";")
    if code not in reasons:
        reasons.append(code)
    row["reason_codes"] = ";".join(reasons)


def annotate_manual_review(bundle: QCBundle, *, observation_rows, window_rows, trace_table: pd.DataFrame,
                           review_rows) -> QCBundle:
    """Attach the reviewer's observations, windows and pre-lock reviews; never locks a cohort by itself."""

    observations_by: dict[tuple[str, str], list[dict]] = {}
    for row in observation_rows:
        observations_by.setdefault((_text(row, "recording_id"), _text(row, "channel")), []).append(dict(row))
    windows = {_text(r, "analysis_window_id"): dict(r) for r in window_rows if _text(r, "analysis_window_id")}
    reviews = {_key(r): dict(r) for r in review_rows}
    derived = {tuple(k) for k in trace_table[trace_table.derived.astype(bool)][TRACE_KEY].itertuples(index=False)}
    superseded = {tuple(k) for k in trace_table[trace_table.superseded_by_windows.astype(bool)][TRACE_KEY]
                  .itertuples(index=False)}
    unreliable_amplitude, excluded_metrics, excluded_keys, accepted_keys = set(), {}, set(), set()
    trace_rows = []
    for source in bundle.trace_eligibility:
        row = dict(source)
        key = _key(row)
        observations = observations_by.get(key[:2], [])
        window = windows.get(key[2], {})
        if window:
            start, end = _text(window, "start_ms"), _text(window, "end_ms")
            observations = [o for o in observations if (not _text(o, "start_ms") and not _text(o, "end_ms"))
                            or (_text(o, "start_ms") == start and _text(o, "end_ms") == end)]
        codes = sorted({_text(o, "code") for o in observations if _text(o, "code")})
        actions = sorted({_text(o, "action") for o in observations if _text(o, "action")})
        manual_classes = [_text(o, "rhythm_class") for o in observations if _text(o, "rhythm_class")][-1:]
        amplitude_reliable = not any(_text(o, "amplitude_reliable").casefold() == "false" for o in observations)
        if not amplitude_reliable:
            unreliable_amplitude.add(key[:2])
        for o in observations:
            if _text(o, "action") == "exclude_metrics_from_confirmatory":
                excluded_metrics.setdefault(key[:2], set()).update(
                    v.strip() for v in _text(o, "metric_scope").split(";") if v.strip())
        explicit_nonuniform = any(_text(o, "uniform_eligible").casefold() == "false" for o in observations)
        window_exclusion = _text(window, "uniform_eligible").casefold() == "false"
        window_inclusion = _text(window, "uniform_eligible").casefold() == "true"
        approved_detection = any(_text(o, "action") == "approved_window_detection" for o in observations)
        manually_excluded = any(_text(o, "action") == "exclude_from_all_analysis" for o in observations)
        if manually_excluded:
            excluded_keys.add(key[:2])
        if any(_text(o, "action") == "approve_for_confirmatory_despite_qc" for o in observations):
            accepted_keys.add(key[:2])
            row["manual_qc_original_blocking_reason_codes"] = _text(row, "blocking_reason_codes")
            row["manual_qc_original_confirmatory_status"] = _text(row, "confirmatory_status")
            row["blocking_reason_codes"] = ""
            warnings = [w for w in _text(row, "warning_reason_codes").split(";") if w]
            for code in _text(row, "manual_qc_original_blocking_reason_codes").split(";"):
                if code and code not in warnings:
                    warnings.append(code)
            row["warning_reason_codes"] = ";".join(warnings)
            row["qc_eligible"] = True
            row["confirmatory_status"] = "eligible_manual_visual_acceptance"
            row["manual_qc_accepted_despite_flags"] = True
        review_required = any("review" in _text(o, "action") for o in observations) and not approved_detection
        uniform = _text(row, "rhythm_class") == "uniform"
        if manually_excluded:
            status = "manual_exclusion_confirmed"
        elif window_exclusion:
            status = "not_eligible_approved_window_override"
        elif window_inclusion and bool(row.get("qc_eligible")) and uniform:
            status = "provisional_candidate_pending_review"
        elif explicit_nonuniform:
            status = "not_eligible_recorded_manual_observation"
        elif not bool(row.get("qc_eligible")):
            status = "not_eligible_technical_qc"
        elif not uniform:
            status = "not_eligible_automatic_nonuniform_rhythm"
        elif review_required:
            status = "manual_review_required"
        else:
            status = "provisional_candidate_pending_review"
        review = reviews.get(key) or (reviews.get((*key[:2], "")) if key[2] else None) or {}
        decision = REVIEW_DECISION.get(_text(review, "decision").casefold(), _text(review, "decision").casefold())
        action = _text(review, "action")
        if key in superseded:
            role = "superseded_parent_audit_only"
        elif manually_excluded:
            role = "manual_exclusion_audit_only"
        elif key in derived:
            role = "active_derived_window"
        else:
            role = "active_original"
        before = status
        if role == "superseded_parent_audit_only":
            status = "not_eligible_superseded_parent_variant"
        elif action == "approve_uniform_candidate":
            if decision == "yes" and bool(row.get("qc_eligible")) and uniform:
                status = "approved_primary_uniform"
            elif decision == "no":
                status = ("not_eligible_recorded_manual_observation" if explicit_nonuniform or not uniform
                          else "rejected_primary_uniform")
            elif decision in {"", "review"}:
                status = "manual_review_required"
        elif action == "confirm_technical_exclusion":
            if decision == "yes":
                status = "technical_exclusion_confirmed"
            elif decision == "no":
                status = ("not_eligible_recorded_manual_observation" if explicit_nonuniform or not uniform
                          else "technical_exclusion_rejected_pending_resolution")
            elif decision in {"", "review"}:
                status = "manual_review_required"
        elif action == "resolve_detection_review":
            if decision == "yes":
                status = "detection_review_resolved_secondary_rhythm"
            elif decision == "no":
                status = "detection_rejected_secondary_rhythm"
            else:
                status = "manual_review_required_secondary_rhythm"
        row.update({
            "manual_observation_codes": ";".join(codes), "manual_observation_actions": ";".join(actions),
            "manual_rhythm_class": ";".join(manual_classes),
            "manual_detection_review_required": ("manual_detection_review_required" in codes
                                                 or "small_peaks_review_required" in codes) and not approved_detection,
            "amplitude_reliable": False if not amplitude_reliable else "",
            "amplitude_reliability_status": "unreliable_manual_artifact" if not amplitude_reliable else "no_manual_restriction",
            "primary_uniform_review_status": status, "review_action": action, "review_decision": decision,
            "review_message": _text(review, "message"), "review_applied": bool(review),
            "pre_supersession_primary_uniform_review_status": before, "analysis_role": role,
            "active_for_rhythm_analysis": role not in {"superseded_parent_audit_only", "manual_exclusion_audit_only"},
        })
        trace_rows.append(row)
    metric_rows = []
    for source in bundle.metric_eligibility:
        row = dict(source)
        key = _key(row)
        is_superseded = key in superseded
        unreliable = key[:2] in unreliable_amplitude and _text(row, "metric_name") in AMPLITUDE_METRICS
        metric_excluded = _text(row, "metric_name") in excluded_metrics.get(key[:2], set())
        row["manual_metric_reliability"] = ("unreliable_amplitude_artifact" if unreliable
                                            else "unreliable_manual_metric_artifact" if metric_excluded
                                            else "no_manual_restriction")
        if unreliable:
            row["included_for_confirmatory"] = False
            _add_reason(row, "manual_amplitude_unreliable")
        if metric_excluded:
            row["included_for_confirmatory"] = False
            _add_reason(row, "manual_metric_exclusion_confirmed")
        if is_superseded:
            row["included_for_confirmatory"] = False
            _add_reason(row, "superseded_parent_variant")
        excluded = key[:2] in excluded_keys
        if excluded:
            row["included_for_confirmatory"] = False
            _add_reason(row, "manual_exclusion_confirmed")
        if key[:2] in accepted_keys:
            remaining = [c for c in _text(row, "reason_codes").split(";") if c and c != "trace_qc_not_eligible"]
            row["included_for_confirmatory"] = not remaining
            row["reason_codes"] = ";".join(["manual_qc_accepted_despite_flags", *remaining])
        row["analysis_role"] = ("superseded_parent_audit_only" if is_superseded
                                else "manual_exclusion_audit_only" if excluded else "active_analysis_variant")
        row["active_for_rhythm_analysis"] = not is_superseded and not excluded
        metric_rows.append(row)
    return QCBundle(tuple(trace_rows), bundle.assertions, tuple(metric_rows))


def fill_withheld_reasons(metrics: pd.DataFrame, traces: pd.DataFrame | None = None) -> pd.DataFrame:
    """Give every withheld metric row a non-empty ``measurement_reason`` (values and inclusion untouched)."""

    metrics = metrics.copy()
    reason = metrics["measurement_reason"].fillna("").astype(str)
    codes = metrics["reason_codes"].fillna("").astype(str)
    withheld = ~metrics["included_for_confirmatory"].astype(bool)
    fill = pd.Series("", index=metrics.index, dtype=object)
    for code, label in reversed(STAGE5_REASON_BY_CODE):
        fill[codes.str.split(";").map(lambda items, c=code: c in items)] = label
    other = codes.str.split(";").str[0].where(~codes.isin(["", "all_rules_pass"]), "")
    if traces is not None and "amplitude_reliability_status" in traces:
        bad = traces.loc[traces.amplitude_reliability_status.fillna("").astype(str).str.contains("unreliab"), TRACE_KEY]
        bad_keys = set(map(tuple, bad.astype(str).to_numpy()))
        in_bad = pd.Series([k in bad_keys for k in zip(*(metrics[c].astype(str) for c in TRACE_KEY))], index=metrics.index)
        fill = fill.where(fill != "", pd.Series("trace_amplitude_unreliable_manual", index=metrics.index).where(in_bad, ""))
    fill = fill.where(fill != "", other)
    todo = withheld & reason.eq("")
    metrics.loc[todo, "measurement_reason"] = fill[todo]
    return metrics


def _roundtrip(rows: Iterable[Mapping], path: Path, **kwargs) -> pd.DataFrame:
    """Write rows and read them back as later steps read them (typed, exact floats)."""

    pd.DataFrame(list(rows)).to_csv(path, index=False)
    frame = read_table(path, **kwargs)
    path.unlink()
    return frame


def build_qc(study: Study, trace_table: pd.DataFrame, stage4: Path, destination: Path) -> dict[str, int]:
    from .cohorts import design_table
    from .measure import pulse_times

    destination.mkdir(parents=True, exist_ok=False)
    profile = qc_profile()
    table = {name: read_rows(stage4 / f"{name}.csv") for name in (
        "events", "beat_metrics", "rhythm_windows", "signal_quality", "trace_metric_quality")}
    pulses = {rec: list(values) for rec, values in pulse_times(study).items()}
    phenotypes = classify_capture_phenotypes(
        table["events"], table["trace_metric_quality"], table["rhythm_windows"], pulses, table["signal_quality"],
        tolerance_fraction=float(profile["capture_phenotype"]["tolerance_fraction"]),
        minimum_snr=float(profile["capture_phenotype"]["minimum_snr"]))
    bundle = build_confirmatory_qc(table["signal_quality"], table["trace_metric_quality"], table["beat_metrics"],
                                   profile=profile, capture_phenotype_rows=phenotypes,
                                   qc_exclusion_rows=study.decisions.records("qc_exclusions"))
    reviewed = annotate_manual_review(bundle, observation_rows=study.decisions.records("observations"),
                                      window_rows=study.decisions.records("trace_windows"), trace_table=trace_table,
                                      review_rows=study.decisions.records("reviews"))
    protocol = {(r.recording_id, r.channel): r.protocol for r in trace_table.itertuples()}
    kind = {(r.recording_id, r.channel): r.kind for r in trace_table.itertuples()}

    eligibility = _roundtrip(reviewed.trace_eligibility, destination / "_eligibility.csv")
    excluded_obs = [o for o in study.decisions.records("observations") if o["action"] == "exclude_from_all_analysis"]
    exclusions = pd.concat([eligibility[eligibility.analysis_role.eq("manual_exclusion_audit_only")][["recording_id", "channel"]],
                            pd.DataFrame(excluded_obs, columns=["recording_id", "channel"])], ignore_index=True)
    traces = eligibility[eligibility.analysis_role.fillna("active").astype(str).str.startswith("active")].copy()
    traces["protocol"] = [protocol[k] for k in zip(traces.recording_id, traces.channel)]
    for column in TRACE_COLUMNS:
        if column not in traces:
            traces[column] = ""

    metrics = _roundtrip(reviewed.metric_eligibility, destination / "_metrics.csv")
    units = read_table(stage4 / "beat_metrics.csv")[METRIC_KEY + ["unit"]].drop_duplicates(METRIC_KEY)
    metrics = metrics.merge(units, on=METRIC_KEY, how="left")
    metrics = fill_withheld_reasons(metrics, traces)
    metrics["protocol"] = [protocol[k] for k in zip(metrics.recording_id, metrics.channel)]
    metrics["kind"] = [kind[k] for k in zip(metrics.recording_id, metrics.channel)]

    windows = trace_table[trace_table.analysis_window_id.ne("")]
    tables = {
        "traces": traces[TRACE_COLUMNS],
        "trace_eligibility": eligibility,
        "beat_metrics": metrics[BEAT_COLUMNS],
        "beat_times": read_table(stage4 / "beats.csv")[BEAT_TIME_COLUMNS],
        "trace_windows": windows[["analysis_window_id", "window_start_ms", "window_end_ms"]].drop_duplicates()
        .rename(columns={"window_start_ms": "analysis_start_ms", "window_end_ms": "analysis_end_ms"}),
        "manual_exclusions": exclusions.drop_duplicates().sort_values(["recording_id", "channel"]),
        "capture_phenotypes": pd.DataFrame(phenotypes),
        "recordings": design_table(study),
    }
    counts = {}
    for name, frame in tables.items():
        frame.to_csv(destination / f"{name}.csv", index=False)
        counts[name] = len(frame)
    summary = {
        "rule_set_version": profile["rule_set_version"], "traces": len(eligibility),
        "eligible_traces": int(eligibility.qc_eligible.astype(bool).sum()),
        "blocking_reason_counts": dict(sorted(Counter(
            code for codes in eligibility.blocking_reason_codes.fillna("") for code in str(codes).split(";") if code).items())),
        "review_status_counts": dict(Counter(eligibility.primary_uniform_review_status)),
        "row_counts": counts,
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    return counts
