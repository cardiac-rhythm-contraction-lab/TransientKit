"""Cohorts: analysis scope and the lock, for every channel x protocol at once.

A cohort is one channel (signal kind) x one protocol. A trace is in scope
when its sample's group and condition belong to the design. The lock rule is
the same for every cohort: an active, QC-eligible, uniform trace at a design
frequency whose review status is approved. A trace is approved by its
pre-lock review, by ``decisions/inclusions.csv``, or automatically when its
kind is listed in ``lock.auto_approve_kinds`` of ``experiment.yaml``. The
optional transient-detectability gate (``decisions/
transient_detectability_gate.json``) adds a lock exclusion; it never changes
QC eligibility.

Tables: ``traces.csv`` (every active trace in scope, with its condition after
approved corrections, dose, rhythm group, approval and lock status with the
reasons when not locked), ``recording_channels.csv`` (every recording x
channel of the samples, from "channel missing" to "locked"),
``condition_corrections_applied.csv`` and ``summary.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .design import Study, cohort_name
from .tables import read_table

APPROVED = "approved_primary_uniform"
TRACE_KEY = ["recording_id", "channel", "analysis_window_id"]
GATE_REASON = "transient_detectability_below_threshold"
DESIGN_COLUMNS = ["recording_id", "protocol", "nominal_frequency_hz", "group", "condition", "dose_value", "dose_unit",
                  "preparation_id", "session_id", "acquisition_date"]


def truth(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


def design_table(study: Study) -> pd.DataFrame:
    """One row per recording: its design (written by the QC stage as ``recordings.csv``)."""

    s = study.samples.drop_duplicates("recording")
    return pd.DataFrame({
        "recording_id": s.recording, "protocol": s.protocol, "nominal_frequency_hz": s.frequency_hz.astype(float),
        "group": s.group, "condition": s.condition, "dose_value": s.dose, "dose_unit": s.dose_unit,
        "preparation_id": s.preparation, "session_id": s.session, "acquisition_date": s.date,
    })


# --- condition corrections and doses --------------------------------------------------------------------------------

def corrections_by_recording(rows: Iterable[Mapping[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        recording = str(row["recording_id"]).strip()
        if recording in out:
            raise ValueError(f"Duplicate condition correction for {recording}")
        out[recording] = dict(row)
    return out


def apply_condition_corrections(rows: Iterable[Mapping[str, object]], corrections: Mapping[str, Mapping[str, str]]):
    """Corrected copies of ``rows`` and one audit record per changed row (a stale correction is rejected)."""

    output, applied = [], []
    for source in rows:
        row = dict(source)
        correction = corrections.get(str(row.get("recording_id", "")).strip())
        if correction is not None:
            current = str(row.get("condition", "")).strip()
            corrected = correction["corrected_condition"]
            if current not in {correction["original_condition"], corrected}:
                raise ValueError(f"{row['recording_id']}: current condition '{current}' does not match the correction "
                                 f"({correction['original_condition']} -> {corrected})")
            if current != corrected:
                applied.append({
                    "recording_id": row["recording_id"], "channel": row.get("channel", ""),
                    "analysis_window_id": row.get("analysis_window_id", ""),
                    "correction_id": correction.get("correction_id", ""), "condition_before": current,
                    "condition_after": corrected, "dose_before": row.get("dose_value", ""),
                    "dose_after": correction.get("dose", ""),
                })
            row["condition"] = corrected
            row["dose_value"] = correction.get("dose", "")
            row["dose_unit"] = correction.get("dose_unit", "")
            row["correction_id"] = correction.get("correction_id", "")
        output.append(row)
    return output, applied


def _dose(row: Mapping[str, object]) -> float | None:
    try:
        number = float(row.get("dose_value"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def normalise_treatment_dose(rows, treatment: str, default: float | None, unit: str) -> list[dict]:
    """Treatment rows without a dose get the experiment's default dose (recorded in ``dose_source``)."""

    output = []
    for source in rows:
        row = dict(source)
        if str(row.get("condition", "")).strip().casefold() == treatment.casefold():
            dose = _dose(row)
            if dose is None and default is not None:
                row["dose_value"] = float(default)
                row["dose_source"] = f"default_{float(default):g}{unit}_unlabelled"
            else:
                row["dose_value"] = dose if dose is not None else row.get("dose_value")
                row["dose_source"] = "recorded" if dose is not None else "missing"
            row["dose_unit"] = row.get("dose_unit") or unit
        output.append(row)
    return output


# --- the lock -------------------------------------------------------------------------------------------------------

def rhythm_group(row: Mapping[str, object]) -> str:
    """Rhythm group of a trace: the reviewer's class wins over the automatic one.

    Irregular and transition anywhere take precedence; an alternans trace keeps
    the automatic grade (small/medium/large) when there is one.
    """

    automatic = str(row.get("rhythm_class") or "").strip().casefold()
    manual = str(row.get("manual_rhythm_class") or "").strip().casefold()
    if isinstance(row.get("manual_rhythm_class"), float):
        manual = ""
    joined = f"{manual};{automatic}"
    if "irregular" in joined:
        return "irregular"
    if "transition" in joined:
        return "transition"
    if "alternans" in joined:
        return automatic if "alternans" in automatic else "alternans"
    return automatic or "unresolved"


def _approved_by_decision(traces: pd.DataFrame, inclusions: pd.DataFrame) -> pd.Series:
    keys = set(zip(inclusions.recording_id, inclusions.channel, inclusions.analysis_window_id)) if len(inclusions) else set()
    return pd.Series([k in keys for k in zip(traces.recording_id, traces.channel, traces.analysis_window_id)],
                     index=traces.index, dtype=bool)


def apply_lock_rule(traces: pd.DataFrame, frequencies, inclusions: pd.DataFrame, auto_kinds=(),
                    extra_checks: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    traces = traces.copy()
    traces["rhythm_group"] = [rhythm_group(row) for row in traces.to_dict("records")]
    status = traces.primary_uniform_review_status.fillna("").astype(str)
    by_review = status.eq(APPROVED)
    by_decision = _approved_by_decision(traces, inclusions)
    by_policy = traces.kind.isin(list(auto_kinds)) & truth(traces.qc_eligible) & traces.rhythm_group.eq("uniform")
    traces["approval_source"] = np.select([by_review, by_decision, by_policy],
                                          ["qc_review", "cohort_inclusion_decision", "kind_policy"], "")
    checks = {
        "inactive": ~truth(traces.active_for_rhythm_analysis),
        "qc_not_eligible": ~truth(traces.qc_eligible),
        "not_uniform": traces.rhythm_group.ne("uniform"),
        "not_approved": traces.approval_source.eq(""),
        "frequency_out_of_range": ~traces.nominal_frequency_hz.astype(float).isin([float(f) for f in frequencies]),
        **(extra_checks or {}),
    }
    traces["exclusion_reasons"] = [";".join(name for name, mask in checks.items() if mask.iloc[i])
                                   for i in range(len(traces))]
    traces["locked"] = traces.exclusion_reasons.eq("")
    return traces


def gate_check(traces: pd.DataFrame, rule: Mapping, measures: pd.DataFrame) -> pd.Series:
    """True for an in-scope trace that fails the gate (value below the threshold or missing)."""

    scope = rule["scope"]
    key = lambda frame: frame[TRACE_KEY].fillna("").astype(str).agg("|".join, axis=1)  # noqa: E731
    values = dict(zip(key(measures), pd.to_numeric(measures[rule["field"]], errors="coerce")))
    observed = key(traces).map(values).astype(float)
    in_scope = (traces.cohort.isin(scope["cohorts"]) & traces.rhythm_group.isin(scope["rhythm_groups"])
                & traces.nominal_frequency_hz.astype(float).isin([float(f) for f in scope["nominal_frequency_hz"]]))
    passes = observed >= float(rule["expected"])  # NaN (missing) compares False: it does not pass
    return in_scope & ~passes


STATUS_ORDER = ("channel_missing", "channel_truncated", "no_trace", "manual_exclusion", "extracted_without_qc",
                "qc_not_eligible", "qc_eligible_not_uniform", "uniform_not_locked", "locked")


def _joined(values: pd.Series) -> str:
    return ";".join(sorted({str(v) for v in values if isinstance(v, str) and v}))


def recording_channel_status(study: Study, design: pd.DataFrame, traces: pd.DataFrame, stage5: Path, corrections) -> pd.DataFrame:
    samples = study.samples[study.samples.protocol.isin(study.protocols)]
    rows = samples[["recording", "channel", "kind", "file", "file_status"]].rename(columns={"recording": "recording_id"})
    rows = rows.merge(design, on="recording_id", how="left")
    fixed, _ = apply_condition_corrections(rows.to_dict("records"), corrections)
    doses = study.experiment["doses"]
    rows = pd.DataFrame(normalise_treatment_dose(fixed, study.conditions[1], doses["default"], doses["unit"]))
    excluded = set(zip(*read_table(stage5 / "manual_exclusions.csv")[["recording_id", "channel"]].T.values))
    manual = traces.manual_rhythm_class.fillna("").astype(str).str.strip()
    qc = traces.assign(effective_rhythm=manual.where(manual.ne(""), traces.rhythm_class.astype(str)),
                       qc_ok=truth(traces.qc_eligible)).groupby(["recording_id", "channel"]).agg(
        qc_eligible=("qc_ok", "any"), locked=("locked", "any"), effective_rhythm=("effective_rhythm", _joined),
        capture_phenotype=("capture_phenotype", _joined), qc_blocking_reasons=("blocking_reason_codes", _joined),
        review_status=("primary_uniform_review_status", _joined))
    statuses = []
    for row in rows.to_dict("records"):
        key = (row["recording_id"], row["channel"])
        extracted = bool(row["file"])
        if key in excluded and not extracted:
            statuses.append("manual_exclusion")
        elif row["file_status"] == "missing":
            statuses.append("channel_missing")
        elif row["file_status"] == "truncated":
            statuses.append("channel_truncated")
        elif not extracted:
            statuses.append("no_trace")
        elif key not in qc.index:
            statuses.append("manual_exclusion" if key in excluded else "extracted_without_qc")
        elif not qc.loc[key, "qc_eligible"]:
            statuses.append("qc_not_eligible")
        elif qc.loc[key, "locked"]:
            statuses.append("locked")
        elif qc.loc[key, "effective_rhythm"] == "uniform":
            statuses.append("uniform_not_locked")
        else:
            statuses.append("qc_eligible_not_uniform")
    rows["status"] = statuses
    rows = rows.merge(qc.drop(columns="locked").reset_index(), on=["recording_id", "channel"], how="left")
    reasons = {(o["recording_id"], o["channel"]): o["code"] for o in study.decisions.records("observations")
               if o["action"] == "exclude_from_all_analysis"}
    for index, row in rows.iterrows():
        reason = reasons.get((row.recording_id, row.channel))
        if reason and not row.file:
            rows.loc[index, "qc_blocking_reasons"] = reason
    rows["cohort"] = [cohort_name(c, p) for c, p in zip(rows.channel, rows.protocol)]
    return rows.drop(columns=["file", "file_status"])


def build_cohorts(study: Study, stage4: Path, stage5: Path, destination: Path) -> dict[str, object]:
    design = read_table(stage5 / "recordings.csv")
    traces = read_table(stage5 / "traces.csv")
    groups, conditions = set(study.groups), set(study.conditions)
    routed = design[design.protocol.isin(study.protocols) & design.group.isin(groups) & design.condition.isin(conditions)]
    traces = traces.merge(routed.drop(columns="protocol"), on="recording_id", how="inner", validate="many_to_one")
    corrections = corrections_by_recording(study.decisions.records("condition_corrections"))
    rows, applied = apply_condition_corrections(traces.to_dict("records"), corrections)
    columns = [*traces.columns, *(c for c in ("dose_source", "correction_id") if c not in traces.columns)]
    doses = study.experiment["doses"]
    traces = pd.DataFrame(normalise_treatment_dose(rows, study.conditions[1], doses["default"], doses["unit"]),
                          columns=columns)
    traces["cohort"] = [cohort_name(c, p) for c, p in zip(traces.channel, traces.protocol)]
    extra = {}
    if study.decisions.gate:
        grouped = traces.assign(rhythm_group=[rhythm_group(row) for row in traces.to_dict("records")])
        measures = read_table(stage4 / "transient_detectability.csv")
        extra[GATE_REASON] = gate_check(grouped, study.decisions.gate["rule"], measures)
    traces = apply_lock_rule(traces, study.frequencies, study.decisions.inclusions,
                             auto_kinds=study.experiment["lock"]["auto_approve_kinds"], extra_checks=extra)
    traces = traces[[c for c in traces.columns if c != "cohort"] + ["cohort"]]
    keys = traces[TRACE_KEY].astype(str).agg("|".join, axis=1)
    if keys[traces.locked].duplicated().any():
        raise ValueError("A trace is locked twice")
    destination.mkdir(parents=True, exist_ok=False)
    traces.to_csv(destination / "traces.csv", index=False)
    status = recording_channel_status(study, design, traces, stage5, corrections)
    status.to_csv(destination / "recording_channels.csv", index=False)
    pd.DataFrame(applied).to_csv(destination / "condition_corrections_applied.csv", index=False)
    summary = {
        "locked_traces": {k: int(v) for k, v in traces[traces.locked].groupby("cohort").size().items()},
        "traces_in_scope": {k: int(v) for k, v in traces.groupby("cohort").size().items()},
        "approval_sources": {f"{c}|{s}": int(n) for (c, s), n in
                             traces[traces.locked].groupby(["cohort", "approval_source"]).size().items()},
        "condition_corrections_applied": len(applied),
        "recording_channel_status": {f"{c}|{st}": int(n) for (c, st), n in status.groupby(["cohort", "status"]).size().items()},
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary
