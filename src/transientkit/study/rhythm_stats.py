"""Rhythm phenotypes, their prevalence per group, and the long/short beats of alternans traces.

Runs on every active trace in scope, not only the locked uniform ones (rhythm
asks how many preparations alternate, so excluding non-uniform traces would be
circular). Per cohort and per dose view of the treatment:

* ``separate``: the treatment kept per dose;
* ``pooled``: every dose of the treatment counted as one condition.

A cell is one preparation x frequency x condition (x dose). Group prevalence is
compared with Fisher's exact test, reference -> treatment changes within a
preparation with an exact McNemar test; q-values follow the METRIC family rule
with the alternans definition (strict / any) as the metric; a dose belonging
to a descriptive dose scheme gets no q.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

from ..rhythm import (
    ALTERNANS, CELL_ALTERNANS, CELL_DISCORDANT, CELL_MIXED, CELL_UNIFORM, EXTRA_ACTIVITY, IRREGULAR, NON_INTERPRETABLE,
    RHYTHM_DENOMINATOR, TRANSITION, TWO_TO_ONE, classify_cell, classify_trace, clopper_pearson,
    summarize_alternans_trace,
)
from .inference import Policy
from .multiplicity import apply_family_rule

CELL_KEYS = ["preparation_id", "group", "frequency_hz", "condition", "dose"]
DOSE_VIEWS = ("separate", "pooled")
CELL_CATEGORIES = (CELL_UNIFORM, CELL_ALTERNANS, CELL_MIXED, IRREGULAR, TRANSITION, TWO_TO_ONE, EXTRA_ACTIVITY,
                   CELL_DISCORDANT, NON_INTERPRETABLE)
LEVELS = (25, 50, 75, 90)


def truth(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


def dose_label(condition: str, dose: object, treatment: str) -> str:
    if condition != treatment:
        return ""
    try:
        return f"{float(dose):g}"
    except (TypeError, ValueError):
        return "unknown"


def _contains_any(values: pd.Series, codes) -> pd.Series:
    codes = [c for c in codes if c]
    if not codes:
        return pd.Series(False, index=values.index)
    return values.str.contains("|".join(re.escape(c) for c in codes))


def classify_traces(traces: pd.DataFrame, treatment: str, caution: tuple, caution_broad: tuple) -> pd.DataFrame:
    """Rhythm category of every active trace; the reviewer's rhythm class wins."""

    active = traces[truth(traces.active_for_rhythm_analysis)].copy()
    for column in ("manual_observation_codes", "manual_qc_accepted_despite_flags", "manual_rhythm_class"):
        if column not in active:
            active[column] = ""
    active["manual_observation_codes"] = active.manual_observation_codes.fillna("").astype(str)
    active["manual_visual_acceptance"] = truth(active.manual_qc_accepted_despite_flags)
    manual = active.manual_rhythm_class.fillna("").astype(str).str.strip()
    active["effective_rhythm_class"] = np.where(manual.ne(""), manual, active.rhythm_class.astype(str))
    active["rhythm_class_source"] = np.where(manual.ne(""), "reviewer", "automatic")
    classified = [
        classify_trace(row.effective_rhythm_class, row.capture_phenotype, row.qc_ok,
                       "" if pd.isna(row.blocking_reason_codes) else str(row.blocking_reason_codes),
                       visually_accepted=bool(row.manual_visual_acceptance))
        for row in active.assign(qc_ok=truth(active.qc_eligible)).itertuples()
    ]
    active["trace_category"] = [item[0] for item in classified]
    active["trace_category_reason"] = [item[1] for item in classified]
    active["frequency_hz"] = active.nominal_frequency_hz.astype(float)
    active["dose"] = [dose_label(c, d, treatment) for c, d in zip(active.condition, active.dose_value)]
    active["caution"] = _contains_any(active.manual_observation_codes, caution)
    active["caution_broad"] = _contains_any(active.manual_observation_codes, caution_broad)
    return active


def build_cells(traces: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in traces.groupby(CELL_KEYS, sort=True, dropna=False):
        category = classify_cell(group.trace_category)
        rows.append(dict(zip(CELL_KEYS, key)) | {
            "cell_category": category, "n_recordings": group.recording_id.nunique(), "n_traces": len(group),
            "trace_categories": " | ".join(f"{r}:{c}" for r, c in zip(group.recording_id, group.trace_category)),
            "trace_rhythm_classes": " | ".join(sorted(set(group.rhythm_class))),
            "recording_ids": ";".join(sorted(group.recording_id.unique())),
            "session_ids": ";".join(sorted(group.session_id.dropna().unique())),
            "any_caution": bool(group.caution.any()), "any_caution_broad": bool(group.caution_broad.any()),
            "in_rhythm_denominator": category in RHYTHM_DENOMINATOR,
            "strict_alternans": category == CELL_ALTERNANS,
            "any_alternans": category in {CELL_ALTERNANS, CELL_MIXED},
        })
    return pd.DataFrame(rows)


def prevalence(cells: pd.DataFrame, groups: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference, test = groups
    rows, tests = [], []
    strata = ["frequency_hz", "condition", "dose"]
    for key, stratum in cells.groupby(strata, sort=True):
        per_group = {}
        for label in groups:
            group = stratum[stratum.group.eq(label)]
            denominator = int(group.in_rhythm_denominator.sum())
            record = dict(zip(strata, key)) | {
                "group": label, "n_cells_total": len(group), "n_rhythm_denominator": denominator,
                **{f"n_{category}": int(group.cell_category.eq(category).sum()) for category in CELL_CATEGORIES},
            }
            for definition, column in (("strict", "strict_alternans"), ("any", "any_alternans")):
                k = int(group.loc[group.in_rhythm_denominator, column].sum())
                low, high = clopper_pearson(k, denominator)
                record |= {f"{definition}_k": k, f"{definition}_pct": 100 * k / denominator if denominator else np.nan,
                           f"{definition}_ci95_low_pct": 100 * low, f"{definition}_ci95_high_pct": 100 * high}
            per_group[label] = record
            rows.append(record)
        ref, tst = per_group[reference], per_group[test]
        if ref["n_rhythm_denominator"] and tst["n_rhythm_denominator"]:
            for definition in ("strict", "any"):
                table = [[ref[f"{definition}_k"], ref["n_rhythm_denominator"] - ref[f"{definition}_k"]],
                         [tst[f"{definition}_k"], tst["n_rhythm_denominator"] - tst[f"{definition}_k"]]]
                odds, p = fisher_exact(table)
                tests.append(dict(zip(strata, key)) | {
                    "definition": definition, f"{reference}_k": table[0][0], f"{reference}_n": ref["n_rhythm_denominator"],
                    f"{test}_k": table[1][0], f"{test}_n": tst["n_rhythm_denominator"],
                    f"difference_pct_{test}_minus_{reference}": tst[f"{definition}_pct"] - ref[f"{definition}_pct"],
                    f"odds_ratio_{reference}_vs_{test}": odds, "fisher_exact_p": p,
                    "interpretation": "associational; group confounded with session",
                })
    prev, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    if not prev.empty:
        denominator = prev.n_rhythm_denominator.replace(0, np.nan)
        prev["pct_uniform"] = 100 * prev[f"n_{CELL_UNIFORM}"] / denominator
        prev["pct_strict_alternans"] = prev.strict_pct
        prev["pct_any_alternans"] = prev.any_pct
        prev["pct_mixed"] = 100 * prev[f"n_{CELL_MIXED}"] / denominator
    return prev, tests


def add_rhythm_family_rule(tests: pd.DataFrame, table: str, p_col: str, p_method: str, policy: Policy,
                           descriptive_doses: dict[str, str]) -> pd.DataFrame:
    """METRIC rule for the exact count tests (metric = alternans definition; counts, so no n rule)."""

    if tests.empty:
        return tests
    tests = tests.copy()
    tests["p_method"] = p_method
    scheme = tests.dose_scheme.copy()
    for dose, name in descriptive_doses.items():
        scheme = scheme.where(~tests.dose.astype(str).eq(dose), name)
    return apply_family_rule(tests, table=table, metric=tests.definition, p_col=p_col, scheme=scheme,
                             primary=pd.Series(False, index=tests.index), policy=policy)


def condition_pairs(cells: pd.DataFrame, conditions: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference vs treatment rhythm category of the same preparation and frequency."""

    base, treatment = conditions
    reference = cells[cells.condition.eq(base)].set_index(["preparation_id", "group", "frequency_hz"])
    rows = []
    for row in cells[cells.condition.eq(treatment)].itertuples():
        key = (row.preparation_id, row.group, row.frequency_hz)
        if key not in reference.index:
            continue
        b = reference.loc[key]
        rows.append({
            "preparation_id": key[0], "group": key[1], "frequency_hz": key[2], "dose": row.dose,
            "reference_category": b.cell_category, "treatment_category": row.cell_category,
            "interpretable": b.cell_category in RHYTHM_DENOMINATOR and row.cell_category in RHYTHM_DENOMINATOR,
            "reference_strict_alternans": b.cell_category == CELL_ALTERNANS,
            "treatment_strict_alternans": row.cell_category == CELL_ALTERNANS,
            "reference_any_alternans": b.cell_category in {CELL_ALTERNANS, CELL_MIXED},
            "treatment_any_alternans": row.cell_category in {CELL_ALTERNANS, CELL_MIXED},
        })
    pairs = pd.DataFrame(rows)
    tests = []
    if not pairs.empty:
        for (label, frequency, dose), group in pairs[pairs.interpretable].groupby(["group", "frequency_hz", "dose"]):
            for definition in ("strict", "any"):
                appears = int((~group[f"reference_{definition}_alternans"] & group[f"treatment_{definition}_alternans"]).sum())
                disappears = int((group[f"reference_{definition}_alternans"] & ~group[f"treatment_{definition}_alternans"]).sum())
                tests.append({
                    "group": label, "frequency_hz": frequency, "dose": dose, "definition": definition,
                    "n_pairs": len(group), "alternans_appears": appears, "alternans_disappears": disappears,
                    "mcnemar_exact_p": binomtest(min(appears, disappears), appears + disappears, .5).pvalue
                    if appears + disappears else np.nan,
                })
    return pairs, pd.DataFrame(tests)


def alternans_beats(traces: pd.DataFrame, cells: pd.DataFrame, beats: pd.DataFrame, prefix: str):
    """Long-beat and short-beat durations of every alternans trace, per trace and per cell.

    The beats of an alternans trace are taken from every active trace of its
    recording and channel (as the source pipeline does: one analysed segment
    per recording).
    """

    levels = tuple(f"{prefix}{level}" for level in LEVELS)
    alternans = traces[traces.trace_category.eq(ALTERNANS)]
    keys = ["recording_id", "channel"]
    b = beats[beats.metric_name.isin(levels) & truth(beats.active_for_rhythm_analysis)
              & truth(beats.included_for_confirmatory) & beats.measurement_status.eq("measured")]
    b = b.merge(alternans[keys].drop_duplicates(), on=keys, how="inner")
    category_by_cell = cells.set_index(CELL_KEYS).cell_category.to_dict()
    rows = []
    for row in alternans.itertuples():
        subset = b[b.recording_id == row.recording_id]
        per_beat: dict[int, dict[str, float]] = {}
        for beat in subset.itertuples():
            per_beat.setdefault(int(beat.beat_index), {})[beat.metric_name] = float(beat.metric_value)
        summary = summarize_alternans_trace(per_beat, label_metric=f"{prefix}75", metrics=levels)
        cell = category_by_cell[(row.preparation_id, row.group, row.frequency_hz, row.condition, row.dose)]
        record = {
            "preparation_id": row.preparation_id, "group": row.group, "frequency_hz": row.frequency_hz,
            "condition": row.condition, "dose": row.dose, "recording_id": row.recording_id,
            "analysis_window_id": row.analysis_window_id, "rhythm_class": row.rhythm_class, "cell_category": cell,
            "stratum": "alternans_cell" if cell == CELL_ALTERNANS else f"alternans_trace_in_{cell}_cell",
            "summary_status": summary.status, "n_long": summary.n_long, "n_short": summary.n_short,
            "alternation_concordance": summary.alternation_concordance, "phase_breaks": summary.phase_breaks,
        }
        for metric, values in summary.metrics.items():
            for name in ("long_ms", "short_ms", "long_minus_short_ms", "magnitude_ms"):
                record[f"{metric}_{name}"] = values[name]
        # Flag, not exclude: a long duration reaching the cycle is measured through the next beat.
        record[f"flag_{prefix}75_long_ge_95pct_cycle"] = bool(
            record.get(f"{prefix}75_long_ms", np.nan) >= 0.95 * 1000.0 / row.frequency_hz)
        rows.append(record)
    per_trace = pd.DataFrame(rows)
    if per_trace.empty:
        return per_trace, per_trace
    usable = per_trace[per_trace.summary_status.eq("ok")]
    value_columns = [c for c in per_trace.columns if c.startswith(prefix)]
    per_cell = usable.groupby(CELL_KEYS + ["stratum"], as_index=False).agg(
        n_recordings=("recording_id", "nunique"), recording_ids=("recording_id", lambda s: ";".join(sorted(s))),
        **{column: (column, "median") for column in value_columns})
    return per_trace, per_cell


def run(cohorts, *, groups, conditions, policy: Policy, descriptive_doses: dict[str, str], prefixes: dict[str, str],
        caution: tuple = (), caution_broad: tuple = ()) -> dict[str, pd.DataFrame]:
    """``cohorts``: name -> (channel, kind, traces in scope, beat metrics of that cohort)."""

    treatment = conditions[1]
    out: dict[str, list[pd.DataFrame]] = {name: [] for name in (
        "rhythm_traces", "rhythm_cells", "rhythm_prevalence", "rhythm_group_tests", "rhythm_condition_pairs",
        "rhythm_condition_tests", "alternans_traces", "alternans_cells")}
    for cohort, (_, kind, traces, beats) in cohorts.items():
        if traces.empty:
            continue
        classified = classify_traces(traces, treatment, caution, caution_broad)
        out["rhythm_traces"].append(classified.assign(cohort=cohort))
        for view in DOSE_VIEWS:
            t = classified.copy()
            if view == "pooled":
                t.loc[t.condition.eq(treatment), "dose"] = "any"
            cells = build_cells(t)
            if cells.empty:
                continue
            prev, tests = prevalence(cells, groups)
            pairs, mcnemar = condition_pairs(cells, conditions)
            tag = {"cohort": cohort, "dose_scheme": view}
            for name, frame in (("rhythm_cells", cells), ("rhythm_prevalence", prev), ("rhythm_group_tests", tests),
                                ("rhythm_condition_pairs", pairs), ("rhythm_condition_tests", mcnemar)):
                if not frame.empty:
                    out[name].append(frame.assign(**tag))
            if view == "separate":
                per_trace, per_cell = alternans_beats(t, cells, beats, prefixes[kind])
                if not per_trace.empty:
                    out["alternans_traces"].append(per_trace.assign(cohort=cohort))
                    out["alternans_cells"].append(per_cell.assign(cohort=cohort))
    tables = {name: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame() for name, frames in out.items()}
    tables["rhythm_group_tests"] = add_rhythm_family_rule(tables["rhythm_group_tests"], "rhythm_group_tests",
                                                          "fisher_exact_p", "fisher_exact", policy, descriptive_doses)
    tables["rhythm_condition_tests"] = add_rhythm_family_rule(tables["rhythm_condition_tests"], "rhythm_condition_tests",
                                                              "mcnemar_exact_p", "mcnemar_exact", policy, descriptive_doses)
    return tables
