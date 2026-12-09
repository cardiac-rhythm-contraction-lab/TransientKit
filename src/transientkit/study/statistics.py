"""Stage 7: every number of the study report, for every cohort (channel x protocol) at once.

Recording value = median of the included beats of a locked trace; preparation
value = median of its recordings (the preparation is the statistical unit);
contrasts are preparation-level:

* group contrast (reference vs test group) per condition, exact rank-sum p;
* paired condition contrast (base vs treatment within a preparation) per
  group, exact signed-rank p;
* group difference of the paired deltas, exact rank-sum p.

Each runs once per dose scheme of the treatment (``experiment.yaml``
``doses.schemes``). Multiplicity: rule METRIC (see ``multiplicity``). A
contrast without q below the threshold is reported as *not detected*, never as
*no difference*.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from ..measurements import DURATION_PREFIX
from . import rhythm_stats
from .aggregate import audit_design, aggregate_preparations, build_pairs
from .design import Study
from .inference import Policy, build_comparisons, contrast_names
from .multiplicity import apply_family_rule, contrast_n, leave_one_out
from .tables import read_table

TRACE_KEY = ("recording_id", "channel", "analysis_window_id")
ENVIRONMENT_VERSION = "transientkit_study_v1"
AMPLITUDE_METRICS = ("F0", "dF", "dF_F0")
DRIFT_METRIC = "F0_drift_pct"
GROUP_KEYS = ["group", "condition", "dose", "confirmed_frequency_hz"]
PREPARATION_KEYS = [*GROUP_KEYS, "preparation_id", "acquisition_date"]
DURATION_LEVELS = (75, 25, 50, 90)


def environment_hash() -> str:
    packages = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pandas")}
    payload = {"python": sys.version, "packages": packages, "version": ENVIRONMENT_VERSION}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _observation_id(key: tuple) -> str:
    payload = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
    return "recobs_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _text(value: object) -> str:
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value).strip()


def _dose(value: object) -> object:
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) or value == "" else float(value)


def _true(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


# --- 7a: recording metrics, preparations, pairs and contrasts ------------------------------------------------------

def recording_metrics(cohort: str, locked: pd.DataFrame, beats: pd.DataFrame) -> list[dict[str, object]]:
    """One row per locked trace x metric: median of its included, finite beat values."""

    locked_by_key = {tuple(_text(row[k]) for k in TRACE_KEY): row for row in locked.to_dict("records")}
    included = beats[_true(beats.included_for_confirmatory)]
    groups: dict[tuple, list[tuple[float, str]]] = defaultdict(list)
    for row in included.to_dict("records"):
        key = tuple(_text(row[k]) for k in TRACE_KEY)
        if key not in locked_by_key:
            continue
        try:
            value = float(row["metric_value"])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            groups[(key, _text(row["metric_name"]))].append((value, _text(row.get("unit"))))
    output = []
    for (key, metric), values_and_units in sorted(groups.items()):
        trace = locked_by_key[key]
        values = np.asarray([item[0] for item in values_and_units], dtype=float)
        q25, q75 = np.percentile(values, [25, 75])
        output.append({
            "cohort": cohort, "analysis_id": cohort, "observation_id": _observation_id((*key, "all", metric)),
            "recording_id": key[0], "analysis_window_id": key[2], "preparation_id": _text(trace["preparation_id"]),
            "session_id": _text(trace["session_id"]), "acquisition_date": _text(trace["acquisition_date"]),
            "identity_status": "confirmed", "group": _text(trace["group"]), "condition": _text(trace["condition"]),
            "dose_value": _dose(trace["dose_value"]), "dose_unit": _text(trace.get("dose_unit")),
            "dose_source": _text(trace.get("dose_source")), "channel": _text(trace["channel"]),
            "protocol": _text(trace["protocol"]), "confirmed_frequency_hz": float(trace["nominal_frequency_hz"]),
            "frequency_source": "nominal_stimulation_frequency_not_optical_frequency",
            "rhythm_group": "uniform", "beat_stratum": "all", "metric_name": metric,
            "metric_value": float(np.median(values)),
            "unit": next((unit for _, unit in values_and_units if unit), ""),
            "n_beats_total": len(values), "n_beats_resolved": len(values), "dispersion_iqr": float(q75 - q25),
            "qc_eligible": True, "included": True, "final_cohort_locked": True,
        })
    return output


def select_dose_scheme(rows: Iterable[Mapping[str, object]], scheme: Mapping, treatment: str) -> list[dict]:
    """Every non-treatment row plus the treatment rows whose dose belongs to ``scheme`` (no doses = all)."""

    wanted = {float(d) for d in (scheme.get("doses") or ())}
    output = []
    for row in rows:
        if str(row.get("condition", "")) != treatment:
            output.append(dict(row))
            continue
        try:
            dose = float(row.get("dose_value"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise ValueError(f"{treatment} without a normalised dose: {row.get('recording_id')}") from None
        if not wanted or dose in wanted:
            output.append(dict(row))
    return output


def _confounding_adjusted(rows: Iterable[Mapping], confounded: bool, names: Mapping[str, str]) -> list[dict]:
    output = []
    for source in rows:
        row = dict(source)
        if confounded and row.get("contrast_type") in {names["group"], names["delta"]}:
            row["analysis_status"] = (
                "descriptive_only_small_n_and_group_session_confounded"
                if row.get("analysis_status") == "descriptive_only_small_n"
                else "associational_only_group_session_confounded")
        output.append(row)
    return output


def analyse_scheme(cohort: str, scheme: Mapping, rows: list[dict], *, groups, conditions, policy: Policy,
                   environment: str) -> dict[str, list[dict]]:
    treatment = conditions[1]
    subset = select_dose_scheme(rows, scheme, treatment)
    preparation = [row.as_dict() for row in aggregate_preparations(subset)]
    pairs = [row.as_dict() for row in build_pairs(preparation, conditions)]
    issues = audit_design(preparation)
    confounded = any(issue.code == "group_session_complete_confounding" for issue in issues)
    names = contrast_names(groups, conditions)
    comparisons = _confounding_adjusted([row.as_dict() for row in build_comparisons(
        preparation, pairs, analysis_id=f"{treatment}_{scheme['name']}_{cohort}", environment_hash=environment,
        groups=groups, conditions=conditions, policy=policy)], confounded, names)
    tag = {"cohort": cohort, "dose_scheme": scheme["name"]}
    return {
        "preparation_metrics": [tag | row for row in preparation],
        "condition_pairs": [tag | row for row in pairs],
        "contrasts": [tag | row for row in comparisons],
        "design_issues": [tag | issue.as_dict() for issue in issues],
    }


def add_multiplicity(contrasts: pd.DataFrame, study: Study, policy: Policy, table: str = "contrasts") -> pd.DataFrame:
    """Metric role, scheme role and the METRIC family rule; a descriptive scheme repeats the
    base-condition contrasts of the main scheme, so those rows are dropped there, and it gets no q."""

    names = contrast_names(study.groups, study.conditions)
    base = study.conditions[0]
    reference, test = study.groups
    role = {s["name"]: s["label"] for s in study.dose_schemes}
    kinds = study.channel_kinds
    channel_of = {name: channel for channel, _, name in study.cohorts}
    frames = []
    for (cohort, scheme), c in contrasts.groupby(["cohort", "dose_scheme"], sort=False):
        c = c.copy()
        if scheme in policy.descriptive_schemes:
            c = c[c.condition != base]
        kind = kinds[channel_of[cohort]]
        primary, sensitivity = study.primary_metric(kind), study.sensitivity_metrics(kind)
        c["metric_role"] = np.where(c.outcome.eq(primary), "primary",
                                    np.where(c.outcome.isin(sensitivity), "sensitivity", "secondary"))
        c["scheme_role"] = role[scheme]
        c["paired_group"] = np.where(c.contrast_type.eq(names["paired"]),
                                     np.where(c.n_reference > 0, reference, test), "")
        frames.append(c)
    c = pd.concat(frames, ignore_index=True)
    return apply_family_rule(c, table=table, metric=c.outcome, p_col="p_value", scheme=c.dose_scheme,
                             primary=c.metric_role.eq("primary"), policy=policy,
                             n=contrast_n(c, names["paired"]))


def contrast_tables(study: Study, cohorts: Mapping, policy: Policy) -> dict[str, pd.DataFrame]:
    tables: dict[str, list[dict]] = defaultdict(list)
    environment = environment_hash()
    for name, (_, _, locked, beats) in cohorts.items():
        rows = recording_metrics(name, locked, beats)
        tables["recording_metrics"] += rows
        for scheme in study.dose_schemes:
            for table, values in analyse_scheme(name, scheme, rows, groups=study.groups, conditions=study.conditions,
                                                policy=policy, environment=environment).items():
                tables[table] += values
    frames = {name: pd.DataFrame(values) for name, values in tables.items()}
    for name in ("recording_metrics", "preparation_metrics", "condition_pairs", "contrasts", "design_issues"):
        frames.setdefault(name, pd.DataFrame())
    if not frames["contrasts"].empty:
        frames["contrasts"] = add_multiplicity(frames["contrasts"], study, policy)
    return frames


# --- 7c: beat values, physical amplitude and descriptive summaries --------------------------------------------------

def dose_label(recordings: pd.DataFrame, treatment: str, default: float | None) -> pd.Series:
    """'' for the base condition, the dose as text for the treatment (no dose: the default dose)."""

    dose = pd.to_numeric(recordings.dose_value, errors="coerce")
    if default is not None:
        dose = dose.fillna(float(default))
    text = dose.map(lambda v: "" if pd.isna(v) else f"{v:g}")
    return pd.Series(np.where(recordings.condition.eq(treatment), text, ""), index=recordings.index)


def locked_beats(recordings: pd.DataFrame, beats: pd.DataFrame, channel: str) -> pd.DataFrame:
    traces = recordings.drop_duplicates(["recording_id", "analysis_window_id"])[
        ["recording_id", "analysis_window_id", "preparation_id"]]
    b = beats[beats.channel.eq(channel) & beats.included_for_confirmatory.astype(str).str.lower().eq("true")]
    b = b.merge(traces, on=["recording_id", "analysis_window_id"], how="inner")
    b = b.drop_duplicates(["recording_id", "analysis_window_id", "beat_index", "metric_name"])
    return b[["recording_id", "analysis_window_id", "beat_index", "metric_name", "metric_value", "unit"]]


def physical_amplitude(channel: str, keys: pd.DataFrame, beat_times: pd.DataFrame, raw_values: Mapping) -> pd.DataFrame:
    """F0, dF and dF/F0 per beat from the raw trace of the sample (no background subtraction).

    F0 = mean of +-1 frame around the detected rest (trough); peak = maximum
    within +-2 frames of the detected peak; dF = peak - F0.
    """

    times = beat_times[beat_times.channel.eq(channel)]
    times = keys.merge(times, on=["recording_id", "analysis_window_id", "beat_index"], how="inner")
    times = times.dropna(subset=["peak_time_ms", "trough_time_ms"])
    rows = []
    for recording_id, group in times.groupby("recording_id"):
        if (recording_id, channel) not in raw_values:
            continue
        x, dt = raw_values[(recording_id, channel)]
        dt = float(dt)
        offset = group.event_frame_trace * dt - group.event_time_ms
        trough = np.clip(((group.trough_time_ms + offset) / dt).round().astype(int).to_numpy(), 1, len(x) - 2)
        peak = np.clip(((group.peak_time_ms + offset) / dt).round().astype(int).to_numpy(), 2, len(x) - 3)
        f0 = np.array([x[i - 1:i + 2].mean() for i in trough])
        top = np.array([x[i - 2:i + 3].max() for i in peak])
        for (_, row), rest, maximum in zip(group.iterrows(), f0, top):
            window, beat = row.analysis_window_id, row.beat_index
            rows += [(recording_id, window, beat, "F0", rest), (recording_id, window, beat, "dF", maximum - rest),
                     (recording_id, window, beat, "dF_F0", (maximum - rest) / rest if rest else np.nan)]
    return pd.DataFrame(rows, columns=["recording_id", "analysis_window_id", "beat_index", "metric_name", "metric_value"])


def recording_amplitude(amplitude: pd.DataFrame) -> pd.DataFrame:
    """Median F0, dF, dF/F0 per trace and F0 drift between the last and first 3 beats (needs >= 6 beats)."""

    rows = []
    for (recording_id, window), group in amplitude.groupby(["recording_id", "analysis_window_id"]):
        group = group.sort_values("beat_index")
        values = {m: group[group.metric_name.eq(m)].metric_value for m in AMPLITUDE_METRICS}
        f0 = values["F0"].to_numpy()
        drift = (np.median(f0[-3:]) - np.median(f0[:3])) / np.median(f0[:3]) * 100 if len(f0) >= 6 else np.nan
        for metric, value in [(m, values[m].median()) for m in AMPLITUDE_METRICS] + [(DRIFT_METRIC, drift)]:
            rows.append({"recording_id": recording_id, "analysis_window_id": window, "metric_name": metric,
                         "metric_value": value, "n_beats_amplitude": len(f0)})
    return pd.DataFrame(rows, columns=["recording_id", "analysis_window_id", "metric_name", "metric_value",
                                       "n_beats_amplitude"])


def preparation_summary(recordings: pd.DataFrame) -> pd.DataFrame:
    return recordings.groupby([*PREPARATION_KEYS, "metric_name"], dropna=False).agg(
        metric_value=("metric_value", "median"), n_recordings=("recording_id", "nunique"),
        recording_ids=("recording_id", lambda s: ";".join(sorted(s))),
    ).reset_index()


def group_summary(preparations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in preparations.groupby([*GROUP_KEYS, "metric_name"], dropna=False):
        v = group.metric_value.dropna()
        rows.append(dict(zip([*GROUP_KEYS, "metric_name"], key)) | {
            "n_preparations": v.size, "n_recordings": int(group.n_recordings.sum()),
            "n_dates": group.acquisition_date.nunique(), "median": v.median(), "q25": v.quantile(.25),
            "q75": v.quantile(.75), "min": v.min(), "max": v.max(), "mean": v.mean(),
            "sd": v.std(ddof=1) if v.size > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def coverage(preparations: pd.DataFrame, primary: str) -> pd.DataFrame:
    return preparations[preparations.metric_name.eq(primary)].groupby(GROUP_KEYS, dropna=False).agg(
        n_preparations=("preparation_id", "nunique"), n_recordings=("n_recordings", "sum"),
        dates=("acquisition_date", lambda s: ";".join(sorted(set(s)))),
    ).reset_index()


def descriptive(cohort: str, channel: str, primary: str, recording_metrics: pd.DataFrame, beats: pd.DataFrame,
                beat_times: pd.DataFrame, raw_values: Mapping, treatment: str, default_dose) -> dict[str, pd.DataFrame]:
    rec = recording_metrics.copy()
    rec["dose"] = dose_label(rec, treatment, default_dose)
    values = locked_beats(rec, beats, channel)
    check = values.groupby(["recording_id", "analysis_window_id", "metric_name"]).metric_value.median()
    reference = rec.set_index(["recording_id", "analysis_window_id", "metric_name"]).metric_value
    joined = pd.concat([check.rename("beats"), reference.rename("recording")], axis=1, join="inner")
    if len(joined) != len(rec) or not np.allclose(joined.beats, joined.recording):
        raise ValueError(f"{cohort}: beat medians do not reproduce the recording values")
    keys = values.drop_duplicates(["recording_id", "analysis_window_id", "beat_index"])[
        ["recording_id", "analysis_window_id", "beat_index"]]
    amplitude = physical_amplitude(channel, keys, beat_times, raw_values)
    per_trace = recording_amplitude(amplitude)
    base = rec.drop_duplicates(["recording_id", "analysis_window_id"]).drop(
        columns=["metric_name", "metric_value", "unit", "observation_id"], errors="ignore")
    extended = pd.concat([rec, per_trace.merge(base, on=["recording_id", "analysis_window_id"], how="left")],
                         ignore_index=True)
    beat_values = pd.concat([values, amplitude.assign(unit="")], ignore_index=True)
    beat_values = beat_values.merge(base[["recording_id", "analysis_window_id", *PREPARATION_KEYS]],
                                    on=["recording_id", "analysis_window_id"], how="left")
    preparations = preparation_summary(extended)
    if int(preparations.drop_duplicates(PREPARATION_KEYS).n_recordings.sum()) != rec.drop_duplicates(
            ["recording_id", "analysis_window_id"]).shape[0]:
        raise ValueError(f"{cohort}: preparations do not add up to the recordings")
    tag = {"cohort": cohort}
    return {
        "beat_values": beat_values.assign(**tag), "recording_values": extended.assign(**tag),
        "preparation_values": preparations.assign(**tag),
        "group_summary": group_summary(preparations).assign(**tag),
        "coverage": coverage(preparations, primary).assign(**tag),
    }


# --- report tables --------------------------------------------------------------------------------------------------

def date_offsets(preparation_metrics: pd.DataFrame, scheme: str, primary_of: Mapping[str, str]) -> pd.DataFrame:
    """Relative deviation of each acquisition date from the median of its stratum, in the primary metric."""

    frames = []
    sub_all = preparation_metrics[preparation_metrics.dose_scheme.eq(scheme)]
    for cohort, group in sub_all.groupby("cohort"):
        metric = primary_of[cohort]
        sub = group[group.metric_name.eq(metric)].copy()
        if sub.empty:
            continue
        sub["acquisition_date"] = sub.acquisition_dates.map(lambda d: ";".join(d) if isinstance(d, tuple) else str(d))
        stratum = sub.groupby(["group", "condition", "confirmed_frequency_hz"]).metric_value.transform("median")
        sub["relative_deviation"] = sub.metric_value / stratum - 1
        frames.append(sub.groupby(["group", "acquisition_date"]).agg(
            n_preparations=("preparation_id", "nunique"), n_cells=("metric_value", "size"),
            median_relative_deviation=("relative_deviation", "median"),
            fraction_cells_above_stratum_median=("relative_deviation", lambda s: (s > 0).mean()),
        ).reset_index().assign(cohort=cohort, metric_name=metric))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def condition_pair_summary(pairs: pd.DataFrame, study: Study, policy: Policy) -> pd.DataFrame:
    """Per cohort x metric x group x frequency x non-descriptive scheme: n pairs, medians, delta quartiles, n up/down."""

    if pairs.empty:
        return pd.DataFrame()
    keys = ["cohort", "metric_name", "group", "confirmed_frequency_hz"]
    kinds = study.channel_kinds
    rows = []
    for scheme in [s["name"] for s in study.dose_schemes if s["name"] not in policy.descriptive_schemes]:
        frames = []
        for cohort in sorted(pairs.cohort.unique()):
            sub = pairs[pairs.cohort.eq(cohort)]
            prefix = DURATION_PREFIX[kinds[sub.channel.iloc[0]]]
            keep = [*(f"{prefix}{level}" for level in DURATION_LEVELS), "DI", "tau", "rise_time"]
            frames.append(sub[sub.dose_scheme.eq(scheme) & sub.metric_name.isin(keep)])
        for key, g in pd.concat(frames, ignore_index=True).groupby(keys):
            delta = g.delta
            rows.append(dict(zip(keys, key)) | {
                "scheme": f"pairs_{scheme}", "n_pairs": delta.size, "median_reference": g.reference_value.median(),
                "median_treatment": g.treatment_value.median(), "median_delta": delta.median(),
                "q25_delta": delta.quantile(.25), "q75_delta": delta.quantile(.75),
                "n_increase": int((delta > 0).sum()), "n_decrease": int((delta < 0).sum())})
    return pd.DataFrame(rows)


def preparation_report_values(study: Study, status: pd.DataFrame, recording_values: pd.DataFrame) -> pd.DataFrame:
    """Median primary value of the included base-condition recordings of each preparation (report table)."""

    report = study.experiment["report"]
    kind = report["preparation_table_kind"]
    frequencies = [float(f) for f in report["preparation_table_frequencies_hz"]]
    kinds = study.channel_kinds
    locked = status[status.status.eq("locked")]
    values = []
    for channel in study.channels:
        metric = study.primary_metric(kinds[channel])
        x = recording_values[recording_values.channel.eq(channel) & recording_values.metric_name.eq(metric)]
        values.append(x[["recording_id", "metric_value"]].assign(channel=channel))
    merged = locked.merge(pd.concat(values), on=["recording_id", "channel"], how="left")
    merged = merged[merged.channel.map(kinds).eq(kind) & merged.condition.eq(study.conditions[0])
                    & merged.nominal_frequency_hz.isin(frequencies)].copy()
    out = (merged.groupby(["preparation_id", "protocol", "nominal_frequency_hz"])
           .agg(n_values=("metric_value", "count"), median_value=("metric_value", "median")).reset_index())
    metrics = sorted({study.primary_metric(kinds[c]) for c in study.channels if kinds[c] == kind})
    out["metric_name"] = metrics[0] if len(metrics) == 1 else ";".join(metrics)
    out["value_kind"] = f"median_of_included_{study.conditions[0]}_recordings"
    return out


def leave_one_out_summary(table: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per contrast and drop kind: q range over the drops and how many keep q below the report threshold."""

    if table.empty:
        return pd.DataFrame()
    keys = ["table", "family", "cohort", "dose_scheme", "contrast_id", "contrast_type", "outcome",
            "confirmed_frequency_hz", "condition", "paired_group", "full_p_value", "full_q_family", "drop_kind"]
    return table.groupby([k for k in keys if k in table], dropna=False).agg(
        n_drops=("dropped", "size"), q_min=("q_family", "min"), q_max=("q_family", "max"),
        n_drops_q_below_report=("q_family", lambda s: int((s < threshold).sum()))).reset_index()


# --- stage ----------------------------------------------------------------------------------------------------------

def policy_of(study: Study) -> Policy:
    return Policy.from_experiment(study.experiment, study.main_scheme, study.descriptive_schemes)


def build_statistics(study: Study, stage5: Path, stage6: Path, destination: Path, raw_values: Mapping) -> dict[str, int]:
    policy = policy_of(study)
    traces = read_table(stage6 / "traces.csv")
    beats = read_table(stage5 / "beat_metrics.csv")
    beat_times = read_table(stage5 / "beat_times.csv")
    status = read_table(stage6 / "recording_channels.csv")
    kinds = study.channel_kinds
    locked, in_scope = {}, {}
    for channel, protocol, name in study.cohorts:
        cohort_beats = beats[beats.channel.eq(channel) & beats.protocol.eq(protocol)]
        cohort_traces = traces[traces.cohort.eq(name)]
        locked[name] = (channel, kinds[channel], cohort_traces[_true(cohort_traces.locked)], cohort_beats)
        in_scope[name] = (channel, kinds[channel], cohort_traces, cohort_beats)

    tables = contrast_tables(study, locked, policy)
    descriptive_doses = {}
    for scheme in study.dose_schemes:
        if scheme["name"] in policy.descriptive_schemes:
            for dose in scheme.get("doses") or ():
                descriptive_doses[f"{float(dose):g}"] = scheme["name"]
    tables.update(rhythm_stats.run(
        in_scope, groups=study.groups, conditions=study.conditions, policy=policy, descriptive_doses=descriptive_doses,
        prefixes=DURATION_PREFIX, caution=tuple(study.experiment["rhythm"]["caution_codes"]),
        caution_broad=tuple(study.experiment["rhythm"]["caution_codes_broad"])))
    recording = tables["recording_metrics"]
    parts: dict[str, list[pd.DataFrame]] = {}
    default_dose = study.experiment["doses"]["default"]
    for name, (channel, kind, _, cohort_beats) in locked.items():
        if recording.empty or not recording.cohort.eq(name).any():
            continue
        result = descriptive(name, channel, study.primary_metric(kind), recording[recording.cohort.eq(name)],
                             cohort_beats, beat_times, raw_values, study.conditions[1], default_dose)
        for table, frame in result.items():
            parts.setdefault(table, []).append(frame)
    for table in ("beat_values", "recording_values", "preparation_values", "group_summary", "coverage"):
        tables[table] = pd.concat(parts[table], ignore_index=True) if table in parts else pd.DataFrame()
    primary_of = {name: study.primary_metric(kind) for name, (_, kind, _, _) in locked.items()}
    pooled = next((s["name"] for s in study.dose_schemes if not s.get("doses")), study.main_scheme)
    if not tables["preparation_metrics"].empty:
        tables["date_offsets"] = date_offsets(tables["preparation_metrics"], pooled, primary_of)
        tables["leave_one_out"] = leave_one_out(
            tables["contrasts"], tables["preparation_metrics"], tables["condition_pairs"], policy=policy,
            groups=study.groups, names=contrast_names(study.groups, study.conditions))
    else:
        tables["date_offsets"] = tables["leave_one_out"] = pd.DataFrame()

    destination.mkdir(parents=True, exist_ok=False)
    for table, frame in tables.items():
        frame.to_csv(destination / f"{table}.csv", index=False)

    def reread(name: str) -> pd.DataFrame:  # the report tables are computed from the CSVs, as they are read back
        path = destination / f"{name}.csv"
        if path.stat().st_size <= 1:
            return pd.DataFrame()
        return read_table(path, dtype={"dose": str})

    report = {
        "condition_pair_summary": condition_pair_summary(reread("condition_pairs"), study, policy),
        "report_values": preparation_report_values(study, status, reread("recording_values"))
        if not tables["recording_values"].empty else pd.DataFrame(),
        "leave_one_out_summary": leave_one_out_summary(reread("leave_one_out"),
                                                       float(study.experiment["statistics"]["leave_one_out_report_q"])),
    }
    for table, frame in report.items():
        frame.to_csv(destination / f"{table}.csv", index=False)
    counts = {table: len(frame) for table, frame in {**tables, **report}.items()}
    (destination / "summary.json").write_text(json.dumps({
        "stage": "statistics", "row_counts": counts,
        "policy": {k: (list(v) if isinstance(v, tuple) else v) for k, v in policy.__dict__.items()},
    }, indent=1) + "\n", encoding="utf-8")
    return counts
