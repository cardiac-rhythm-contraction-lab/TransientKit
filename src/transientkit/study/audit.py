"""``audit.json``: what the study stages hold that ``series/`` and ``statistics/`` do not.

One file, organised by series and channel rather than by stage. Every value of the stage tables is either here or
in a series folder (``beats.csv``, ``summary.csv``, ``summary.json``) or in ``statistics/``; nothing is written twice.
``dev/validation/study_audit_check.py`` proves it on a run with ``stage_folders=True``.

Layout (see ``docs/outputs.md``):

* ``study``: the experiment as read (``experiment.yaml``), the parameters and configuration hash of each kind, the
  versions, the SHA-256 of every file in ``decisions/``, the study warnings, the stage counts and summaries, and
  the reviewed analysis windows (``03_qc/trace_windows``);
* ``series.<series>.<trace>``: per stage table of one row per trace (``01_traces/traces``, ``03_qc/traces``,
  ``03_qc/trace_eligibility``, ``04_cohorts/traces``, ...) the columns whose value is not the same-named column
  of the trace's ``summary.csv`` row (QC, capture phenotype, transient detectability, paced event recovery, QC
  assertions, cohort, lock, rhythm window details); ``beats``: the beats included in the statistics and active for
  rhythm, for the primary metric and, per other metric, only where they differ, and the QC reason of a beat x
  metric where it differs from the measured one, and the per-beat values computed by the statistics stage only
  (``statistics_only_beat_values``: F0, dF, dF/F0) and the design of the trace as the statistics use it where it is
  not the ``summary.csv`` value (``statistics_design``: the frequency stratum, say); ``series.<series>._recording``: the design rows of the series
  (``03_qc/recordings``, ``04_cohorts/condition_corrections_applied``);
* ``statistics_detail``: the statistics tables not in ``statistics/`` (recording values and metrics, preparation
  metrics, condition pairs, leave-one-out, rhythm cells, prevalence and tests, coverage, date offsets, design
  issues, report values), each as ``{"columns": [...], "rows": [[...], ...]}``;
* ``failures``: traces whose measurement failed.

JSON types only: numbers, text, true/false and null (never NaN).
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from ..page_style import is_missing
from .design import Study
from .series import series_folder, trace_label
from .tables import read_table

PER_TRACE = ("01_traces/traces", "02_measurements/rhythm_windows", "02_measurements/signal_quality",
             "02_measurements/trace_metric_quality", "02_measurements/transient_detectability",
             "02_measurements/paced_event_recovery", "02_measurements/qc_assertions", "02_measurements/failures",
             "03_qc/capture_phenotypes", "03_qc/trace_eligibility", "03_qc/traces", "03_qc/manual_exclusions",
             "04_cohorts/traces", "04_cohorts/recording_channels", "05_statistics/rhythm_traces")
PER_RECORDING = ("03_qc/recordings", "04_cohorts/condition_corrections_applied")
IN_SERIES_BEATS = ("02_measurements/beats", "02_measurements/events", "02_measurements/beat_metrics",
                   "03_qc/beat_times", "05_statistics/beat_values")
IN_STATISTICS = {"05_statistics/contrasts": "statistics.csv", "05_statistics/preparation_values": "values.csv",
                 "05_statistics/group_summary": "group_summary.csv"}
QC_BEATS = "03_qc/beat_metrics"
STUDY_TABLES = ("03_qc/trace_windows",)
IDENTITY = ("recording_id", "channel", "analysis_window_id")
# design columns of 05_statistics/beat_values and the summary.csv column holding the same thing
BEAT_VALUES_DESIGN = {"group": "group", "condition": "condition", "preparation_id": "preparation",
                      "acquisition_date": "date", "confirmed_frequency_hz": "confirmed_frequency_hz"}


def value(v):
    """A JSON-native copy of a table cell (NaN and missing become null)."""

    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if v is None or is_missing(v):
        return None
    return v if isinstance(v, (str, int)) else str(v)


def same(a, b) -> bool:
    """The rule shared with the check: two cells hold the same value (both missing, equal numbers or equal text)."""

    a, b = value(a), value(b)
    if a is None or b is None:
        return a is None and b is None or (a == "" and b is None) or (a is None and b == "")
    if isinstance(a, bool) or isinstance(b, bool):
        return str(a).casefold() == str(b).casefold()
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def stage_table(work: Path, name: str) -> pd.DataFrame:
    path = work / f"{name}.csv"
    if not path.is_file() or path.stat().st_size <= 1:
        return pd.DataFrame()
    frame = read_table(path, dtype={"dose": str})
    for column in IDENTITY:
        if column in frame:
            frame[column] = frame[column].fillna("").astype(str)
    return frame


def compact(frame: pd.DataFrame) -> dict:
    return {"columns": [str(c) for c in frame.columns],
            "rows": [[value(v) for v in row] for row in frame.itertuples(index=False, name=None)]}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict:
    from .. import __version__

    out = {"transientkit": __version__, "python": platform.python_version()}
    for module in ("numpy", "pandas", "scipy", "matplotlib"):
        try:
            out[module] = __import__(module).__version__
        except Exception:  # pragma: no cover
            out[module] = None
    return out


def build_audit(study: Study, work: Path, summary_rows: list[dict], counts: dict, config=None) -> dict:
    """The audit document (see the module docstring). ``summary_rows``: every series ``summary.csv`` row."""

    from ..config import load_config

    summary = {}
    for row in summary_rows:
        summary[(row["series"], row["channel"])] = row
    series: dict[str, dict] = {}

    def node(recording: str, label: str) -> dict:
        return series.setdefault(series_folder(recording), {}).setdefault(label, {})

    for name in PER_TRACE:
        frame = stage_table(work, name)
        if frame.empty:
            continue
        for row in frame.to_dict("records"):
            recording = str(row["recording_id"])
            label = trace_label(str(row["channel"]), str(row.get("analysis_window_id") or ""))
            reference = summary.get((recording, label), {})
            kept = {k: value(v) for k, v in row.items()
                    if k not in IDENTITY and not (k in reference and same(v, reference[k]))}
            target = node(recording, label)
            if name in target:  # several rows per trace (QC assertions)
                if not isinstance(target[name], list):
                    target[name] = [target[name]]
                target[name].append(kept)
            else:
                target[name] = [kept] if name == "02_measurements/qc_assertions" else kept
    for name in PER_RECORDING:
        frame = stage_table(work, name)
        if frame.empty:
            continue
        for row in frame.to_dict("records"):
            target = series.setdefault(series_folder(str(row["recording_id"])), {}).setdefault("_recording", {})
            target.setdefault(name, []).append({k: value(v) for k, v in row.items() if k != "recording_id"})

    # beats: inclusion per metric, the QC reason where it differs from the measured one
    measured = stage_table(work, "02_measurements/beat_metrics")
    qc = stage_table(work, QC_BEATS)
    if not qc.empty:
        key = ["recording_id", "channel", "analysis_window_id", "beat_index", "metric_name"]
        reasons = measured.set_index(key).measurement_reason if not measured.empty else pd.Series(dtype=object)
        for (recording, channel, window), group in qc.groupby(["recording_id", "channel", "analysis_window_id"],
                                                              sort=False):
            kind = str(group.kind.iloc[0])
            primary = study.primary_metric(kind)
            out: dict = {"primary_metric": primary}
            for column, name in (("included_for_confirmatory", "included_in_statistics"),
                                 ("active_for_rhythm_analysis", "active_for_rhythm")):
                lists = {m: sorted(int(float(b)) for b, f in zip(g.beat_index, g[column]) if same(f, True))
                         for m, g in group.groupby("metric_name", sort=False)}
                base = lists.get(primary, [])
                out[name] = {"primary": base,
                             "other_metrics_where_different": {m: v for m, v in lists.items() if m != primary and v != base}}
            differ = {}
            for row in group.itertuples(index=False):
                k = (recording, channel, window, row.beat_index, row.metric_name)
                before = reasons.get(k) if len(reasons) else None
                if not same(row.measurement_reason, before):
                    differ.setdefault(str(row.metric_name), {})[str(int(float(row.beat_index)))] = value(row.measurement_reason)
            out["qc_measurement_reason_where_different"] = differ
            node(recording, trace_label(channel, window)).setdefault("beats", {}).update(out)

    # beat values computed by the statistics stage only (not measured per beat: F0, dF, dF_F0)
    values = stage_table(work, "05_statistics/beat_values")
    if not values.empty:
        cohorts = stage_table(work, "04_cohorts/traces")
        channel_of = {(str(r["recording_id"]), str(r["analysis_window_id"]), str(r["cohort"])): str(r["channel"])
                      for r in cohorts.to_dict("records")}
        known = set()
        if not measured.empty:
            known = set(zip(measured.recording_id, measured.channel, measured.analysis_window_id, measured.metric_name))
        for row in values.to_dict("records"):
            recording, window = str(row["recording_id"]), str(row["analysis_window_id"])
            channel = channel_of.get((recording, window, str(row["cohort"])))
            if channel is None:
                continue
            label = trace_label(channel, window)
            # the design of the trace as the statistics use it, where it is not the summary.csv value (the
            # frequency stratum, say: 3.0 for a confirmed 3.003 Hz)
            reference = summary.get((recording, label), {})
            for column, other in BEAT_VALUES_DESIGN.items():
                if not same(row[column], reference.get(other)):
                    design = node(recording, label).setdefault("beats", {}).setdefault("statistics_design", {})
                    design[column] = value(row[column])
            if (recording, channel, window, row["metric_name"]) in known:
                continue
            beats = node(recording, label).setdefault("beats", {})
            beats.setdefault("statistics_only_beat_values", {}).setdefault(str(row["metric_name"]), {})[
                str(int(float(row["beat_index"])))] = value(row["metric_value"])

    detail = {}
    for path in sorted((work / "05_statistics").glob("*.csv")):
        name = f"05_statistics/{path.stem}"
        if name in IN_STATISTICS or name in PER_TRACE or name in IN_SERIES_BEATS:
            continue
        detail[path.stem] = compact(stage_table(work, name))
    stage_summaries = {}
    for stage in ("03_qc", "04_cohorts", "05_statistics"):
        path = work / stage / "summary.json"
        if path.is_file():
            stage_summaries[stage] = json.loads(path.read_text(encoding="utf-8"))
    decisions = study.folder / "decisions"
    configs = {kind: load_config(kind, config) for kind in ("voltage", "calcium")}
    failures = stage_table(work, "02_measurements/failures")
    return _json({
        "study": {
            "folder": str(study.folder), "experiment": study.experiment, "warnings": list(study.warnings),
            "versions": _versions(),
            "parameters": {kind: c.parameters for kind, c in configs.items()},
            "config_hash": {kind: c.config_hash for kind, c in configs.items()},
            "decisions_sha256": {p.name: _sha256(p) for p in sorted(decisions.glob("*")) if p.is_file()}
            if decisions.is_dir() else {},
            "samples_sha256": _sha256(study.folder / "samples.csv") if (study.folder / "samples.csv").is_file() else None,
            "stage_counts": counts, "stage_summaries": stage_summaries,
            **{name.replace("/", "_"): compact(stage_table(work, name)) for name in STUDY_TABLES},
        },
        "series": series,
        "statistics_detail": detail,
        "failures": compact(failures) if not failures.empty else {"columns": [], "rows": []},
    })


def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return value(obj) if not isinstance(obj, (dict, list)) else obj


def write_audit(path: Path, study: Study, work: Path, summary_rows: list[dict], counts: dict, config=None,
                regions: dict | None = None) -> Path:
    """``audit.json``. With region analyses (``regions``: per recording what ``study.regions.write_regions`` did) it
    also has ``regions``: the options, the reference recording of each preparation and how it was chosen, and per
    recording its region folders, hotspots and notes."""

    import re

    document = build_audit(study, work, summary_rows, counts, config)
    if regions is not None:
        document["regions"] = _regions_audit(study, regions)
    text = json.dumps(document, indent=1, allow_nan=False)
    # arrays of plain values (table rows, beat lists) on one line; JSON strings hold no raw newline, so only the
    # layout changes
    text = re.sub(r"\[\n\s*([^\[\]{}]*?)\n\s*\]", lambda m: "[" + re.sub(r"\n\s*", " ", m.group(1)) + "]", text)
    Path(path).write_text(text + "\n", encoding="utf-8")
    return Path(path)


def _regions_audit(study: Study, regions: dict) -> dict:
    options = study.regions
    references = {}
    for record in regions.values():
        h = record.get("hotspots")
        if h and h.get("role") == "reference":
            references[h["preparation"]] = {"reference_series": h["reference_series"], "source": h["source"]}
        elif h:
            references.setdefault(h["preparation"], {"reference_series": h["reference_series"],
                                                     "source": h["source"]})
    return {"options": {"layers": options.layers, "n_layers": options.n_layers,
                        "edge_exclusion_um": options.edge_exclusion_um, "direction": options.direction,
                        "angle_deg": options.angle_deg, "hotspots": options.hotspots},
            "references": references, "series": regions}
