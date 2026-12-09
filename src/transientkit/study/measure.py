"""Measurements: every trace of the study measured with ``measure_trace``.

The samples' own traces are measured first, then the windows; within each
batch voltage traces come before calcium traces, so a calcium trace can use
the event times of the voltage trace of the same recording as its reference
(for windows: the last voltage window measured of that recording). Beat
exclusions and the rhythm class of reviewed windows come from ``decisions/``.

Tables (one row per trace, event, beat or beat x metric, each with
``recording_id``, ``channel``, ``kind``, ``analysis_window_id``, ``protocol``):
``events``, ``beats``, ``beat_metrics``, ``rhythm_windows``,
``signal_quality``, ``qc_assertions``, ``transient_detectability``,
``trace_metric_quality``, ``paced_event_recovery`` and ``failures``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..api import measure_trace
from ..config import load_config
from .design import Study
from .traces import Trace

TABLES = {
    "events": "events", "beats": "beats", "beat_metrics": "beat_metrics", "rhythm_windows": "rhythm",
    "signal_quality": "signal_quality", "qc_assertions": "qc", "transient_detectability": "detectability",
    "trace_metric_quality": "metric_quality", "paced_event_recovery": "recovery",
}
ID_COLUMNS = ["recording_id", "channel", "kind", "analysis_window_id", "protocol"]


def _pulses(study: Study, sample: dict) -> np.ndarray | None:
    if not sample["pulses"]:
        return None
    from ..readers import pulses_from_csv

    path = study.folder / sample["pulses"]
    if path.suffix.casefold() == ".npy":
        return np.asarray(np.load(path), dtype=float)
    return pulses_from_csv(path)


def pulse_times(study: Study) -> dict[str, np.ndarray]:
    """Stimulus pulses per recording (from the first sample row of the recording that names a file)."""

    out: dict[str, np.ndarray] = {}
    for sample in study.samples.to_dict("records"):
        if sample["recording"] in out or not sample["pulses"]:
            continue
        values = _pulses(study, sample)
        if values is not None:
            out[sample["recording"]] = values
    return out


def beat_exclusions(study: Study) -> dict[tuple[str, str, str], dict[int, str]]:
    out: dict[tuple[str, str, str], dict[int, str]] = {}
    for row in study.decisions.records("beat_exclusions"):
        key = (row["recording_id"], row["channel"], row["analysis_window_id"])
        out.setdefault(key, {})[int(float(row["event_frame"]))] = row["reason"]
    return out


def measure_study(study: Study, traces: list[Trace], destination: Path, config=None,
                  progress: Callable[[str], None] | None = None) -> dict[str, int]:
    say = progress or (lambda message: None)
    destination.mkdir(parents=True, exist_ok=False)
    samples = {(s["recording"], s["channel"]): s for s in study.samples.to_dict("records")}
    pulses = pulse_times(study)
    excluded = beat_exclusions(study)
    known = {t.key for t in traces}
    for key in excluded:
        if key not in known:
            raise ValueError(f"decisions/beat_exclusions.csv names a trace that does not exist: {key}")
    configs = {kind: load_config(kind, config) for kind in ("voltage", "calcium")}
    rows: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    failures = []
    for batch in ([t for t in traces if not t.analysis_window_id], [t for t in traces if t.analysis_window_id]):
        ordered = sorted(batch, key=lambda t: (0 if t.kind == "voltage" else 1, t.recording_id))
        references = {}
        for i, trace in enumerate(ordered):
            if i % 100 == 0:
                say(f"Measuring traces {i + 1}-{min(i + 100, len(ordered))} of {len(ordered)} ...")
            sample = samples[(trace.recording_id, trace.channel)]
            nominal = float(sample["frequency_hz"])
            confirmed = float(sample["pacing_frequency_hz"]) if sample["pacing_frequency_hz"] else nominal
            try:
                result = measure_trace(
                    trace.values.astype(float), trace.dt_ms, trace.kind,
                    pulses_ms=pulses.get(trace.recording_id, np.array([])) if trace.recording_id in pulses else None,
                    window=(trace.start, trace.end), time_anchor=(trace.anchor_frame, trace.anchor_time_ms),
                    reference_events=references.get(trace.recording_id) if trace.kind == "calcium" else None,
                    excluded_beats=excluded.get(trace.key), rhythm_override=trace.rhythm_class_override or None,
                    confirmed_frequency_hz=confirmed, nominal_frequency_hz=nominal, config=configs[trace.kind],
                )
            except Exception as error:  # recorded, never hidden
                failures.append({"recording_id": trace.recording_id, "channel": trace.channel, "kind": trace.kind,
                                 "analysis_window_id": trace.analysis_window_id, "protocol": trace.protocol,
                                 "error": f"{type(error).__name__}: {error}"})
                continue
            if trace.kind == "voltage":
                references[trace.recording_id] = result.reference
            ids = {"recording_id": trace.recording_id, "channel": trace.channel, "kind": trace.kind,
                   "analysis_window_id": trace.analysis_window_id, "protocol": trace.protocol}
            for name, field in TABLES.items():
                frame = getattr(result, field)
                if len(frame):
                    frame = frame.drop(columns=[c for c in ("kind",) if c in frame.columns])
                    rows[name].append(pd.concat([pd.DataFrame([ids] * len(frame)), frame.reset_index(drop=True)],
                                                axis=1))
    counts = {}
    for name, frames in rows.items():
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ID_COLUMNS)
        table.to_csv(destination / f"{name}.csv", index=False)
        counts[name] = len(table)
    pd.DataFrame(failures, columns=[*ID_COLUMNS, "error"]).to_csv(destination / "failures.csv", index=False)
    counts["failures"] = len(failures)
    return counts
