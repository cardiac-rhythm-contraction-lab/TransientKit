"""Human decisions of a study, one file per kind in ``<study>/decisions/``.

Every file is optional; a missing file means "no decision of that kind". All
CSVs name a trace by ``recording`` and ``channel`` (as in ``samples.csv``) and,
where it applies, ``window`` (blank = the sample's own trace).

``trace_windows.csv``
    ``recording, channel, window, start_ms, end_ms, repair_terminal_frames,
    rhythm_class, uniform_eligible``. A row with a ``window`` adds a reviewed
    analysis window as its own trace (the sample's own trace is then kept only
    for audit); a row with a blank ``window`` changes the sample's own trace
    instead (its analysed span and/or a terminal-frame repair).
    ``repair_terminal_frames = N`` copies the last valid frame over a detected
    corrupt tail of at most N frames. ``rhythm_class`` replaces the automatic
    rhythm class of the window; ``uniform_eligible`` (true/false) records
    whether the window may enter the uniform primary cohort. Both apply to
    windows only.
``beat_exclusions.csv``
    ``recording, channel, window, event_frame, reason``: beats whose metrics
    are withheld; ``event_frame`` is the detected event frame of the whole trace.
``qc_exclusions.csv``
    ``recording, channel, reason_code, reason``: traces excluded from
    confirmatory QC after visual review (every window of the trace).
``observations.csv``
    ``recording, channel, code, action, rhythm_class, amplitude_reliable,
    uniform_eligible, metric_scope, start_ms, end_ms``: reviewer notes. A
    ``rhythm_class`` sets the manual rhythm class (the last row wins);
    ``amplitude_reliable = false`` withholds amplitude metrics;
    ``uniform_eligible = false`` keeps the trace out of the uniform cohort.
    ``action``: ``exclude_from_all_analysis``, ``exclude_metrics_from_confirmatory``
    (with ``metric_scope = metric;metric``), ``approve_for_confirmatory_despite_qc``,
    ``approved_window_detection``; an action containing ``review`` marks the
    trace as needing review; any other action is recorded only. Rows with
    ``start_ms``/``end_ms`` apply only to the window with those bounds.
``reviews.csv``
    ``recording, channel, window, action, decision, message``: the newest
    pre-lock review of a trace. ``action``: ``approve_uniform_candidate``,
    ``confirm_technical_exclusion`` or ``resolve_detection_review``;
    ``decision``: ``yes``, ``no``, ``review`` or blank. A window without its own
    review takes the review of its sample's own trace.
``inclusions.csv``
    ``recording, channel, window``: traces explicitly approved for the locked
    cohort.
``condition_corrections.csv``
    ``recording, original_condition, corrected_condition, dose, dose_unit,
    correction_id``: approved corrections of a recording's condition.
``transient_detectability_gate.json``
    The lock rule on ``beat_corr_bw``: ``{"rule": {"field": "beat_corr_bw",
    "operator": "min", "expected": 0.75, "effect": "exclude_from_lock",
    "scope": {"cohorts": [...], "rhythm_groups": ["uniform"],
    "nominal_frequency_hz": [...]}}}``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

FILES: dict[str, tuple[str, ...]] = {
    "trace_windows": ("recording", "channel", "window", "start_ms", "end_ms", "repair_terminal_frames",
                      "rhythm_class", "uniform_eligible"),
    "beat_exclusions": ("recording", "channel", "window", "event_frame", "reason"),
    "qc_exclusions": ("recording", "channel", "reason_code", "reason"),
    "observations": ("recording", "channel", "code", "action", "rhythm_class", "amplitude_reliable",
                     "uniform_eligible", "metric_scope", "start_ms", "end_ms"),
    "reviews": ("recording", "channel", "window", "action", "decision", "message"),
    "inclusions": ("recording", "channel", "window"),
    "condition_corrections": ("recording", "original_condition", "corrected_condition", "dose", "dose_unit",
                              "correction_id"),
}
REQUIRED = {
    "trace_windows": ("recording", "channel"), "beat_exclusions": ("recording", "channel", "event_frame"),
    "qc_exclusions": ("recording", "channel"), "observations": ("recording", "channel"),
    "reviews": ("recording", "channel", "action"), "inclusions": ("recording", "channel"),
    "condition_corrections": ("recording", "original_condition", "corrected_condition"),
}
REVIEW_ACTIONS = ("approve_uniform_candidate", "confirm_technical_exclusion", "resolve_detection_review")
REVIEW_DECISIONS = ("yes", "no", "review", "")
GATE_FILE = "transient_detectability_gate.json"


class DecisionError(ValueError):
    pass


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


@dataclass
class Decisions:
    """Every decision table (DataFrames of text, internal column names) and the gate rule."""

    trace_windows: pd.DataFrame = field(default_factory=pd.DataFrame)
    beat_exclusions: pd.DataFrame = field(default_factory=pd.DataFrame)
    qc_exclusions: pd.DataFrame = field(default_factory=pd.DataFrame)
    observations: pd.DataFrame = field(default_factory=pd.DataFrame)
    reviews: pd.DataFrame = field(default_factory=pd.DataFrame)
    inclusions: pd.DataFrame = field(default_factory=pd.DataFrame)
    condition_corrections: pd.DataFrame = field(default_factory=pd.DataFrame)
    gate: dict | None = None

    def records(self, kind: str) -> list[dict]:
        frame = getattr(self, kind)
        return frame.to_dict("records") if len(frame) else []


RENAME = {"recording": "recording_id", "window": "analysis_window_id"}


def _read(folder: Path, kind: str) -> pd.DataFrame:
    columns = FILES[kind]
    path = folder / f"{kind}.csv"
    internal = [RENAME.get(c, c) for c in columns]
    if not path.is_file():
        return pd.DataFrame(columns=internal)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [c.strip() for c in frame.columns]
    unknown = [c for c in frame.columns if c not in columns]
    if unknown:
        raise DecisionError(f"decisions/{path.name}: unknown columns {unknown}; known: {list(columns)}")
    for column in columns:
        if column not in frame.columns:
            frame[column] = ""
        frame[column] = frame[column].map(_text)
    for i, row in enumerate(frame.to_dict("records"), start=2):
        for column in REQUIRED[kind]:
            if not row[column]:
                raise DecisionError(f"decisions/{path.name} row {i}: '{column}' is empty")
    return frame[list(columns)].rename(columns=RENAME)


def load_decisions(folder: Path, samples: pd.DataFrame) -> Decisions:
    decisions = Decisions(**{kind: _read(folder, kind) for kind in FILES})
    gate = folder / GATE_FILE
    if gate.is_file():
        decisions.gate = json.loads(gate.read_text(encoding="utf-8"))
        rule = decisions.gate.get("rule", {})
        for key in ("field", "operator", "expected", "effect", "scope"):
            if key not in rule:
                raise DecisionError(f"decisions/{GATE_FILE}: rule.{key} is missing")
        if rule["field"] != "beat_corr_bw" or rule["operator"] != "min" or rule["effect"] != "exclude_from_lock":
            raise DecisionError(f"decisions/{GATE_FILE}: only a 'min' rule on beat_corr_bw with effect "
                                "exclude_from_lock is supported")
    known = set(zip(samples.recording, samples.channel))
    for kind in ("trace_windows", "beat_exclusions", "qc_exclusions", "observations", "reviews", "inclusions"):
        frame = getattr(decisions, kind)
        for key in zip(frame.recording_id, frame.channel):
            if key not in known:
                raise DecisionError(f"decisions/{kind}.csv names {key[0]} / {key[1]}, which is not in samples.csv")
    bad = set(decisions.reviews.action) - set(REVIEW_ACTIONS)
    if bad:
        raise DecisionError(f"decisions/reviews.csv: unknown actions {sorted(bad)}; use {REVIEW_ACTIONS}")
    bad = set(decisions.reviews.decision.str.casefold()) - set(REVIEW_DECISIONS)
    if bad:
        raise DecisionError(f"decisions/reviews.csv: unknown decisions {sorted(bad)}; use yes, no, review or blank")
    windows = decisions.trace_windows
    if len(windows):
        named = windows[windows.analysis_window_id.ne("")]
        if named.analysis_window_id.duplicated().any():
            raise DecisionError("decisions/trace_windows.csv: a window name is used twice")
        own = windows[windows.analysis_window_id.eq("")]
        if own.duplicated(["recording_id", "channel"]).any():
            raise DecisionError("decisions/trace_windows.csv: two rows change the same sample's own trace")
        for row in own.to_dict("records"):
            if row["rhythm_class"] or row["uniform_eligible"]:
                raise DecisionError("decisions/trace_windows.csv: rhythm_class and uniform_eligible apply to named "
                                    "windows only; record a reviewer class for a sample's own trace in observations.csv")
    corrections = decisions.condition_corrections
    if corrections.recording_id.duplicated().any():
        raise DecisionError("decisions/condition_corrections.csv: a recording is corrected twice")
    return decisions
