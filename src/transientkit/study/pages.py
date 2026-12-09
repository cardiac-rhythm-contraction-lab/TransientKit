"""The page model of each trace of a study recording, read from the stage tables (used by ``series``).

Read-only over the stage tables: ``_trace_view`` gives what ``01_traces`` to ``04_cohorts`` hold for one trace
(status in the statistics and why, rhythm, QC warnings, included beats) and ``_decisions`` the reviewer decisions
of a recording; nothing here changes a table.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..page_style import is_missing
from ..recording_page import TRACE_LEVEL_REASONS, TraceView, plain
from .design import Study
from .tables import read_table

KEY = ["recording_id", "channel", "analysis_window_id"]


def page_name(recording_id: str) -> str:
    """File name of a recording's page (safe on every file system; a hash keeps altered names apart)."""

    safe = re.sub(r"[^\w.\-]+", "_", str(recording_id)).strip("._") or "recording"
    if safe != str(recording_id):
        safe += "_" + hashlib.sha1(str(recording_id).encode("utf-8")).hexdigest()[:6]
    return f"{safe}.html"


def _read(path: Path, **kwargs) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size <= 1:
        return pd.DataFrame()
    return read_table(path, **kwargs)


def _groups(frame: pd.DataFrame, keys=KEY) -> dict:
    if frame.empty:
        return {}
    frame = frame.copy()
    for key in keys:
        if key not in frame:
            frame[key] = ""
        frame[key] = frame[key].fillna("").astype(str)
    return {k: g for k, g in frame.groupby(keys, sort=False)}


def _first(groups: dict, key) -> dict:
    g = groups.get(key)
    return g.iloc[0].to_dict() if g is not None and len(g) else {}


def _text(value) -> str:
    return "" if is_missing(value) else str(value).strip()


def _truth(value) -> bool:
    return _text(value).casefold() in ("true", "1", "yes")


def _codes(value) -> list[str]:
    return [c for c in _text(value).split(";") if c]


class _Tables:
    """The stage tables, grouped once by trace (recording, channel, window)."""

    def __init__(self, out: Path, metrics: set[str]):
        m, q, c = out / "02_measurements", out / "03_qc", out / "04_cohorts"
        self.traces = _read(out / "01_traces" / "traces.csv")
        self.beats = _groups(_read(m / "beats.csv"))
        columns = ["recording_id", "channel", "analysis_window_id", "beat_index", "metric_name", "metric_value", "unit",
                   "included_for_confirmatory", "measurement_status", "measurement_reason"]
        frame = _read(q / "beat_metrics.csv", usecols=columns)
        if frame.empty:
            frame = _read(m / "beat_metrics.csv", usecols=[c for c in columns if c != "included_for_confirmatory"])
        if not frame.empty:
            frame = frame[frame.metric_name.isin(metrics)]
        self.units = dict(zip(frame.metric_name, frame.unit)) if not frame.empty else {}
        self.metrics = _groups(frame)
        self.rhythm = _groups(_read(m / "rhythm_windows.csv"))
        self.quality = _groups(_read(m / "signal_quality.csv"))
        self.detect = _groups(_read(m / "transient_detectability.csv"))
        self.failures = _groups(_read(m / "failures.csv"))
        self.eligibility = _groups(_read(q / "trace_eligibility.csv"))
        self.cohort = _groups(_read(c / "traces.csv"))
        self.channels = _groups(_read(c / "recording_channels.csv"), ["recording_id", "channel"])
        corrections = _read(c / "condition_corrections_applied.csv")
        self.corrections = _groups(corrections, ["recording_id"]) if not corrections.empty else {}


def _status(cohort: dict, eligibility: dict, superseded: bool, failed: str) -> tuple[tuple[str, str], list[str]]:
    if failed:
        return ("no", "Not measured"), [failed]
    if superseded:
        return ("mu", "Replaced by windows"), ["superseded_parent_variant"]
    if not cohort:
        reasons = _codes(eligibility.get("blocking_reason_codes"))
        return ("no", "Excluded"), reasons or ["not in a cohort"]
    if _truth(cohort.get("locked")):
        return ("ok", "In statistics"), []
    reasons = _codes(cohort.get("exclusion_reasons"))
    blocking = _codes(cohort.get("blocking_reason_codes"))
    detail = [r for r in reasons if r != "qc_not_eligible"] + (blocking if "qc_not_eligible" in reasons else [])
    if "qc_not_eligible" in reasons and not blocking:
        detail.insert(0, "qc_not_eligible")
    return ("no", "Excluded"), detail or reasons


def _decisions(study: Study, recording: str) -> list[dict]:
    d = study.decisions
    out: list[dict] = []

    def rows(frame: pd.DataFrame) -> list[dict]:
        return frame[frame.recording_id.eq(recording)].to_dict("records") if len(frame) else []

    def trace_of(row: dict) -> str:
        window = row.get("analysis_window_id", "")
        return f"{row['channel']} · {window}" if window else row["channel"]

    for row in rows(d.trace_windows):
        span = f"{row['start_ms'] or 'start'}–{row['end_ms'] or 'end'} ms"
        what = (f"Reviewed analysis window {row['analysis_window_id']}: {span}" if row["analysis_window_id"]
                else f"Analysed span changed to {span}")
        if row["repair_terminal_frames"]:
            what += f"; corrupt last frames repaired (at most {row['repair_terminal_frames']})"
        if row["rhythm_class"]:
            what += f"; rhythm class set to {row['rhythm_class']}"
        if row["uniform_eligible"]:
            what += f"; uniform-eligible: {row['uniform_eligible']}"
        out.append({"trace": trace_of(row), "kind": "trace window", "what": what, "reason": ""})
    for row in rows(d.beat_exclusions):
        out.append({"trace": trace_of(row), "kind": "beat exclusion",
                    "what": f"Beat at trace frame {row['event_frame']} withheld", "reason": plain(row["reason"])})
    for row in rows(d.qc_exclusions):
        out.append({"trace": row["channel"], "kind": "QC exclusion", "what": "Trace excluded after visual review",
                    "reason": " — ".join(x for x in (plain(row["reason_code"]), row["reason"]) if x)})
    for row in rows(d.observations):
        parts = [f"{plain(row['code'])}" + (f" ({row['action'].replace('_', ' ')})" if row["action"] else "")]
        if row["rhythm_class"]:
            parts.append(f"rhythm class set to {row['rhythm_class']}")
        if row["amplitude_reliable"]:
            parts.append(f"amplitude reliable: {row['amplitude_reliable']}")
        if row["uniform_eligible"]:
            parts.append(f"uniform-eligible: {row['uniform_eligible']}")
        if row["metric_scope"]:
            parts.append(f"metrics: {row['metric_scope']}")
        if row["start_ms"] or row["end_ms"]:
            parts.append(f"window {row['start_ms'] or 'start'}–{row['end_ms'] or 'end'} ms")
        out.append({"trace": row["channel"], "kind": "observation", "what": "; ".join(parts), "reason": ""})
    for row in rows(d.reviews):
        out.append({"trace": trace_of(row), "kind": "review",
                    "what": f"{row['action'].replace('_', ' ')}: {row['decision'] or 'no decision'}",
                    "reason": row["message"]})
    for row in rows(d.inclusions):
        out.append({"trace": trace_of(row), "kind": "inclusion", "what": "Approved for the locked cohort", "reason": ""})
    for row in rows(d.condition_corrections):
        dose = f" ({row['dose']} {row['dose_unit']})".rstrip() if row["dose"] else ""
        out.append({"trace": "", "kind": "condition correction",
                    "what": f"Condition {row['original_condition']} → {row['corrected_condition']}{dose}",
                    "reason": row["correction_id"]})
    return out


def _esc(text: str) -> str:
    from ..page_style import esc
    return esc(text)


def _trace_view(study: Study, t: _Tables, row: dict, values: np.ndarray | None, pulses: np.ndarray | None,
                sample: dict, rel: str) -> TraceView:
    key = (row["recording_id"], row["channel"], row["analysis_window_id"])
    kind = row["kind"]
    prefix = "APD" if kind == "voltage" else "CTD"
    primary = study.primary_metric(kind)
    dt = float(row["dt_ms"])
    start, end = int(float(row["start_frame"])), int(float(row["end_frame"]))
    anchor, anchor_ms = int(float(row["anchor_frame"])), float(row["anchor_time_ms"])
    label = f"{row['channel']} · {row['analysis_window_id']}" if row["analysis_window_id"] else row["channel"]

    beats = t.beats.get(key, pd.DataFrame())
    long_ = t.metrics.get(key, pd.DataFrame())
    included = None
    if len(long_):
        long_ = long_.assign(metric_value=pd.to_numeric(long_.metric_value, errors="coerce"),
                             beat_index=pd.to_numeric(long_.beat_index, errors="coerce").astype(int))
        wide = long_.pivot_table(index="beat_index", columns="metric_name", values="metric_value", aggfunc="first",
                                 dropna=False).reset_index()
        if "included_for_confirmatory" in long_:
            included = (long_.assign(inc=long_.included_for_confirmatory.map(_truth))
                        .pivot_table(index="beat_index", columns="metric_name", values="inc", aggfunc="first"))
    else:
        wide = pd.DataFrame({"beat_index": pd.Series(dtype=int)})
    # A beat is accepted at beat level when its primary metric is measured and not withheld for a reason of the
    # beat itself (reasons of the whole trace are shown as the trace's status instead).
    prim = long_[long_.metric_name.eq(primary)].drop_duplicates("beat_index").set_index("beat_index") \
        if len(long_) else pd.DataFrame()
    rows = []
    for b in beats.to_dict("records"):
        index = int(float(b["beat_index"]))
        offset = float(b["window_start_frame"]) if not is_missing(b.get("window_start_frame")) else start
        p = prim.loc[index].to_dict() if index in prim.index else None
        status = _text(p["measurement_status"]) if p is not None else ""
        reason = _text(p["measurement_reason"]) if p is not None else ""
        accepted = status == "measured" and (not reason or reason in TRACE_LEVEL_REASONS)
        if p is not None and _truth(p.get("included_for_confirmatory")):
            accepted = True
        if accepted:
            reason = ""
        elif not reason:
            reason = _text(b.get("quality")) or status or "not measured"

        def frame(column, _b=b, _offset=offset):
            v = pd.to_numeric(_b.get(column), errors="coerce")
            return float(_offset + v / dt) if np.isfinite(v) else np.nan

        rows.append({"beat_index": index,
                     "event_frame": float(pd.to_numeric(b.get("event_frame_trace"), errors="coerce")),
                     "onset_frame": frame("onset_time_ms"), "peak_frame": frame("peak_time_ms"),
                     "accepted": accepted, "reason": reason})
    beat_view = pd.DataFrame(rows, columns=["beat_index", "event_frame", "onset_frame", "peak_frame", "accepted",
                                            "reason"])
    beat_view["accepted"] = beat_view.accepted.astype(bool)

    cohort = _first(t.cohort, key)
    eligibility = _first(t.eligibility, key)
    failure = _first(t.failures, key)
    superseded = _truth(row.get("superseded_by_windows"))
    status, reasons = _status(cohort, eligibility, superseded, _text(failure.get("error")))
    rhythm = _first(t.rhythm, key)
    quality = _first(t.quality, key)
    detect = _first(t.detect, key)
    manual = _text(cohort.get("manual_rhythm_class") or eligibility.get("manual_rhythm_class"))
    rhythm_class = manual or _text(cohort.get("rhythm_class") or rhythm.get("rhythm_class"))
    source = ("reviewer observation" if manual else
              ("window override" if _text(rhythm.get("rhythm_class_source")) == "override" else "automatic"))

    in_stats = status[0] == "ok"
    eligible = bool(cohort) and _truth(cohort.get("qc_eligible"))
    use_included = included is not None and eligible
    warnings: list[tuple[str, str]] = []
    if failure:
        warnings.append(("no", f"Measurement failed: {_text(failure.get('error'))}"))
    if status[0] == "no":
        warnings.extend(("no", plain(r)) for r in reasons)
    for r in _codes(cohort.get("warning_reason_codes") or eligibility.get("warning_reason_codes")):
        warnings.append(("w", plain(r)))
    pulse_frames = None if pulses is None else anchor + (np.asarray(pulses, float) - anchor_ms) / dt
    in_window = 0 if pulse_frames is None else int(np.sum((pulse_frames >= start) & (pulse_frames <= end)))
    if in_window == 0:
        warnings.append(("w", "No stimulus pulses in the analysed window: events come from detection on the trace "
                              "alone, so spurious or missed beats are possible."))
    n_beats = len(beat_view)
    if in_window and n_beats != in_window:
        warnings.append(("w", f"{n_beats} beats for {in_window} stimulus pulses in the analysed window."))
    n_bad = int((~beat_view.accepted).sum()) if n_beats else 0
    if n_bad:
        top = beat_view.loc[~beat_view.accepted, "reason"].map(plain).value_counts()
        warnings.append(("w", f"{n_bad} of {n_beats} beats excluded: "
                              + "; ".join(f"{v} × {k}" for k, v in top.items()) + "."))
    if "alternans" in rhythm_class:
        warnings.append(("i", f"Rhythm {rhythm_class}: long and short beats alternate (see the beat-to-beat figure)."))
    modified = _text(row.get("modified_frames_json"))
    if modified and modified != "[]":
        warnings.append(("i", f"Corrupt last frames repaired: {modified}."))

    extra = [("Cohort", _esc(_text(cohort.get("cohort")) or "–")),
             ("Rhythm group", _esc(_text(cohort.get("rhythm_group")) or "–")),
             ("Capture", _esc(plain(cohort.get("capture_phenotype") or eligibility.get("capture_phenotype")) or "–")),
             ("Approval", _esc(_text(cohort.get("approval_source")).replace("_", " ") or "–"))]
    if superseded:
        extra.append(("Note", "This trace is kept for audit only: reviewed windows replace it."))
    signal = values if values is not None else np.full(int(float(row["frame_count"])), np.nan)
    links = [(f"02_measurements/{name}.csv", f"{rel}02_measurements/{name}.csv")
             for name in ("beats", "beat_metrics", "rhythm_windows", "signal_quality")]
    links.append(("03_qc/beat_metrics.csv (inclusion of each beat × metric)", f"{rel}03_qc/beat_metrics.csv"))
    if not use_included:
        rule = "accepted beats (this trace does not enter the statistics)"
    elif in_stats:
        rule = "beats included for the statistics"
    else:
        rule = "beats included by QC (the trace is not in the locked cohort)"
    return TraceView(
        key=re.sub(r"[^\w\-]+", "_", label), label=label, channel=row["channel"], kind=kind,
        window_id=row["analysis_window_id"], prefix=prefix, dt_ms=dt, signal=np.asarray(signal, float), start=start,
        end=end, beats=beat_view, metrics=wide, primary_metric=primary, pulses_frames=pulse_frames,
        pulse_source=f"pulses file {sample.get('pulses')}" if sample.get("pulses") else "",
        rhythm_class=rhythm_class, rhythm_source=source,
        automatic_rhythm_class=_text(rhythm.get("automatic_rhythm_class")),
        snr=float(pd.to_numeric(quality.get("snr"), errors="coerce")) if quality else None,
        beat_corr=float(pd.to_numeric(detect.get("beat_corr_bw"), errors="coerce")) if detect else None,
        status=status, status_reasons=reasons, warnings=warnings, accepted_rule=rule, units=t.units,
        extra_rows=extra, links=links, included=included if use_included else None)
