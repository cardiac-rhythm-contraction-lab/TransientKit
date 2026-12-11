"""One folder per series of a study, ``series/<series>/``, laid out like a single-video results folder.

A *series* is one recording of the study (one row of ``samples.csv`` per channel). Its folder holds:

* ``report.html``: the single-video page (every channel at once, traces, beat-by-beat chart, beats by cycle,
  what was done, reviewer decisions, notes), plus the study status of each channel;
* ``trace.csv``: ``frame``, ``time_ms`` and per channel ``<channel>_signal`` (the trace measured); for a channel
  read from a video also ``<channel>_raw`` (ROI mean) and ``<channel>_background`` (when subtracted). A trace
  supplied by the user (``.npy``/``.csv``/``.txt``) gives ``<channel>_signal`` only. A reviewed window whose values
  differ from its channel's (repaired frames) adds ``<channel>_<window>_signal``;
* ``trace.png``: the traces stacked on one time axis (paper style, 300 dpi);
* ``roi.png`` and ``roi_<channel>.json`` (video samples only): the ROI over the reference image and
  the saved ROI;
* ``beats.csv``: the single-video beat table (``video_tables.beats_table``: one row per beat and trace, ``cycle``,
  every landmark and metric) plus ``included_in_statistics`` (the primary metric of the beat enters the study
  statistics);
* ``summary.csv``: one row per trace (single-video columns) plus the design and study status of the trace;
  channels of the design without a trace get a row naming why;
* ``summary.json``: the series, its design, files, cycle rule and per trace the source, window, pulses, units
  and status.

Read only over the stage tables (``01_traces`` to ``04_cohorts``): nothing here measures.
"""

from __future__ import annotations

import datetime as _dt
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pandas as pd

from .. import video_tables as T
from ..page_style import esc, fmt, is_missing
from ..recording_page import plain
from .design import Study
from .measure import pulse_times
from .pages import _decisions, _first, _groups, _read, _Tables, _text, _trace_view, _truth, page_name

SERIES_DIR = "series"
USER_TRACE = "trace supplied by the user (no ROI, no background subtraction by TransientKit)"
STAGE_TABLES = {"events": "events", "beats": "beats", "beat_metrics": "beat_metrics", "rhythm": "rhythm_windows",
                "signal_quality": "signal_quality"}
ID_COLUMNS = ["recording_id", "channel", "kind", "analysis_window_id", "protocol"]
FILES = {
    "report.html": "this page",
    "trace.csv": "the traces: per channel <channel>_signal (measured); from a video also _raw and _background",
    "trace.png": "the traces stacked on one time axis",
    "roi.png": "the ROI on the reference image (video samples only; also roi_<channel>.json)",
    "beats.csv": "one row per beat and channel: cycle, landmarks, every metric, included_in_statistics",
    "summary.csv": "one row per channel: medians, rhythm, signal quality, design and study status",
    "summary.json": "the series: design, files, cycle rule and per channel source, window, pulses, units, status",
}
REGION_FILES = {"layers": "the ROI in layers, measured on the beats of the whole ROI (Layers tab)",
                "hotspots": "the two most active areas H1, H2, measured on the beats of the whole ROI (Hotspots tab)"}
STATUS_TEXT = {"locked": "in statistics", "qc_not_eligible": "QC failed", "qc_eligible_not_uniform": "not uniform",
               "uniform_not_locked": "not approved", "manual_exclusion": "excluded by reviewer",
               "channel_missing": "no file", "channel_truncated": "truncated file"}


def series_folder(recording_id: str) -> str:
    """Folder name of a series (safe on every file system; see ``pages.page_name``)."""

    return page_name(recording_id)[: -len(".html")]


def trace_label(channel: str, window: str) -> str:
    return f"{channel}_{window}" if window else str(channel)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, Path):
        return str(value)
    return None if is_missing(value) else str(value)


def _medians(metrics: pd.DataFrame, prefix: str) -> dict:
    out: dict = {}
    if not len(metrics):
        return out
    measured = metrics[metrics.measurement_status.eq("measured")]
    for template in T.MEDIAN_METRICS:
        name = template.format(p=prefix)
        values = pd.to_numeric(measured.loc[measured.metric_name.eq(name), "metric_value"], errors="coerce").dropna()
        out[name] = {"median": float(values.median()) if len(values) else None, "n": int(len(values))}
    return out


class _Stage:
    """The measured tables of every trace (stage 2) and the inclusion of each beat (stage 3), by trace key."""

    def __init__(self, work: Path):
        m = work / "02_measurements"
        self.tables = {field: _groups(_read(m / f"{name}.csv")) for field, name in STAGE_TABLES.items()}
        q = _read(work / "03_qc" / "beat_metrics.csv",
                  usecols=["recording_id", "channel", "analysis_window_id", "beat_index", "metric_name",
                           "included_for_confirmatory"])
        self.included = _groups(q)

    def result(self, key, parameters) -> SimpleNamespace:
        parts = {}
        for field in STAGE_TABLES:
            frame = self.tables[field].get(key)
            parts[field] = (pd.DataFrame() if frame is None else
                            frame.drop(columns=[c for c in ID_COLUMNS if c in frame]).reset_index(drop=True))
        return SimpleNamespace(parameters=parameters, **parts)

    def included_beats(self, key, metric: str) -> dict[int, bool]:
        frame = self.included.get(key)
        if frame is None or not len(frame):
            return {}
        frame = frame[frame.metric_name.eq(metric)]
        return {int(float(b)): _truth(v) for b, v in zip(frame.beat_index, frame.included_for_confirmatory)}


def _trace_csv(path: Path, items: list, extracted: dict) -> pd.DataFrame:
    """``items``: [(label, Trace, own trace of the channel or None)] of one series."""

    own = [(label, tr) for label, tr, parent in items if parent is None]
    lengths = [len(tr.values) for _, tr in own] or [0]
    n = max(lengths)
    dt = own[0][1].dt_ms if own else 1.0
    table: dict[str, object] = {"frame": np.arange(n), "time_ms": np.arange(n) * dt}

    def padded(values):
        values = np.asarray(values, float)
        return values if len(values) == n else np.r_[values, np.full(max(0, n - len(values)), np.nan)][:n]

    for label, tr in own:
        if tr.dt_ms != dt:
            table[f"{label}_time_ms"] = padded(np.arange(len(tr.values)) * tr.dt_ms)
        ex = extracted.get((tr.recording_id, tr.channel))
        if ex is not None:
            table[f"{label}_raw"] = padded(ex.raw)
            if ex.background is not None:
                table[f"{label}_background"] = padded(ex.background)
        table[f"{label}_signal"] = padded(tr.values)
    for label, tr, parent in items:
        if parent is not None and not np.array_equal(np.asarray(tr.values), np.asarray(parent.values), equal_nan=True):
            table[f"{label}_signal"] = padded(tr.values)
    frame = pd.DataFrame(table)
    frame.to_csv(path, index=False)
    return frame


def _done_html(columns: list[str], rows: list[tuple[str, list[str]]], kinds: list[str] | None = None) -> str:
    kinds = kinds or [""] * len(columns)
    head = "<tr><th class='plain' scope='col'></th>" + "".join(
        f"<th class='plain ch-{esc(k)}' scope='col'>{esc(c)}</th>" for c, k in zip(columns, kinds)) + "</tr>"
    body = "".join(f"<tr><th scope='row' class='plain'>{esc(label)}</th>" + "".join(
        f"<td class='wr'>{v}</td>" for v in values) + "</tr>" for label, values in rows)
    return (f'<div class="tbox"><table class="done" aria-label="What was done"><thead>{head}</thead>'
            f'<tbody>{body}</tbody></table></div>')


def _decisions_html(rows: list[dict]) -> str | None:
    if not rows:
        return None
    body = "".join(f"<tr><td>{esc(r['trace'] or '–')}</td><td>{esc(r['kind'])}</td><td class='wr'>{esc(r['what'])}</td>"
                   f"<td class='wr'>{esc(r['reason'] or '')}</td></tr>" for r in rows)
    return ('<div class="tbox"><table class="done" aria-label="Reviewer decisions"><thead><tr>'
            '<th class="plain">Channel</th><th class="plain">Decision</th><th class="plain">What</th>'
            f'<th class="plain">Reason</th></tr></thead><tbody>{body}</tbody></table></div>'
            '<p class="sub">From the study\'s decisions/ folder.</p>')


def write_series(study: Study, out_dir: Path, work: Path, traces: list, extracted: dict, *, config=None,
                 progress: Callable[[str], None] | None = None) -> dict:
    """Write ``series/<series>/`` for every recording of the study.

    ``work`` holds the stage folders; ``traces`` and ``extracted`` come from ``build_traces``. Returns
    ``{"folders": {recording_id: folder name}, "summary": [summary.csv rows of every series]}``.
    """

    from .. import __version__
    from ..config import load_config
    from ..recording_page import TABLE_METRICS
    from ..report import _trace_png, roi_figure
    from ..figure_style import paper_style
    from ..video_page import render

    say = progress or (lambda message: None)
    out = Path(out_dir)
    root = out / SERIES_DIR
    root.mkdir(parents=True, exist_ok=True)
    metrics = {m.format(p=p) for m in TABLE_METRICS for p in ("APD", "CTD")}
    metrics.update(study.primary_metric(kind) for kind in set(study.channel_kinds.values()))
    tables = _Tables(work, metrics)
    stage = _Stage(work)
    parameters = {kind: load_config(kind, config).parameters for kind in ("voltage", "calcium")}
    by_key = {t.key: t for t in traces}
    pulses = pulse_times(study)
    trace_rows: dict[str, list[dict]] = {}
    if len(tables.traces):
        frame = tables.traces.copy()
        frame["analysis_window_id"] = frame.analysis_window_id.fillna("").astype(str)
        for r in frame.to_dict("records"):
            trace_rows.setdefault(r["recording_id"], []).append(r)
    order = {c: i for i, c in enumerate(study.channels)}
    by_recording: dict[str, list[dict]] = {}
    for s in study.samples.to_dict("records"):
        by_recording.setdefault(s["recording"], []).append(s)
    created = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    folders: dict[str, str] = {}
    all_rows: list[dict] = []
    region_records = None
    if study.regions is not None:
        from .regions import write_regions

        names = {recording: series_folder(recording) for recording in by_recording}
        region_records = write_regions(study, root, names, traces, extracted, study.regions, config=config,
                                       progress=say)
    for n, (recording, samples) in enumerate(by_recording.items()):
        if n % 50 == 0:
            say(f"Series {n + 1}-{min(n + 50, len(by_recording))} of {len(by_recording)} ...")
        folder = root / series_folder(recording)
        folder.mkdir(parents=True, exist_ok=True)
        folders[recording] = folder.name
        first = samples[0]
        sample_by_channel = {s["channel"]: s for s in samples}
        rows = sorted(trace_rows.get(recording, []),
                      key=lambda r: (order.get(r["channel"], 99), _truth(r.get("superseded_by_windows")),
                                     r["analysis_window_id"]))
        items, outputs, views, specs = [], [], [], []
        for r in rows:
            key = (r["recording_id"], r["channel"], r["analysis_window_id"])
            tr = by_key.get(key)
            if tr is None:
                continue
            label = trace_label(r["channel"], r["analysis_window_id"])
            parent = by_key.get((recording, r["channel"], "")) if r["analysis_window_id"] else None
            items.append((label, tr, parent))
            kind = tr.kind
            prefix = "APD" if kind == "voltage" else "CTD"
            primary = study.primary_metric(kind)
            result = stage.result(key, parameters.get(kind, {}))
            sample = sample_by_channel.get(r["channel"], first)
            view = _trace_view(study, tables, r, tr.values, pulses.get(recording), sample, "../../")
            view.key = label
            given = None
            if tr.window_start_ms is not None or tr.window_end_ms is not None:
                given = [tr.window_start_ms, tr.window_end_ms]
            summary = {"dt_ms": tr.dt_ms, "primary_metric": primary, "medians": _medians(result.beat_metrics, prefix),
                       "window": {"start_frame": tr.start, "end_frame": tr.end, "start_ms": tr.start * tr.dt_ms,
                                  "end_ms": tr.end * tr.dt_ms, "given_ms": given},
                       "roi": {"geometry_hash": label}}
            outputs.append(SimpleNamespace(name=label, kind=kind, result=result, summary=summary,
                                           trace=SimpleNamespace(signal=np.asarray(tr.values, float))))
            views.append(view)
            specs.append((label, kind, result, primary, key, r, tr, sample, prefix))

        # beats.csv (single-video table) + included_in_statistics
        beats, tolerance = T.beats_table([(label, kind, result, primary)
                                          for label, kind, result, primary, *_ in specs])
        if len(beats):
            included = pd.Series(False, index=beats.index)
            for label, kind, result, primary, key, *_ in specs:
                flags = stage.included_beats(key, primary)
                mask = beats.channel.eq(label)
                included.loc[mask] = [flags.get(int(b), False) if not is_missing(b) else False
                                      for b in beats.loc[mask, "beat"]]
            beats.insert(beats.columns.get_loc("exclusion_reason") + 1, "included_in_statistics", included.astype(bool))
        beats.to_csv(folder / "beats.csv", index=False)
        # the page's beat markers and header follow beats.csv
        for view, (label, *_rest) in zip(views, specs):
            part = beats[beats.channel.eq(label)] if len(beats) else beats
            ok = {int(b): bool(a) for b, a in zip(part.get("beat", []), part.get("accepted", [])) if not is_missing(b)}
            why = {int(b): str(w) for b, w in zip(part.get("beat", []), part.get("exclusion_reason", []))
                   if not is_missing(b)}
            if len(view.beats):
                view.beats["accepted"] = [ok.get(int(b), False) for b in view.beats.beat_index]
                view.beats["reason"] = ["" if ok.get(int(b), False) else why.get(int(b), "not measured")
                                        for b in view.beats.beat_index]

        # trace.csv, trace.png
        _trace_csv(folder / "trace.csv", items, extracted)
        dt = specs[0][6].dt_ms if specs else 1.0
        pulse_ms = None
        if specs and recording in pulses:
            tr0 = specs[0][6]
            pulse_ms = (tr0.anchor_frame + (np.asarray(pulses[recording], float) - tr0.anchor_time_ms) / tr0.dt_ms) * tr0.dt_ms
        if outputs:
            with paper_style():
                _trace_png(folder / "trace.png", outputs, dt, pulse_ms)

        # ROI (video samples only)
        roi_panels, roi_info = [], {}
        for label, kind, result, primary, key, r, tr, sample, prefix in specs:
            if r["analysis_window_id"]:
                continue
            saved = extracted.get(("roi", recording, r["channel"]))
            if saved is None:
                continue
            path, roi, image, name = saved
            target = folder / f"roi_{r['channel']}.json"
            if path is not None and Path(path).is_file():
                shutil.copy2(path, target)
            else:
                from ..roi import save_roi

                save_roi(target, roi)
            roi_panels.append((image, roi, f"{r['channel']} ({name}): {roi.method}, {roi.pixel_count} px"))
            roi_info[label] = {"method": roi.method, "pixel_count": int(roi.pixel_count), "file": target.name,
                               "geometry_hash": getattr(roi, "geometry_hash", None)}
        roi_uri = None
        if roi_panels:
            from ..report import _small_png_uri

            roi_figure(folder / "roi.png", roi_panels, paper=True)
            roi_uri = _small_png_uri(folder / "roi.png")
            roi_text = ("Cyan: ROI; yellow dashed: background region (when subtracted). Also saved as roi.png; the "
                        "ROI itself as roi_<channel>.json.")
        else:
            videos = [s for s in samples if (recording, s["channel"]) in extracted]
            roi_text = "No ROI picture." if videos else f"No ROI: {USER_TRACE}."

        # summary.csv
        summary_rows = []
        dose = f"{first['dose']} {first['dose_unit']}".strip() if first.get("dose") else ""
        design = {"series": recording, "group": first["group"], "condition": first["condition"], "dose": dose,
                  "frequency_hz": first["frequency_hz"], "pacing_frequency_hz": first.get("pacing_frequency_hz", ""),
                  "preparation": first["preparation"], "session": first.get("session", ""), "date": first.get("date", ""),
                  "protocol": first["protocol"]}
        channel_info = {}
        for (label, kind, result, primary, key, r, tr, sample, prefix), view in zip(specs, views):
            row = T.summary_row(label, kind, result, prefix, _medians(result.beat_metrics, prefix))
            row["primary_metric"] = primary
            ch = _first(tables.channels, (recording, r["channel"]))
            source = "video" if (recording, r["channel"]) in extracted else "trace file"
            status_code = _text(ch.get("status"))
            extra = {"analysis_window_id": r["analysis_window_id"], "source": source, "file": sample["file"],
                     "in_statistics": view.status[0] == "ok", "study_status": view.status[1],
                     "status_reasons": ";".join(view.status_reasons), "channel_status": status_code,
                     "superseded_by_windows": _truth(r.get("superseded_by_windows"))}
            summary_rows.append({**design, **row, **extra})
            units = {}
            if len(result.beat_metrics) and "unit" in result.beat_metrics:
                units = {str(k): str(v) for k, v in zip(result.beat_metrics.metric_name, result.beat_metrics.unit)
                         if not is_missing(v)}
            pulse_frames = view.pulses_frames
            in_window = (0 if pulse_frames is None else
                         int(np.sum((pulse_frames >= tr.start) & (pulse_frames <= tr.end))))
            channel_info[label] = {
                "channel": r["channel"], "kind": kind, "analysis_window_id": r["analysis_window_id"],
                "source": source, "file": sample["file"],
                "trace": (USER_TRACE if source == "trace file" else
                          _video_text(extracted.get((recording, r["channel"])))),
                "roi": roi_info.get(trace_label(r["channel"], "")) if source == "video" else None,
                "dt_ms": tr.dt_ms, "frames": int(len(tr.values)),
                "window": {"start_frame": tr.start, "end_frame": tr.end, "given_ms": outputs[specs.index(
                    (label, kind, result, primary, key, r, tr, sample, prefix))].summary["window"]["given_ms"],
                    "repaired_frames": list(tr.modified_frames)},
                "pulses": {"file": sample.get("pulses") or None,
                           "count": 0 if recording not in pulses else int(len(pulses[recording])),
                           "in_window": in_window},
                "primary_metric": primary, "in_statistics": view.status[0] == "ok", "status": view.status[1],
                "status_reasons": list(view.status_reasons), "channel_status": status_code or None,
                "rhythm_class": view.rhythm_class or None, "units": units,
            }
        measured_channels = {r["channel"] for *_, r, tr, sample, prefix in specs}
        missing = {}
        for s in samples:
            if s["channel"] in measured_channels:
                continue
            ch = _first(tables.channels, (recording, s["channel"]))
            failure = _first(tables.failures, (recording, s["channel"], ""))
            reason = (_text(failure.get("error")) and f"measurement failed: {_text(failure.get('error'))}") or \
                STATUS_TEXT.get(_text(ch.get("status")), "") or (s["file_status"] and f"file {s['file_status']}") \
                or "no trace file"
            missing[s["channel"]] = reason
            summary_rows.append({**design, "channel": s["channel"], "kind": s["kind"], "source": "",
                                 "file": s["file"], "in_statistics": False, "study_status": "not measured",
                                 "status_reasons": reason, "channel_status": _text(ch.get("status"))})
        pd.DataFrame(summary_rows).to_csv(folder / "summary.csv", index=False)
        all_rows.extend(summary_rows)

        files = dict(FILES)
        if not roi_panels:
            files.pop("roi.png")
        for name, text in REGION_FILES.items():
            if (folder / name).is_dir():
                files[f"{name}/"] = text
        info = {"series": recording, "study": str(study.folder), "created": created,
                "engine_version": __version__, **{k: v for k, v in design.items() if k != "series"},
                "dose_value": first.get("dose") or None, "dose_unit": first.get("dose_unit") or None,
                "cycles": {"rule": T.CYCLE_RULE, "tolerance_ms": tolerance,
                           "reference_channel": specs[0][0] if specs else None},
                "files": files, "channels": channel_info, "missing_channels": missing}
        (folder / "summary.json").write_text(json.dumps(_json_safe(info), indent=1) + "\n", encoding="utf-8")

        # report.html
        warnings = [(ch, f"no trace ({reason})") for ch, reason in missing.items()]
        _write_page(folder, recording, first, samples, outputs, views, beats, warnings, roi_uri, roi_text,
                    files, tables, study, specs, channel_info, render, __version__, created)
    out_info = {"folders": folders, "summary": all_rows}
    if region_records is not None:
        out_info["regions"] = region_records
    return out_info


def _video_text(ex) -> str:
    if ex is None:
        return "video"
    background = (f"background-subtracted ({ex.background_pixel_count} background px)" if ex.background is not None
                  else "raw (no background subtracted)")
    return f"mean of {ex.pixel_count} ROI px, {background}, binning {ex.binning}x{ex.binning}"


def _write_page(folder, recording, first, samples, outputs, views, beats, warnings, roi_uri, roi_text, files, tables,
                study, specs, channel_info, render, version, created):
    dose = f" {first['dose']} {first['dose_unit']}".rstrip() if first.get("dose") else ""
    condition = first["condition"] + dose
    corrections = tables.corrections.get((recording,))
    if corrections is not None and len(corrections):
        c = corrections.iloc[0]
        before = _text(c.get("condition_before")) + (f" {_text(c.get('dose_before'))}" if _text(c.get("dose_before")) else "")
        condition += f" (corrected from {before}; {_text(c.get('correction_id'))})"
    frequency = f"{float(first['frequency_hz']):g} Hz" if first.get("frequency_hz") else "–"
    if first.get("pacing_frequency_hz"):
        frequency += f" (pacing {float(first['pacing_frequency_hz']):.4g} Hz)"
    in_stats = [v.label for v in views if v.status[0] == "ok"]
    statistics = ("in the statistics: " + ", ".join(in_stats)) if in_stats else "not in the statistics"
    sources = "; ".join(f"{s['channel']}: {s['file'] or '(' + (s['file_status'] or 'no file') + ')'}" for s in samples)
    record = [("Study", '<a href="../../index.html">← study index</a>'),
              ("Files", esc(sources)), ("Date", esc(first.get("date") or "–")), ("Group", esc(first["group"])),
              ("Condition", esc(condition)), ("Preparation", esc(first["preparation"])),
              ("Session", esc(first.get("session") or "–")), ("Protocol", esc(first["protocol"])),
              ("Frequency", esc(frequency)),
              ("Channels", esc(", ".join(f"{s['channel']} ({s['kind']})" for s in samples))),
              ("Statistics", esc(statistics))]
    labels = [spec[0] for spec in specs]
    rows: list[tuple[str, list[str]]] = []

    def add(label, values):
        rows.append((label, values))

    info = [channel_info[label] for label in labels]
    add("Source", [esc(f"{i['source']}: {i['file']}") for i in info])
    add("Trace", [esc(i["trace"]) for i in info])
    add("ROI", [esc(f"{i['roi']['method']}, {i['roi']['pixel_count']} px; saved as {i['roi']['file']}") if i["roi"]
                else "–" for i in info])
    add("Analysed window", [esc(_window_text(i)) for i in info])
    add("Stimulus pulses", [esc(f"{i['pulses']['in_window']} in the analysed window, {i['pulses']['count']} in all "
                                f"({i['pulses']['file']})" if i["pulses"]["count"] else
                                "none: beats found on the trace alone") for i in info])
    add("Events", [esc("the voltage trace's events offered as reference (used when this trace's own detection finds "
                       "fewer than 80 % of them)" if i["kind"] == "calcium" else "detected on this trace") for i in info])
    add("Beats", [esc(f"{len(v.beats)} measured, {int(v.beats.accepted.sum()) if len(v.beats) else 0} accepted "
                      f"(primary {v.primary_metric} measured)") for v in views])
    add("Rhythm", [esc(f"{v.rhythm_class or '–'} ({v.rhythm_source or 'automatic'})") for v in views])
    add("Signal-to-noise", [fmt(v.snr, 1) for v in views])
    for name in ("Cohort", "Rhythm group", "Capture", "Approval"):
        add(name, [dict(v.extra_rows).get(name, "–") for v in views])
    add("Study statistics", [esc(v.status[1] + (f" ({', '.join(plain(r).rstrip('.') for r in v.status_reasons)})"
                                               if v.status_reasons else "")) for v in views])
    done = _done_html([f"{v.label} {v.kind}" for v in views], rows, [v.kind for v in views]) if views else '<p class="sub">Nothing measured.</p>'
    decisions = _decisions_html(_decisions(study, recording))
    links = [(name, name, note) for name, note in files.items() if name != "report.html"]
    recording_ns = SimpleNamespace(stem=recording, path=sources)
    regions_dir = folder if any((folder / name).is_dir() for name in REGION_FILES) else None
    html = render(recording_ns, {o.name: o for o in outputs}, views, beats, warnings, record, roi_uri, roi_text,
                  links, f"TransientKit {version}", created, done=done, decisions=decisions, regions_dir=regions_dir)
    (folder / "report.html").write_text(html, encoding="utf-8")


def _window_text(info: dict) -> str:
    w = info["window"]
    dt = info["dt_ms"]
    text = (f"frames {w['start_frame']}–{w['end_frame']} ({w['start_frame'] * dt / 1000:.2f}–"
            f"{w['end_frame'] * dt / 1000:.2f} s)")
    if info["analysis_window_id"]:
        text += f"; reviewed window {info['analysis_window_id']}"
    elif w["given_ms"] is not None:
        text += "; span changed by the reviewer"
    if w["repaired_frames"]:
        text += f"; corrupt last frames repaired: {w['repaired_frames']}"
    return text
