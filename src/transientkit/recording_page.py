"""One self-contained HTML page per analysed recording (single-video mode and study mode).

The page is built from a plain model (see :class:`TraceView` and
:class:`RecordingView`) filled by the single-video report and by the study
pages; this module only formats it. Nothing here measures: every number on
the page is read from the measured tables, except two display aids that are
said to be so on the page: the *average beat* (included beats aligned at
their onset, each scaled 0-1 between its onset and peak values) and the
downsampling of very long traces for drawing.

Figures are inline SVG drawn in the browser from the embedded JSON (as in
SparkSimple's report): they follow the theme, stay sharp at any width and keep
the page small. Only the ROI picture of a video is an inline PNG.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .page_style import (chip, esc, fmt, indicator, is_missing, kv_table, page, sortable_table)

LEVELS = (50, 75, 90)
TABLE_METRICS = ("{p}25", "{p}50", "{p}75", "{p}90", "raw_amplitude", "amplitude", "rise_time", "tau", "tau_r2",
                 "triangulation_90_50", "DI")
# ``amplitude`` is measured on the trace normalised by its p1-p99 range (values near 1; unit ``normalized`` in the
# tables); ``raw_amplitude`` is in camera counts.
SHOWN_UNITS = {"amplitude": "normalised", "raw_amplitude": "counts"}
MAX_POINTS = 40_000  # traces longer than this are drawn from min/max pairs

# Plain-language reading of the QC, cohort and rhythm codes of the tables (unknown codes are shown as they are).
PLAIN = {
    "snr_global_min": "Signal-to-noise ratio below the QC minimum: the trace is too noisy to measure reliably.",
    "stable_capture_1_to_1": "The preparation did not follow the pacing 1:1 (missing or extra beats for the pulses).",
    "drift_percent": "Baseline drift above the QC limit.",
    "saturation_fraction": "Part of the trace is saturated.",
    "terminal_frame_artifact": "Artefact in the last frames of the trace.",
    "approved_manual_qc_exclusion": "Excluded after visual review (see the decisions).",
    "qc_not_eligible": "Did not pass the quality control.",
    "not_uniform": "Rhythm not uniform (alternans, irregular, 2:1…): kept out of the uniform cohort.",
    "not_approved": "Not approved by a review or an inclusion decision.",
    "transient_detectability_below_threshold": "Beat-to-beat similarity (beat_corr) below the lock threshold.",
    "channel_missing": "This channel has no trace file.",
    "channel_truncated": "This channel's file is truncated.",
    "manual_exclusion": "Excluded by a reviewer.",
    "qc_eligible_not_uniform": "Passed QC but the rhythm is not uniform.",
    "uniform_not_locked": "Uniform rhythm, but not approved for the locked cohort.",
    "incomplete_repolarization": "the beat does not return to baseline before the next one",
    "selected_peak_before_principal_rise": "the peak found comes before the main upstroke",
    "unresolved_peak": "no clear peak: the highest point is at the edge of the search window",
    "insufficient_window": "the beat is cut by the end of the window",
    "low_amplitude": "amplitude too low",
    "low_relative_amplitude": "amplitude below the set fraction (60% by default) of the median of the trace's other beats (trace without stimulus pulses)",
    "level_not_reached_in_window": "the level is not reached inside the window",
    "tau_fit_r2_below_0.8": "the decay fit is poor (R² < 0.8)",
    "trace_qc_not_eligible": "the trace did not pass QC",
    "superseded_parent_variant": "replaced by a reviewed window",
    "trace_amplitude_unreliable_manual": "amplitude marked unreliable by a reviewer",
}
TRACE_LEVEL_REASONS = {"trace_qc_not_eligible", "superseded_parent_variant", "trace_amplitude_unreliable_manual"}


def plain(code: object) -> str:
    text = "" if is_missing(code) else str(code)
    return PLAIN.get(text, text.replace("_", " "))


@dataclass
class TraceView:
    """One measured trace (a channel, or a reviewed window of a channel) of a recording.

    Frames are frames of the whole trace (``signal``); ``beats`` has one row
    per beat with ``beat_index``, ``event_frame``, ``onset_frame``,
    ``peak_frame`` (floats, NaN when unresolved), ``accepted`` (bool) and
    ``reason`` (code, blank when accepted); ``metrics`` is wide, one row per
    ``beat_index`` and one column per metric (values as measured).
    """

    key: str
    label: str
    channel: str
    kind: str
    window_id: str
    prefix: str
    dt_ms: float
    signal: np.ndarray
    start: int
    end: int
    beats: pd.DataFrame
    metrics: pd.DataFrame
    primary_metric: str
    pulses_frames: np.ndarray | None = None
    pulse_source: str = ""
    rhythm_class: str = ""
    rhythm_source: str = ""
    automatic_rhythm_class: str = ""
    snr: float | None = None
    beat_corr: float | None = None
    status: tuple[str, str] = ("mu", "")
    status_reasons: list[str] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    accepted_rule: str = "measured beats"
    units: dict[str, str] = field(default_factory=dict)
    extra_rows: list[tuple[str, str]] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    included: pd.DataFrame | None = None  # beat_index x metric: True where the beat's value enters the statistics


@dataclass
class RecordingView:
    id: str
    title: str
    file: str
    record: list[tuple[str, str]]
    status: tuple[str, str]
    traces: list[TraceView]
    warnings: list[tuple[str, str]] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    roi_image: str | None = None
    roi_text: str = ""
    links: list[tuple[str, str, str]] = field(default_factory=list)
    back: tuple[str, str] | None = None
    version: str = ""
    synthetic: bool = False


# ---------------------------------------------------------------------------------------------------------------
# Numbers shown (from the tables) and display aids

def medians(view: TraceView) -> dict[str, tuple[float | None, int]]:
    """Median of each metric over the beats of ``accepted_rule``, with the beat count.

    With ``included`` (study mode) a metric's median uses the beats whose value of that metric is
    included; otherwise the accepted beats.
    """

    out = {}
    accepted = set(view.beats.loc[view.beats.accepted, "beat_index"]) if len(view.beats) else set()
    for column in view.metrics.columns:
        if column == "beat_index":
            continue
        if view.included is not None and column in view.included.columns:
            mask = view.included[column]
            keep = set(mask.index[mask.fillna(False).astype(bool)])
        else:
            keep = accepted
        rows = view.metrics[view.metrics.beat_index.isin(keep)]
        values = pd.to_numeric(rows[column], errors="coerce").dropna()
        out[column] = (float(values.median()) if len(values) else None, int(len(values)))
    return out


def average_beat(view: TraceView) -> dict | None:
    """Display aid: accepted beats aligned at onset, each scaled 0 (onset value) to 1 (peak value), averaged.

    From 15 % of the median beat interval before the onset to 85 % after it, or to 1.15 x the longest median
    duration when that is later (the next beat may then show at the end).
    """

    beats = view.beats
    if not len(beats):
        return None
    use = beats[beats.accepted] if beats.accepted.any() else beats
    use = use[np.isfinite(use.onset_frame.astype(float)) & np.isfinite(use.peak_frame.astype(float))]
    if not len(use):
        return None
    onsets = np.sort(beats.onset_frame.astype(float).dropna().to_numpy())
    if len(onsets) >= 2:
        cycle = float(np.median(np.diff(onsets)))
    else:
        cycle = float(view.end - view.start)
    cycle = max(cycle, 8.0)
    med = medians(view)
    longest = max([v for v, _ in (med.get(f"{view.prefix}{level}", (None, 0)) for level in LEVELS) if v is not None],
                  default=0.0)
    pre = int(round(0.15 * cycle))
    post = int(round(max(0.85 * cycle, 1.15 * longest / view.dt_ms)))
    signal = np.asarray(view.signal, float)
    segments = []
    for onset, peak in zip(use.onset_frame.astype(float), use.peak_frame.astype(float)):
        o, p = int(round(onset)), int(round(peak))
        if o - pre < 0 or o + post >= len(signal) or not 0 <= p < len(signal):
            continue
        base, top = signal[o], signal[p]
        if not np.isfinite(base) or not np.isfinite(top) or abs(top - base) <= 1e-12:
            continue
        segments.append((signal[o - pre:o + post + 1] - base) / (top - base))
    if not segments:
        return None
    stack = np.vstack(segments)
    mean = np.nanmean(stack, axis=0)
    t = (np.arange(-pre, post + 1)) * view.dt_ms
    return {"t": [round(float(v), 3) for v in t], "y": [round(float(v), 4) for v in mean], "n": len(segments),
            "of_accepted": bool(beats.accepted.any())}


def _decimate(signal: np.ndarray) -> tuple[list, float]:
    """Values to draw and frames per value: min/max pairs per bin when the trace is very long."""

    values = np.asarray(signal, float)
    if len(values) <= MAX_POINTS:
        return [float(f"{v:.6g}") if np.isfinite(v) else None for v in values], 1.0
    bins = int(np.ceil(len(values) / (MAX_POINTS / 2)))
    n = len(values) // bins * bins
    blocks = values[:n].reshape(-1, bins)
    pairs = np.column_stack([np.nanmin(blocks, axis=1), np.nanmax(blocks, axis=1)]).ravel()
    return [float(f"{v:.6g}") if np.isfinite(v) else None for v in pairs], bins / 2.0


def _number(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def trace_data(view: TraceView) -> dict:
    values, step = _decimate(view.signal)
    med = medians(view)
    primary = view.primary_metric
    by_beat = view.metrics.set_index("beat_index")[primary] if primary in view.metrics.columns and len(view.metrics) else {}
    beats = []
    for row in view.beats.to_dict("records"):
        value = by_beat.get(row["beat_index"]) if hasattr(by_beat, "get") else None
        beats.append([int(row["beat_index"]), _number(row["event_frame"]), _number(row["onset_frame"]),
                      _number(row["peak_frame"]), bool(row["accepted"]), plain(row["reason"]) if row["reason"] else "",
                      _number(value)])
    avg = average_beat(view)
    if avg is not None:
        avg["med"] = {str(level): med.get(f"{view.prefix}{level}", (None, 0))[0] for level in LEVELS}
    return {
        "key": view.key, "label": view.label, "kind": view.kind, "prefix": view.prefix, "primary": primary,
        "dt": view.dt_ms, "n": int(len(view.signal)), "step": step, "sig": values, "start": int(view.start),
        "end": int(view.end),
        "pulses": None if view.pulses_frames is None else [round(float(p), 2) for p in view.pulses_frames],
        "beats": beats, "avg": avg, "rhythm": view.rhythm_class,
        "alternans": "alternans" in (view.rhythm_class or ""),
        "unit": view.units.get(primary, "ms"),
    }


# ---------------------------------------------------------------------------------------------------------------
# HTML

def _indicators(view: TraceView) -> str:
    med = medians(view)
    parts = []
    status_cls, status_text = view.status
    if status_text:
        short = {"ok": "yes", "no": "no"}.get(status_cls, status_text.split(" ")[0].lower())
        parts.append(indicator("In statistics", esc(short), cls=status_cls,
                               title=status_text + (": " + "; ".join(plain(r) for r in view.status_reasons)
                                                    if view.status_reasons else "")))
    colours = {50: "var(--ac)", 75: "var(--ok)", 90: "var(--lb)"}
    for level in LEVELS:
        name = f"{view.prefix}{level}"
        value, n = med.get(name, (None, 0))
        parts.append(indicator(name, fmt(value, 0), "ms", color=colours[level],
                               title=f"median of {n} {view.accepted_rule}"))
    name = "raw_amplitude" if med.get("raw_amplitude", (None, 0))[0] is not None else "amplitude"
    amp, n_amp = med.get(name, (None, 0))
    parts.append(indicator("Amplitude", fmt(amp, 0 if amp is not None and abs(amp) >= 100 else 2),
                           SHOWN_UNITS[name], color="var(--wn)",
                           title=f"{name}: median of {n_amp} {view.accepted_rule}"))
    rhythm = view.rhythm_class or "–"
    rcls = "w" if any(k in rhythm for k in ("alternans", "irregular", "2:1", "transition")) else ""
    tip = f"rhythm class ({view.rhythm_source or 'automatic'})"
    if view.rhythm_source == "override" and view.automatic_rhythm_class:
        tip += f"; automatic class was {view.automatic_rhythm_class}"
    parts.append(indicator("Rhythm", esc(rhythm), cls=rcls, title=tip))
    n_beats = len(view.beats)
    n_ok = int(view.beats.accepted.sum()) if n_beats else 0
    pulses = None
    if view.pulses_frames is not None:
        p = np.asarray(view.pulses_frames, float)
        pulses = int(np.sum((p >= view.start) & (p <= view.end)))
    beats_text = f"{n_ok}/{n_beats}"
    parts.append(indicator("Beats ok / all", beats_text, cls="ok" if n_beats and n_ok == n_beats else ("no" if n_beats and n_ok == 0 else ""),
                           title=f"{n_ok} accepted of {n_beats} beats measured"))
    parts.append(indicator("Pulses", "–" if pulses is None else str(pulses),
                           cls="w" if pulses is None else "", title=f"stimulus pulses in the analysed window ({view.pulse_source or 'none'})"))
    parts.append(indicator("SNR", fmt(view.snr, 1), title="signal-to-noise ratio of the trace"))
    parts.append(indicator("beat_corr", fmt(view.beat_corr, 3), title="median beat-to-beat correlation (transient detectability)"))
    return "".join(parts)


def _warn_list(items: Sequence[tuple[str, str]]) -> str:
    if not items:
        return ""
    label = {"no": "Excluded.", "w": "Warning.", "i": "Note."}
    return '<ul class="warns">' + "".join(
        f'<li class="{cls}"><b>{label.get(cls, "Warning.")}</b> {esc(text)}</li>' for cls, text in items) + "</ul>"


def _beat_table(view: TraceView) -> str:
    names = [m.format(p=view.prefix) for m in TABLE_METRICS]
    names = [m for m in names if m in view.metrics.columns]
    metrics = view.metrics.set_index("beat_index") if len(view.metrics) else pd.DataFrame()
    columns = [("beat", "Beat"), ("time", "Time (s)"), ("status", "Status"), ("reason", "Reason")] + \
              [(m, f"{m} ({SHOWN_UNITS.get(m, view.units.get(m, ''))})" if m in SHOWN_UNITS or view.units.get(m)
                else m) for m in names]
    rows = []
    for b in view.beats.to_dict("records"):
        t = _number(b["event_frame"])
        t = None if t is None else t * view.dt_ms / 1000.0
        status = chip("accepted", "ok") if b["accepted"] else chip("excluded", "no")
        row = [(f'<span class="mono">{int(b["beat_index"])}</span>', int(b["beat_index"])), (fmt(t, 3), t),
               (status, 1 if b["accepted"] else 0), (esc(plain(b["reason"])) if b["reason"] else "", b["reason"] or "")]
        for m in names:
            v = _number(metrics.at[b["beat_index"], m]) if b["beat_index"] in metrics.index else None
            row.append((fmt(v, 3 if m in ("tau_r2", "amplitude") else (0 if m == "raw_amplitude" else 1)), v))
        rows.append(row)
    attrs = [{"data-b": str(int(b["beat_index"])), "data-t": view.key, **({} if b["accepted"] else {"class": "out"})}
             for b in view.beats.to_dict("records")]
    return sortable_table(columns, rows, f"Beats of {view.label}", numeric=["beat", "time", *names], wrap=["reason"],
                          row_attrs=attrs, frozen=2)


def _decision_table(decisions: list[dict]) -> str:
    if not decisions:
        return '<p class="sub">No reviewer decision applies to this recording.</p>'
    rows = [[(esc(d.get("trace", "")), d.get("trace", "")), (esc(d.get("kind", "")), d.get("kind", "")),
             (esc(d.get("what", "")), d.get("what", "")), (esc(d.get("reason", "")), d.get("reason", ""))]
            for d in decisions]
    return sortable_table([("trace", "Trace"), ("kind", "Decision"), ("what", "What"), ("reason", "Reason")], rows,
                          "Decisions applied", wrap=["what", "reason"])


def _trace_section(view: TraceView, index: int, roi_html: str, decisions: list[dict]) -> tuple[str, str]:
    """(Recording-tab block, Analysis-tab block) of one trace."""

    hidden = "" if index == 0 else " hidden"
    k = esc(view.key)
    window = (f"frames {view.start}–{view.end} ({fmt(view.start * view.dt_ms / 1000, 2)}–"
              f"{fmt(view.end * view.dt_ms / 1000, 2)} s) of {len(view.signal)}; frame period {fmt(view.dt_ms, 3)} ms")
    if view.pulses_frames is None:
        pulses = "none: events come from detection on the trace alone"
    else:
        p = np.asarray(view.pulses_frames, float)
        inside = int(np.sum((p >= view.start) & (p <= view.end)))
        pulses = f"{inside} in the analysed window ({len(p)} in all; {esc(view.pulse_source) or 'given'})"
    n_ok = int(view.beats.accepted.sum()) if len(view.beats) else 0
    trace_decisions = [d for d in decisions if d.get("trace") in ("", view.label, view.channel)]
    steps = (
        '<ol class="steps">'
        f'<li><div><p class="h3">Region of interest</p>{roi_html}</div></li>'
        f'<li><div><p class="h3">Analysed window and stimulus pulses</p>'
        f'{kv_table([("Window", esc(window)), ("Pulses", pulses), *view.extra_rows], "Window")}</div></li>'
        f'<li><div><p class="h3">Beats detected on the trace</p>'
        f'<p class="sub">{len(view.beats)} beats measured, {n_ok} accepted ({esc(view.accepted_rule)}). '
        'Click a beat to find it in the beat table.</p>'
        f'<div id="fig-trace-{k}" class="figbox"></div>'
        '<div class="row leg"><span><i class="sw" style="background:var(--sig)"></i>trace (camera counts)</span>'
        '<span><i class="sw" style="background:var(--acs);border:1px solid var(--ac)"></i>analysed window</span>'
        '<span><i class="sw" style="background:var(--lb)"></i>stimulus pulse</span>'
        '<span><i class="sw" style="background:var(--ok);border-radius:50%"></i>accepted beat (peak)</span>'
        '<span><i class="sw" style="background:var(--no);border-radius:50%"></i>excluded beat</span></div></div></li>'
        f'<li><div><p class="h3">Decisions applied</p>{_decision_table(trace_decisions)}</div></li>'
        "</ol>")
    status_cls, status_text = view.status
    status_card = {"ok": "ok", "no": "no", "w": "wn"}.get(status_cls, "ac")
    warn = _warn_list(view.warnings)
    rec = (f'<div data-trace="{k}"{hidden} class="vw">'
           + (f'<div class="card {status_card}"><p class="h2">{esc(view.label)}: {esc(status_text) or "notes"}</p>{warn}</div>'
              if warn else "")
           + f'<div class="card ac"><p class="h2">What was done — {esc(view.label)}</p>{steps}</div></div>')
    links = "".join(f'<li><a href="{esc(href)}">{esc(label)}</a></li>' for label, href in view.links)
    ana = (f'<div data-trace="{k}"{hidden} class="vw">'
           '<div class="gr">'
           f'<div class="card ok"><p class="h2">Average beat with the {esc(view.prefix)} levels</p>'
           f'<div id="fig-avg-{k}" class="figbox"></div><p class="sub" id="avg-note-{k}"></p></div>'
           f'<div class="card lb"><p class="h2">Beat-to-beat {esc(view.primary_metric)}</p>'
           f'<div id="fig-b2b-{k}" class="figbox"></div><p class="sub" id="b2b-note-{k}"></p></div>'
           '</div>'
           f'<div class="card"><div class="spread"><p class="h2">Beats — {esc(view.label)}</p>'
           f'<button type="button" class="btn" data-csv="{k}">Download these rows (CSV)</button></div>'
           f'{_beat_table(view)}<p class="sub">Values as measured (ms unless stated). Medians in the header use '
           f'{esc(view.accepted_rule)}.</p>'
           + (f'<p class="h3">Tables with every row of this trace</p><ul>{links}</ul>' if links else "")
           + "</div></div>")
    return rec, ana


SCRIPT = r"""
var D=JSON.parse($("embedded-data").textContent),T={};D.traces.forEach(function(t){T[t.key]=t});
var cur=D.traces.length?D.traces[0].key:null,tab="rec";
function css(v){return getComputedStyle($("app")).getPropertyValue(v).trim()}
function showTrace(k){cur=k;document.querySelectorAll("[data-trace]").forEach(function(e){e.hidden=e.getAttribute("data-trace")!==k});
 document.querySelectorAll("[data-pick]").forEach(function(b){b.setAttribute("aria-pressed",b.getAttribute("data-pick")===k?"true":"false")});draw()}
function frameTime(t,f){return f*t.dt/1000}
function drawTrace(t){
 var box=$("fig-trace-"+t.key);if(!box)return;var W=widthOf(box),H=Math.round(Math.min(340,Math.max(220,W*0.28)));
 var a0=Math.max(0,Math.floor(t.start/t.step)),a1=Math.min(t.sig.length,Math.ceil((t.end+1)/t.step));
 var v=t.sig.slice(a0,a1).filter(function(x){return x!=null}).sort(function(x,y){return x-y});if(!v.length){box.innerHTML='<p class="nodata">No values.</p>';return}
 var lo=v[Math.floor(0.002*(v.length-1))],hi=v[Math.ceil(0.998*(v.length-1))],pad=(hi-lo)*0.06||1,clipped=false;
 var yt=niceTicks(lo-pad,hi+pad*2.2,5),dur=(t.n-1)*t.dt/1000,p=plot({W:W,H:H,xt:niceTicks(0,dur,Math.max(4,Math.round(W/120))),xr:[0,dur],yt:yt,xlab:"time (s)",l:66});
 var s=svgOpen(W,H,"Trace of "+t.label+" with the analysed window, pulses and beats")+p.s;
 s+='<rect x="'+p.X(frameTime(t,t.start)).toFixed(1)+'" y="'+p.t+'" width="'+Math.max(1,p.X(frameTime(t,t.end))-p.X(frameTime(t,t.start))).toFixed(1)+'" height="'+(H-p.t-p.b)+'" style="fill:var(--acs);stroke:var(--ac);stroke-opacity:.35"/>';
 if(t.pulses){t.pulses.forEach(function(f){if(f<0||f>t.n-1)return;var x=p.X(frameTime(t,f)).toFixed(1);s+='<line x1="'+x+'" x2="'+x+'" y1="'+(H-p.b-9)+'" y2="'+(H-p.b)+'" style="stroke:var(--lb);stroke-width:1.5"/>'})}
 var yMin=yt[0],yMax=yt[yt.length-1],cy=function(w){if(w<yMin){clipped=true;return p.Y(yMin)}if(w>yMax){clipped=true;return p.Y(yMax)}return p.Y(w)};
 var px=W-p.l-p.r,per=t.sig.length/px,d="";
 // Up to 3 samples per pixel: every sample as one polyline. Above: per pixel column the min and the max, in the
 // order they occur, joined to the previous column (one continuous envelope line; breaks only at missing values).
 if(per>3){var first=true;for(var c=0;c<px;c++){var a=Math.floor(c*per),b=Math.min(t.sig.length,Math.floor((c+1)*per)),mn=Infinity,mx=-Infinity,imn=-1,imx=-1,gap=false;
   for(var i=a;i<b;i++){var w=t.sig[i];if(w==null){gap=true;continue}if(w<mn){mn=w;imn=i}if(w>mx){mx=w;imx=i}}
   if(imn<0){first=true;continue}if(gap&&!first&&t.sig[a]==null)first=true;
   var x=(p.l+c+0.5).toFixed(1),y1=cy(imn<=imx?mn:mx),y2=cy(imn<=imx?mx:mn);
   d+=(first?"M":"L")+x+","+y1.toFixed(1)+(mn<mx?"L"+x+","+y2.toFixed(1):"");first=false}}
 else{var first=true;t.sig.forEach(function(w,i){if(w==null){first=true;return}d+=(first?"M":"L")+p.X(frameTime(t,i*t.step)).toFixed(1)+","+cy(w).toFixed(1);first=false})}
 s+='<path d="'+d+'" style="fill:none;stroke:var(--sig);stroke-width:1.1;stroke-linejoin:round"/>';
 t.beats.forEach(function(b){var f=b[3]!=null?b[3]:b[1];if(f==null)return;var i=Math.round(f/t.step);var w=null;for(var j=0;j<3&&w==null;j++){w=t.sig[Math.min(t.sig.length-1,i+j)]}if(w==null)return;
  var x=p.X(frameTime(t,f)),y=cy(w)-7,col=b[4]?"var(--ok)":"var(--no)",tip="Beat "+b[0]+(b[4]?": accepted":": excluded — "+b[5])+(b[6]!=null?"; "+t.primary+" "+fm(b[6],1)+" "+t.unit:"");
  s+='<g class="bk" tabindex="0" role="button" data-beat="'+b[0]+'" aria-label="'+esc(tip)+'"><title>'+esc(tip)+'</title>'+(b[4]?'<circle cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="4.5" style="fill:'+col+';stroke:var(--surf);stroke-width:1.5"/>'
   :'<path d="M'+(x-4.5).toFixed(1)+","+(y-4.5).toFixed(1)+"l9,9m0,-9l-9,9" +'" style="stroke:'+col+';stroke-width:2.6"/>')+"</g>"});
 if(clipped)s+='<text class="tx" x="'+(W-p.r-4)+'" y="'+(p.t+12)+'" text-anchor="end">y axis: 0.2–99.8 % of the analysed window; values outside are drawn at the edge</text>';
 box.innerHTML=s+"</svg>"}
function drawAvg(t){
 var box=$("fig-avg-"+t.key),note=$("avg-note-"+t.key);if(!box)return;var a=t.avg;
 if(!a){box.innerHTML='<p class="nodata">No beat with a resolved onset and peak.</p>';note.textContent="";return}
 var W=widthOf(box),H=Math.round(Math.min(320,Math.max(220,W*0.55)));
 var ys=a.y.filter(function(v){return v!=null}),lo=Math.min(-0.1,Math.min.apply(null,ys)),hi=Math.max(1.1,Math.max.apply(null,ys));
 var p=plot({W:W,H:H,xt:niceTicks(a.t[0],a.t[a.t.length-1],5),xr:[a.t[0],a.t[a.t.length-1]],yt:niceTicks(lo,hi,5),xlab:"time from onset (ms)",ylab:"scaled (onset 0, peak 1)",l:46});
 var s=svgOpen(W,H,"Average beat of "+t.label)+p.s,cols={"50":"var(--ac)","75":"var(--ok)","90":"var(--lb)"};
 ["50","75","90"].forEach(function(L){var lev=1-(+L)/100,y=p.Y(lev).toFixed(1);s+='<line x1="'+p.l+'" x2="'+(W-p.r)+'" y1="'+y+'" y2="'+y+'" style="stroke:'+cols[L]+';stroke-dasharray:5 4;stroke-width:1.2"/>';
  var m=a.med[L];if(m!=null&&m>=a.t[0]&&m<=a.t[a.t.length-1]){var x=p.X(m).toFixed(1);s+='<line x1="'+x+'" x2="'+x+'" y1="'+p.t+'" y2="'+(H-p.b)+'" style="stroke:'+cols[L]+';stroke-width:1.5"/><circle cx="'+x+'" cy="'+y+'" r="4" style="fill:'+cols[L]+'"/>'
   +'<text class="txs" x="'+(+x>W-p.r-110?+x-5:+x+5)+'" y="'+(+y-6)+'" text-anchor="'+(+x>W-p.r-110?"end":"start")+'" style="fill:'+cols[L]+'">'+t.prefix+L+" "+fm(m,0)+' ms</text>'}});
 var d="",first=true;a.y.forEach(function(v,i){if(v==null){first=true;return}d+=(first?"M":"L")+p.X(a.t[i]).toFixed(1)+","+p.Y(v).toFixed(1);first=false});
 s+='<path d="'+d+'" style="fill:none;stroke:var(--sig);stroke-width:2"/>';
 box.innerHTML=s+"</svg>";
 note.textContent="Mean of "+a.n+(a.of_accepted?" accepted":"")+" beats aligned at their onset, each scaled between its onset and peak values (a display aid, not a measurement). Dashed: "+t.prefix+"50/75/90 levels (50, 25, 10 % of the amplitude); vertical lines: median "+t.prefix+" of the accepted beats, measured from the onset."}
function drawB2B(t){
 var box=$("fig-b2b-"+t.key),note=$("b2b-note-"+t.key);if(!box)return;var pts=t.beats.filter(function(b){return b[6]!=null});
 if(!pts.length){box.innerHTML='<p class="nodata">No '+esc(t.primary)+' measured.</p>';note.textContent="";return}
 var W=widthOf(box),H=Math.round(Math.min(320,Math.max(220,W*0.55))),vs=pts.map(function(b){return b[6]}),lo=Math.min.apply(null,vs),hi=Math.max.apply(null,vs),pad=(hi-lo)*0.15||5;
 var bi=t.beats.map(function(b){return b[0]}),x0=Math.min.apply(null,bi),x1=Math.max.apply(null,bi);if(x1===x0)x1=x0+1;
 var p=plot({W:W,H:H,xt:niceTicks(x0,x1,Math.min(8,Math.max(2,x1-x0))),xr:[x0,x1],yt:niceTicks(lo-pad,hi+pad,5),xlab:"beat",ylab:t.primary+" ("+t.unit+")",l:52});
 var s=svgOpen(W,H,"Beat-to-beat "+t.primary+" of "+t.label)+p.s,d="",first=true;
 pts.forEach(function(b){if(!b[4]){first=true;return}d+=(first?"M":"L")+p.X(b[0]).toFixed(1)+","+p.Y(b[6]).toFixed(1);first=false});
 s+='<path d="'+d+'" style="fill:none;stroke:var(--mu);stroke-width:1"/>';
 pts.forEach(function(b){var x=p.X(b[0]).toFixed(1),y=p.Y(b[6]).toFixed(1),tip="Beat "+b[0]+": "+fm(b[6],1)+" "+t.unit+(b[4]?"":" (excluded — "+b[5]+")");
  s+='<g class="bk" tabindex="0" role="button" data-beat="'+b[0]+'" aria-label="'+esc(tip)+'"><title>'+esc(tip)+'</title><circle cx="'+x+'" cy="'+y+'" r="4" style="fill:'+(b[4]?"var(--ok)":"var(--surf)")+';stroke:'+(b[4]?"var(--ok)":"var(--no)")+';stroke-width:2"/></g>'});
 box.innerHTML=s+"</svg>";
 note.textContent=(t.alternans?"Rhythm "+t.rhythm+": long and short beats alternate. ":"")+"Filled: accepted beats (joined); open orange-red: excluded."}
function draw(){if(!cur)return;var t=T[cur];if(tab==="rec")drawTrace(t);else{drawAvg(t);drawB2B(t)}}
function onTab(id){tab=id==="ana"?"ana":"rec";draw()}
function onTheme(){}
function findBeat(b){
 if(tab!=="ana")setTab("ana");
 var row=document.querySelector('[data-trace="'+cur+'"] tr[data-b="'+b+'"]');if(!row)return;
 document.querySelectorAll("tr.sel").forEach(function(r){r.classList.remove("sel")});row.classList.add("sel");row.scrollIntoView({block:"nearest"});
 var btn=row.querySelector("td");if(btn){row.tabIndex=-1;row.focus({preventScroll:true})}}
function csvRows(k){var host=document.querySelector('[data-trace="'+k+'"] table');if(!host)return "";var out=[];
 host.querySelectorAll("tr").forEach(function(r){out.push(Array.prototype.map.call(r.children,function(c){var v=c.hasAttribute("data-v")?c.getAttribute("data-v"):c.textContent.replace(/[▲▼]/g,"").trim();return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}).join(","))});
 return "recording_id="+D.id+"\n"+out.join("\n")+"\n"}
document.addEventListener("click",function(e){
 var g=e.target.closest("[data-pick],[data-beat],[data-csv]");if(!g)return;
 if(g.hasAttribute("data-pick")){showTrace(g.getAttribute("data-pick"));return}
 if(g.hasAttribute("data-csv")){var k=g.getAttribute("data-csv"),blob=new Blob([csvRows(k)],{type:"text/csv"}),a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=(D.id+"_"+k+"_beats.csv").replace(/[^\w.\-]+/g,"_");document.body.appendChild(a);a.click();setTimeout(function(){URL.revokeObjectURL(a.href);a.remove()},0);return}
 if(g.hasAttribute("data-beat")){findBeat(g.getAttribute("data-beat"))}});
document.addEventListener("keydown",function(e){var g=e.target.closest&&e.target.closest("[data-beat]");if(g&&(e.key==="Enter"||e.key===" ")){e.preventDefault();findBeat(g.getAttribute("data-beat"))}});
var rz=null;window.addEventListener("resize",function(){clearTimeout(rz);rz=setTimeout(draw,150)});
draw();
"""


def render(view: RecordingView, *, created: str | None = None) -> str:
    """The page of one recording (HTML text)."""

    created = created or _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    roi_html = (f'<figure><img class="fig" src="{view.roi_image}" alt="ROI over the reference image"></figure>'
                if view.roi_image else "") + (f'<p class="sub">{view.roi_text}</p>' if view.roi_text else "")
    if not roi_html:
        roi_html = '<p class="sub">No ROI information.</p>'
    picker = ""
    if len(view.traces) > 1:
        picker = ('<div class="card ac"><div class="spread"><p class="h2">Trace</p><div class="seg" role="group" '
                  'aria-label="Trace shown">' + "".join(
                      f'<button type="button" data-pick="{esc(t.key)}" aria-pressed="{"true" if i == 0 else "false"}">'
                      f'{esc(t.label)} {chip(t.status[1], t.status[0]) if t.status[1] else ""}</button>'
                      for i, t in enumerate(view.traces)) + "</div></div></div>")
    rec_blocks, ana_blocks = [], []
    for i, trace in enumerate(view.traces):
        rec, ana = _trace_section(trace, i, roi_html, view.decisions)
        rec_blocks.append(rec)
        ana_blocks.append(ana)
    status_cls, status_text = view.status
    record_card = (f'<div class="card {"ok" if status_cls == "ok" else ("no" if status_cls == "no" else "ac")}">'
                   f'<p class="h2">Record</p>{kv_table(view.record, "Record")}</div>')
    warn_card = (f'<div class="card wn"><p class="h2">Warnings</p>{_warn_list(view.warnings)}</div>'
                 if view.warnings else "")
    links = "".join(f'<li><a href="{esc(href)}">{esc(label)}</a>{" — " + esc(note) if note else ""}</li>'
                    for label, href, note in view.links)
    links_card = f'<div class="card"><p class="h2">Tables</p><ul>{links}</ul></div>' if links else ""
    if not view.traces:
        rec_blocks = ['<p class="nodata">No trace of this recording was measured.</p>']
    rec_panel = record_card + warn_card + picker + "".join(rec_blocks)
    ana_panel = picker + "".join(ana_blocks) + links_card
    indicators = "".join(f'<div data-trace="{esc(t.key)}" style="display:contents"{"" if i == 0 else " hidden"}>'
                         f'{_indicators(t)}</div>' for i, t in enumerate(view.traces))
    chips = chip(status_text, status_cls) if status_text else ""
    if view.synthetic:
        chips += chip("Synthetic data", "i")
    if view.back:
        chips = f'<a class="btn" href="{esc(view.back[1])}">{esc(view.back[0])}</a>' + chips
    meta = [(k, v) for k, v in view.record if k in ("Group", "Condition", "Frequency", "Date")]
    data = {"id": view.id, "traces": [trace_data(t) for t in view.traces]}
    return page(title=f"{view.title} — TransientKit", name=view.title, subtitle=esc(view.file), meta=meta, chips=chips,
                version=view.version, indicators=indicators, tabs=[("rec", "Recording"), ("ana", "Analysis")],
                panels=[rec_panel, ana_panel], data=data, script=SCRIPT,
                foot=f"Written {esc(created)} by {esc(view.version)}. Every value comes from the measured tables; "
                     "the average beat and the drawing of long traces are display aids.")


def write(path: Path, view: RecordingView, **kwargs) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(render(view, **kwargs), encoding="utf-8")
    return Path(path)
