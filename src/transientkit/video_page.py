"""The page of one video (``report.html``): every measured channel visible at once, no channel switch.

Recording tab, top to bottom: one row of header tiles per channel; the record; the ROI picture once; the traces
stacked on one time axis, with the beat-by-beat chart directly below on the same axis (checkboxes switch each
variable on or off); the beat table, one row per cycle with the channels side by side, linked both ways with the
figures; what was done, channels in columns; the notes and warnings, each naming its channel. The Analysis tab
shows per channel, side by side, the average beat with its duration levels, the primary duration beat by beat and
the full beat table.

Every number comes from the measured tables (``beats.csv`` as written); the average beat and the drawing of long
traces are display aids and say so. Figures are inline SVG in the paper style of the PNG files (white
background, left and bottom axes only, no grid, one colour per channel); the page loads nothing and works opened
from disk.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import pandas as pd

from .figure_style import channel_colors
from .page_style import esc, fmt, indicator, kv_table, page
from .recording_page import LEVELS, _beat_table, _decimate, average_beat, medians, plain
from .region_page import region_tabs

if TYPE_CHECKING:  # pragma: no cover
    from .readers import Recording
    from .recording_page import TraceView
    from .video import ChannelOutput

TABLE_LEVELS = (50, 75, 90)

# Every per-beat metric of beats.csv shown on the page, in groups: (group key, group title, [(column, label, unit)]).
# "{p}" is the duration prefix of the channel (APD for voltage, CTD for calcium). Units as written in beats.csv
# (per_s: 1/s, camera_counts: counts). The CSV has the rest (onset variants of amplitude, tau_n_points, landmarks).
METRIC_GROUPS = (
    ("tim", "Timing", (("interval_ms", "RR interval", "ms"), ("DI", "Diastolic interval", "ms"),
                       ("rise_time", "Rise time", "ms"), ("trough_to_peak_time", "Trough to peak", "ms"))),
    ("dur", "Durations", (("{p}25", "{p}25", "ms"), ("{p}50", "{p}50", "ms"), ("{p}75", "{p}75", "ms"),
                          ("{p}90", "{p}90", "ms"), ("triangulation_90_50", "Triangulation 90-50", "ms"),
                          ("triangulation_90_25", "Triangulation 90-25", "ms"))),
    ("rel", "Relaxation", (("RT25", "RT25", "ms"), ("RT50", "RT50", "ms"), ("RT75", "RT75", "ms"),
                           ("RT90", "RT90", "ms"), ("tau", "Tau", "ms"), ("inverse_tau", "1/tau", "1/s"),
                           ("tau_r2", "Tau fit R2", "R2"),
                           ("repolarization_at_next_beat_pct", "Return at next beat", "%"))),
    ("rate", "Rates", (("max_rate_of_rise_raw", "Max rate of rise", "counts/s"),
                       ("max_rate_of_relaxation_raw", "Max rate of relaxation", "counts/s"),
                       ("max_rate_of_rise_normalized", "Max rate of rise, normalised", "1/s"),
                       ("max_rate_of_relaxation_normalized", "Max rate of relaxation, normalised", "1/s"))),
    ("amp", "Amplitude", (("amplitude", "Amplitude", "norm."), ("raw_amplitude", "Raw amplitude", "counts"),
                          ("amplitude_1", "Amplitude 1", "counts"), ("amplitude_2", "Amplitude 2", "counts"))),
)
DIGITS = {"ms": 1, "1/s": 2, "R2": 3, "%": 1, "counts/s": 0, "norm.": 3, "counts": 1}
DASHES = ("2 3", "7 3", "9 3 2 3", "1 2", "5 2 1 2", "")
SHAPES = ("sq", "di", "tr", "x", "ci")


def line_style(prefix: str, column: str, position: int) -> tuple[str, str]:
    """(dash, marker) of a metric in the chart: the 75 % duration solid with circles, as before; the others by
    their position within their group."""

    if column == f"{prefix}75":
        return "", "ci"
    return DASHES[position % (len(DASHES) - 1)], SHAPES[position % (len(SHAPES) - 1)]


def _positions(metrics) -> list[int]:
    seen: dict[str, int] = {}
    out = []
    for group, *_ in metrics:
        out.append(seen.get(group, 0))
        seen[group] = out[-1] + 1
    return out


def channel_metrics(prefix: str, extra: Sequence[tuple[str, str, str, str]] = ()) -> list[tuple[str, str, str, str, str]]:
    """``[(group, group title, column, label, unit)]`` of one channel, in page order. ``extra``: more metrics
    ``(group, column, label, unit)``, each placed at the end of its group (the region tabs add F0 and dF/F0)."""

    out = []
    for group, title, metrics in METRIC_GROUPS:
        out += [(group, title, column.format(p=prefix), label.format(p=prefix), unit) for column, label, unit in metrics]
        out += [(group, title, column, label, unit) for g, column, label, unit in extra if g == group]
    return out


def metric_title(label: str, unit: str) -> str:
    return f"{label} ({unit})" if unit and unit != "R2" else label


def _status_note(row, column: str) -> str:
    """The status and reason of one value when it is not ``measured`` (shown on hover)."""

    status = row.get(f"{column}_status")
    if not isinstance(status, str) or not status or status == "measured":
        return ""
    reason = row.get(f"{column}_reason")
    return f"{status.replace('_', ' ')}" + (f": {plain(reason)}" if isinstance(reason, str) and reason else "")


def _num(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _reason(code, parameters) -> str:
    from .report import plain_beat_reason

    if not isinstance(code, str) or not code:
        return ""
    return plain_beat_reason(code, parameters) if code == "low_relative_amplitude" else plain(code)


def beat_rows(output: "ChannelOutput", prefix: str, beats: pd.DataFrame, metrics) -> list[dict]:
    """The embedded beats of one channel (one region in the region tabs): cycle, beat, time, peak frame, status,
    reason, the 75 % duration and every metric of ``metrics``."""

    dt = float(output.summary["dt_ms"])
    start = int(output.summary["window"]["start_frame"])
    rows = []
    for b in beats.to_dict("records"):
        event = _num(b.get("event_frame_trace"))
        peak = _num(b.get("peak_time_ms"))
        peak_frame = start + peak / dt if peak is not None else event
        rows.append({
            "c": int(b["cycle"]), "b": None if _num(b.get("beat")) is None else int(b["beat"]),
            "t": None if event is None else event * dt / 1000.0, "pf": peak_frame,
            "ok": bool(b.get("accepted")), "why": _reason(b.get("exclusion_reason"), output.result.parameters),
            "v75": _num(b.get(f"{prefix}75")),
            "m": {column: _num(b.get(column)) for _, _, column, _, _ in metrics},
        })
    return rows


def chart_series(prefix: str, metrics) -> list[list]:
    """Chart series of one channel: ``[column, label, unit, dash, marker]``."""

    return [[column, label, unit, *line_style(prefix, column, i)]
            for i, (_, _, column, label, unit) in zip(_positions(metrics), metrics)]


def channel_data(output: "ChannelOutput", view: "TraceView", beats: pd.DataFrame, color: str) -> dict:
    """The embedded data of one channel: decimated trace, pulses, beats (with their cycle) and average beat."""

    prefix = view.prefix
    metrics = channel_metrics(prefix)
    dt = float(output.summary["dt_ms"])
    values, step = _decimate(view.signal)
    rows = beat_rows(output, prefix, beats, metrics)
    avg = average_beat(view)
    if avg is not None:
        med = medians(view)
        avg["med"] = {str(level): med.get(f"{prefix}{level}", (None, 0))[0] for level in LEVELS}
    return {"key": output.name, "name": output.name, "kind": output.kind, "prefix": prefix, "color": color,
            "label": f"{output.name} {output.kind}", "dt": dt, "n": int(len(view.signal)), "step": step,
            "sig": values, "start": int(view.start), "end": int(view.end),
            "pulses": None if view.pulses_frames is None else [round(float(p), 2) for p in view.pulses_frames],
            "beats": rows, "avg": avg, "rhythm": view.rhythm_class,
            # chart series: [column, label, unit, dash, marker]
            "series": chart_series(prefix, metrics)}


# ---------------------------------------------------------------------------------------------------------------
# HTML pieces

def header_rows(views: Sequence["TraceView"], outputs: Sequence["ChannelOutput"], colors: Mapping[str, str]) -> list[str]:
    rows = []
    for view, output in zip(views, outputs):
        med = medians(view)
        parts = [indicator("Channel", f"{esc(output.name)}<small>{esc(output.kind)}</small>", cls="chn",
                           color=colors[output.name], title=f"{output.name}: {output.kind}")]
        for level in LEVELS:
            name = f"{view.prefix}{level}"
            value, n = med.get(name, (None, 0))
            parts.append(indicator(name, fmt(value, 0), "ms", color=colors[output.name],
                                   title=f"median of {n} {view.accepted_rule}"))
        rhythm = view.rhythm_class or "–"
        rcls = "w" if any(k in rhythm for k in ("alternans", "irregular", "2:1", "transition")) else ""
        parts.append(indicator("Rhythm", esc(rhythm), cls=rcls, title=f"rhythm class ({view.rhythm_source or 'automatic'})"))
        n_beats = len(view.beats)
        n_ok = int(view.beats.accepted.sum()) if n_beats else 0
        parts.append(indicator("Beats ok / all", f"{n_ok}/{n_beats}",
                               cls="ok" if n_beats and n_ok == n_beats else ("no" if n_beats and n_ok == 0 else ""),
                               title=f"{n_ok} beats with a measured {view.primary_metric} of {n_beats}"))
        rows.append("".join(parts))
    return rows


def cycle_table(beats: pd.DataFrame, outputs: Sequence["ChannelOutput"], views: Sequence["TraceView"],
                colors: Mapping[str, str], *, box_id: str = "cycle-box", row_attr: str = "data-cyc",
                extra: Sequence[tuple[str, str, str, str]] = (), caption: str = "Beats",
                digits: Mapping[str, int] | None = None) -> str:
    """The beats, one panel per channel side by side (stacked in a narrow window; one channel: full width).

    Each panel is a table of that channel's metrics in groups (timing, durations, relaxation, rates, amplitude),
    one row per cycle of the recording (an empty row where the channel has no beat in that cycle), so the rows of
    the panels line up; the panels scroll down together and sideways each on its own. Frozen on the left of each
    panel: the cycle, with the channel's marker (filled: beat included; open: excluded, the reason on hover), and
    the time of the channel's beat. Grey row: that channel's beat is excluded. A value that is not measured shows
    its status and reason on hover.

    The region tabs reuse it with their own ``box_id``, a row attribute of their own (``row_attr``, so a click on a
    row stays in that tab), ``extra`` metrics (see ``channel_metrics``), ``caption`` (``"Beats of L1"``) in the
    labels and ``digits`` per column (the unit's digits otherwise)."""

    if not len(beats):
        return '<p class="nodata">No beat was detected.</p>'
    cycles = sorted(int(c) for c in beats.cycle.unique())
    by_channel = {name: frame.set_index("cycle") for name, frame in beats.groupby("channel", sort=False)}
    panels = []
    for output, view in zip(outputs, views):
        cols = [("b", "#", "", "id")]
        cols += [(column, metric_title(label, unit), unit, group) for group, _, column, label, unit
                 in channel_metrics(view.prefix, extra)]
        starts = {i for i in range(1, len(cols)) if cols[i][3] != cols[i - 1][3]}
        bands = ['<th class="plain fz fzl mg-id" scope="colgroup" colspan="2"><span class="stk">Cycle</span></th>',
                 '<th class="plain mg-id" scope="colgroup">Beat</th>']
        for group, title, _ in METRIC_GROUPS:
            n = sum(1 for c in cols if c[3] == group)
            bands.append(f'<th class="plain gs mg-{group}" scope="colgroup" colspan="{n}"><span class="stk">'
                         f'{esc(title)}</span></th>')
        heads = ['<th scope="col" class="n fz mg-id">Cycle</th>', '<th scope="col" class="n fz fzl mg-id">t (s)</th>']
        heads += [f'<th scope="col" class="n {"gs " if i in starts else ""}mg-{group}">{esc(title)}</th>'
                  for i, (_, title, _, group) in enumerate(cols)]
        frame = by_channel.get(output.name)
        dt = output.summary["dt_ms"]
        body = []
        for cycle in cycles:
            row = frame.loc[cycle] if frame is not None and cycle in frame.index else None
            if isinstance(row, pd.DataFrame):  # never expected: one beat per channel and cycle
                row = row.iloc[0]
            if row is None:
                cells = [f'<td class="n fz" data-v="{cycle}"><span class="mono">{cycle}</span></td>',
                         '<td class="n fz fzl na" data-v="">–</td>']
                cells += [f'<td class="n {"gs " if i in starts else ""}mg-{g} na" data-v="">–</td>'
                          for i, (_, _, _, g) in enumerate(cols)]
                body.append(f'<tr {row_attr}="{cycle}" class="none" tabindex="0">' + "".join(cells) + "</tr>")
                continue
            ok = bool(row["accepted"])
            why = _reason(row.get("exclusion_reason"), output.result.parameters)
            excluded = "" if ok else f"Excluded: {why or 'not measured'}"
            event = _num(row.get("event_frame_trace"))
            time = None if event is None else event * dt / 1000
            beat = _num(row.get("beat"))
            what = f"{output.name} beat {'' if beat is None else int(beat)}: " + ("included" if ok else excluded)
            marker = (f'<span class="bm {"ok" if ok else "ex"}" style="--c:{colors[output.name]}" title="{esc(what)}" '
                      f'role="img" aria-label="{esc(what)}"></span>')
            cells = [f'<td class="n fz" data-v="{cycle}"><span class="mono">{cycle}</span>{marker}</td>',
                     f'<td class="n fz fzl" data-v="{"" if time is None else repr(float(time))}">'
                     f'{"–" if time is None else fmt(time, 3)}</td>']
            for i, (key, title, unit, group) in enumerate(cols):
                cls = ("gs " if i in starts else "") + f"mg-{group}"
                if key == "b":
                    v = beat
                    text = None if v is None else str(int(v))
                else:
                    v = _num(row.get(key))
                    text = None if v is None else fmt(v, (digits or {}).get(key, DIGITS.get(unit, 2)))
                note = "; ".join(x for x in (excluded, _status_note(row, key) if key != "b" else "") if x)
                tip = f' title="{esc(title + ": " + note if key != "b" and note else note)}"' if note else ""
                cells.append(f'<td class="n {cls}"{tip} data-v="{"" if v is None else repr(float(v))}">{text or "–"}</td>')
            body.append(f'<tr {row_attr}="{cycle}"{"" if ok else " class=\"out\""} tabindex="0">' + "".join(cells) + "</tr>")
        panels.append(
            f'<section class="cpanel" style="--cc:{colors[output.name]}" aria-label="{esc(caption)} of {esc(output.name)}">'
            f'<p class="cph ch-{esc(output.kind)}"><span class="sw" style="background:{colors[output.name]}"></span> '
            f'{esc(output.name)} {esc(output.kind)}</p>'
            f'<div class="tbox cscroll"><table class="cyc" aria-label="{esc(caption)} of {esc(output.name)} by cycle" '
            f'data-frozen="2"><thead><tr class="grp">{"".join(bands)}</tr><tr>{"".join(heads)}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div></section>')
    return f'<div class="cpanels" id="{esc(box_id)}">{"".join(panels)}</div>'


def done_table(outputs: Sequence["ChannelOutput"], views: Sequence["TraceView"], window_given) -> str:
    """What was done, one column per channel."""

    rows: list[tuple[str, list[str]]] = []

    def add(label, values):
        rows.append((label, [v if isinstance(v, str) else fmt(v) for v in values]))

    def window_text(s):
        w = s["window"]
        text = (f"frames {w['start_frame']}–{w['end_frame']} ({fmt(w['start_ms'] / 1000, 2)}–"
                f"{fmt(w['end_ms'] / 1000, 2)} s)")
        return text + (f"; given: {esc(w['given_ms'])} ms" if w["given_ms"] is not None else "; the whole trace")

    def pulses_text(s):
        p = s["pulses"]
        if not p["count"]:
            source = str(p["source"])
            return esc(source if source.startswith("none") else f"none ({source})") + ": beats found on the trace alone"
        return f"{p['in_window']} in the analysed window, {p['count']} in all ({esc(p['source'])})"

    def roi_text(s):
        r = s["roi"]
        return esc(f"{r.get('method') or r.get('type')}, {r.get('pixel_count', '–')} px; {r['obtained']}")

    def saved_text(s):
        r = s["roi"]
        text = f"saved in {r['file']}"
        if r.get("reused_file"):
            text = f"reused the saved ROI {r['reused_file']}; " + text
        return esc(text)

    def trace_text(s):
        e = s["extraction"]
        background = (f"background-subtracted ({e['background_pixel_count']} background px)"
                      if e["background_subtracted"] else "raw (no background subtracted)")
        return esc(f"mean of {e['pixel_count']} ROI px, {background}, binning {e['binning']}×{e['binning']}")

    def events_text(s, view):
        source = s.get("reference_events_from")
        return esc(f"reference events of {source} offered (used when this trace's own detection finds fewer than "
                   "80 % of them)" if source else "detected on this trace")

    add("Analysed window", [window_text(o.summary) for o in outputs])
    add("Stimulus pulses", [pulses_text(o.summary) for o in outputs])
    add("ROI", [roi_text(o.summary) for o in outputs])
    add("ROI file", [saved_text(o.summary) for o in outputs])
    add("Trace", [trace_text(o.summary) for o in outputs])
    add("Events", [events_text(o.summary, v) for o, v in zip(outputs, views)])
    add("Beats", [esc(f"{len(v.beats)} measured, {int(v.beats.accepted.sum()) if len(v.beats) else 0} accepted "
                      f"({v.accepted_rule})") for v in views])
    add("Rhythm", [esc(f"{v.rhythm_class or '–'} ({v.rhythm_source or 'automatic'})") for v in views])
    add("Signal-to-noise", [fmt(v.snr, 1) for v in views])
    add("Configuration hash", [f"<code>{esc(str(o.summary['config_hash'])[:16])}</code>" for o in outputs])
    add("Decisions", ["none (single video: no reviewer decisions)" for _ in outputs])
    head = "<tr><th class='plain' scope='col'></th>" + "".join(
        f"<th class='plain ch-{esc(o.kind)}' scope='col'>{esc(o.name)} {esc(o.kind)}</th>" for o in outputs) + "</tr>"
    body = "".join(f"<tr><th scope='row' class='plain'>{esc(label)}</th>" + "".join(
        f"<td class='wr'>{v}</td>" for v in values) + "</tr>" for label, values in rows)
    return f'<div class="tbox"><table class="done" aria-label="What was done"><thead>{head}</thead><tbody>{body}</tbody></table></div>'


def notes_list(warnings: Sequence[str], views: Sequence["TraceView"], outputs: Sequence["ChannelOutput"]) -> str:
    # a (channel, text) pair is a note of that channel (a channel of the design without a trace, say)
    items = [("no", w[0], w[1]) if isinstance(w, tuple) else ("w", "All channels", w) for w in dict.fromkeys(warnings)]
    general = set(warnings)
    by_text: dict[tuple[str, str], list[str]] = {}  # the same note of several channels is listed once
    for view, output in zip(views, outputs):
        for cls, text in view.warnings:
            if text not in general:
                by_text.setdefault((cls, text), []).append(f"{output.name} {output.kind}")
    items += [(cls, ", ".join(who), text) for (cls, text), who in by_text.items()]
    if not items:
        return '<p class="sub">No note or warning.</p>'
    label = {"no": "Excluded", "w": "Warning", "i": "Note"}
    return '<ul class="warns">' + "".join(
        f'<li class="{cls}"><b>{esc(who)}.</b> <span class="mu">{label.get(cls, "Warning")}:</span> {esc(text)}</li>'
        for cls, who, text in items) + "</ul>"


PAGE_CSS = """<style>
.hrows{display:flex;flex-direction:column;gap:6px}
.ind.chn .v{font-size:20px}.ind.chn .v small{font-size:12px}
.paper{background:#fff;border:1px solid var(--bd);border-radius:8px;padding:4px 6px}
.paper .sv text{font-family:Arial,Helvetica,sans-serif;font-size:12px;fill:#000}
.pa{stroke:#000;stroke-width:1;fill:none;shape-rendering:crispEdges}
.series{display:flex;flex-direction:column;gap:4px;font-size:13px}
.series{flex-direction:row;flex-wrap:wrap;gap:8px;align-items:flex-start}
.series fieldset{border:1px solid var(--bd);border-radius:6px;margin:0;padding:2px 8px 6px;min-width:0}
.series legend{font-size:12px;font-weight:600;padding:0 4px}
.series .mrow{display:flex;align-items:center;gap:4px;min-height:24px;font-size:12.5px}
.series .ml{flex:1;display:inline-flex;align-items:center;gap:5px;white-space:nowrap;padding-right:6px}
.series .ml .mu{font-size:11px}
.series .chk{width:44px;display:inline-flex;justify-content:center;align-items:center;gap:3px}
.series .mhead{font-size:11px;color:var(--mu);min-height:18px}
.series .mhead .sw{width:9px;height:9px;border-radius:2px;display:inline-block}
.series input{width:16px;height:16px;accent-color:var(--ac)}
.series .who{font-weight:600;min-width:120px}
.cpanels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:12px}
.cpanel{min-width:0}
.cph{margin:0 0 6px;padding:5px 10px;border-radius:6px;font-weight:600;font-size:13px;color:var(--tx);
 background:color-mix(in srgb,var(--cc) 18%,var(--surf));border-left:4px solid var(--cc)}
.om.dark .cph{background:color-mix(in srgb,var(--cc) 32%,var(--surf))}
.cscroll{overflow-x:scroll;overflow-y:auto}
table.cyc td,table.cyc th{height:30px;box-sizing:border-box}
table.cyc th{padding:0 8px;font-size:12px;font-weight:600;color:var(--tx)}
table.cyc .grp th{position:static;text-align:left;border-bottom:0}
table.cyc .grp th.fz{position:sticky;top:auto;left:0}
table.cyc .grp .stk{position:sticky;left:58px;display:inline-block;padding-right:8px}
table.cyc th.g0,table.cyc td.g0{border-left:2px solid var(--bd)}
table.cyc td.na{color:var(--mu)}
table.cyc tbody tr{cursor:pointer}
table.done th[scope=row]{white-space:nowrap;vertical-align:top}
table.done{table-layout:fixed}table.done td.wr{min-width:0;overflow-wrap:anywhere}
table.done th[scope=row]{width:150px}
.roi img.fig{max-height:420px;width:auto;margin:auto}
.selinfo{font-size:13px;min-height:20px}
.mu{color:var(--mu)}
</style>"""


SCRIPT = r"""
var D=JSON.parse($("embedded-data").textContent),C=D.channels,sel=null,ON={};
// one series per metric and channel: c.series = [column, label, unit, dash, marker]; ms on the left axis, any other
// unit on the right axis, one such unit at a time (ticking one unticks the others)
C.forEach(function(c){ON[c.key+":"+c.prefix+"75"]=true});
var L=72,R=64;  // left and right margins shared by the traces and the chart, so their time axes line up
function tdur(){var m=0;C.forEach(function(c){m=Math.max(m,(c.n-1)*c.dt/1000)});return m}
function linmap(a0,a1,b0,b1){return function(v){return b0+(v-a0)/(a1-a0)*(b1-b0)}}
function txt(x,y,s,anchor,extra){return '<text x="'+x.toFixed(1)+'" y="'+y.toFixed(1)+'" text-anchor="'+(anchor||"middle")+'"'+(extra||"")+'>'+esc(s)+'</text>'}
function yAxis(Y,ticks,x,side,label,top,bottom){
 var d=dec(ticks),s='<line class="pa" x1="'+x+'" x2="'+x+'" y1="'+Y(ticks[0]).toFixed(1)+'" y2="'+Y(ticks[ticks.length-1]).toFixed(1)+'"/>',k=side==="r"?1:-1;
 ticks.forEach(function(v){var y=Y(v).toFixed(1);s+='<line class="pa" x1="'+x+'" x2="'+(x+4*k)+'" y1="'+y+'" y2="'+y+'"/>'+txt(x+7*k,+y+4,fm(v,d),side==="r"?"start":"end")});
 if(label){var cx=side==="r"?x+52:x-56,cy=(top+bottom)/2;s+='<text transform="translate('+cx+','+cy.toFixed(1)+') rotate(-90)" text-anchor="middle">'+esc(label)+'</text>'}
 return s}
function xAxis(X,ticks,y,label,W){var d=dec(ticks),s='<line class="pa" x1="'+X(ticks[0]).toFixed(1)+'" x2="'+X(ticks[ticks.length-1]).toFixed(1)+'" y1="'+y+'" y2="'+y+'"/>';
 ticks.forEach(function(v){var x=X(v).toFixed(1);s+='<line class="pa" x1="'+x+'" x2="'+x+'" y1="'+y+'" y2="'+(y+4)+'"/>'+txt(+x,y+17,fm(v,d))});
 if(label)s+=txt((L+W-R)/2,y+33,label);return s}
function inRange(ticks,lo,hi){return ticks.filter(function(v){return v>=lo-1e-9&&v<=hi+1e-9})}
function marker(shape,x,y,col,filled,r){r=r||3.6;var f=filled?col:"#fff",st=' style="fill:'+f+';stroke:'+col+';stroke-width:1.3"';
 if(shape==="sq")return '<rect x="'+(x-r).toFixed(1)+'" y="'+(y-r).toFixed(1)+'" width="'+(2*r).toFixed(1)+'" height="'+(2*r).toFixed(1)+'"'+st+'/>';
 if(shape==="di")return '<path d="M'+x.toFixed(1)+','+(y-r-1).toFixed(1)+'l'+(r+1)+','+(r+1)+'l'+(-r-1)+','+(r+1)+'l'+(-r-1)+','+(-r-1)+'z"'+st+'/>';
 if(shape==="tr")return '<path d="M'+x.toFixed(1)+','+(y-r-1).toFixed(1)+'l'+(r+1)+','+(2*r)+'h'+(-2*r-2)+'z"'+st+'/>';
 if(shape==="x")return '<path d="M'+(x-r).toFixed(1)+','+(y-r).toFixed(1)+'l'+(2*r)+','+(2*r)+'m0,'+(-2*r)+'l'+(-2*r)+','+(2*r)+'" style="stroke:'+col+';stroke-width:'+(filled?2:1)+'"/>';
 return '<circle cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="'+r+'"'+st+'/>'}
function cycTime(cyc){var ts=[];C.forEach(function(c){c.beats.forEach(function(b){if(b.c===cyc&&b.t!=null)ts.push(b.t)})});return ts.length?ts.reduce(function(a,b){return a+b},0)/ts.length:null}
function drawTraces(){
 var box=$("fig-traces");if(!box)return;var W=widthOf(box),PH=150,G=16,T=8,B=44,H=T+C.length*PH+(C.length-1)*G+B,dur=tdur();
 var X=linmap(0,dur,L,W-R),s=svgOpen(W,H,"Traces of every measured channel on one time axis, with the beats");
 var xt=inRange(niceTicks(0,dur,Math.max(4,Math.round(W/110))),0,dur);
 var selT=sel!=null?cycTime(sel):null;
 C.forEach(function(c,i){
  var top=T+i*(PH+G),bot=top+PH,a0=Math.max(0,Math.floor(c.start/c.step)),a1=Math.min(c.sig.length,Math.ceil((c.end+1)/c.step));
  var v=c.sig.slice(a0,a1).filter(function(x){return x!=null}).sort(function(x,y){return x-y});if(!v.length)return;
  var lo=v[Math.floor(0.002*(v.length-1))],hi=v[Math.ceil(0.998*(v.length-1))],pad=(hi-lo)*0.08||1,yt=niceTicks(lo-pad,hi+pad,4);
  var Y=linmap(yt[0],yt[yt.length-1],bot,top),cy=function(w){return Y(Math.max(yt[0],Math.min(yt[yt.length-1],w)))};
  if(D.window_given){var x0=X(c.start*c.dt/1000),x1=X(c.end*c.dt/1000);s+='<rect x="'+x0.toFixed(1)+'" y="'+top+'" width="'+Math.max(1,x1-x0).toFixed(1)+'" height="'+PH+'" style="fill:#000;fill-opacity:.06"/>'}
  if(c.pulses)c.pulses.forEach(function(f){var t=f*c.dt/1000;if(t<0||t>dur)return;var x=X(t).toFixed(1);s+='<line x1="'+x+'" x2="'+x+'" y1="'+(bot-7)+'" y2="'+bot+'" style="stroke:#666;stroke-width:1"/>'});
  if(selT!=null){var sx=X(selT).toFixed(1);s+='<line x1="'+sx+'" x2="'+sx+'" y1="'+top+'" y2="'+bot+'" style="stroke:#000;stroke-opacity:.35;stroke-dasharray:3 3"/>'}
  var px=W-L-R,per=c.sig.length/px,d="",first=true;
  if(per>3){for(var k=0;k<px;k++){var a=Math.floor(k*per),b=Math.min(c.sig.length,Math.floor((k+1)*per)),mn=Infinity,mx=-Infinity,imn=-1,imx=-1;
    for(var j=a;j<b;j++){var w=c.sig[j];if(w==null)continue;if(w<mn){mn=w;imn=j}if(w>mx){mx=w;imx=j}}
    if(imn<0){first=true;continue}var x=(X(a*c.step*c.dt/1000)).toFixed(1),y1=cy(imn<=imx?mn:mx),y2=cy(imn<=imx?mx:mn);
    d+=(first?"M":"L")+x+","+y1.toFixed(1)+(mn<mx?"L"+x+","+y2.toFixed(1):"");first=false}}
  else c.sig.forEach(function(w,j){if(w==null){first=true;return}d+=(first?"M":"L")+X(j*c.step*c.dt/1000).toFixed(1)+","+cy(w).toFixed(1);first=false});
  s+='<path d="'+d+'" style="fill:none;stroke:'+c.color+';stroke-width:1;stroke-linejoin:round"/>';
  c.beats.forEach(function(b){if(b.pf==null)return;var j=Math.round(b.pf/c.step),w=null;for(var q=0;q<3&&w==null;q++)w=c.sig[Math.min(c.sig.length-1,j+q)];if(w==null)return;
   var x=X(b.pf*c.dt/1000),y=cy(w)-6,tip=c.name+" beat "+b.b+" (cycle "+b.c+")"+(b.ok?"":": excluded — "+b.why);
   s+='<g class="bk" tabindex="0" role="button" data-cyc="'+b.c+'" aria-label="'+esc(tip)+'"><title>'+esc(tip)+'</title>'+(b.c===sel?'<circle cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="7.5" style="fill:none;stroke:#000;stroke-width:1.5"/>':"")+marker("ci",x,y,c.color,b.ok,3.8)+'</g>'});
  s+=yAxis(Y,yt,L-6,"l",c.label+" (counts)",top,bot)});
 s+=xAxis(X,xt,H-B+6,"Time (s)",W);
 box.innerHTML=s+"</svg>"}
function drawChart(){
 var box=$("fig-b2b");if(!box)return;var W=widthOf(box),H=250,T=10,B=48,dur=tdur(),X=linmap(0,dur,L,W-R);
 var left=[],right=[],names={l:[],r:[]},runit=null;
 C.forEach(function(c){c.series.forEach(function(sr){if(!ON[c.key+":"+sr[0]])return;var r=sr[2]!=="ms";if(r)runit=sr[2];
  (r?names.r:names.l).push((C.length>1?c.name+" ":"")+sr[1]);
  c.beats.forEach(function(b){var v=b.m[sr[0]];if(v!=null&&b.t!=null)(r?right:left).push(v)})})});
 var s=svgOpen(W,H,"Beat-by-beat values on the time axis of the traces"),xt=inRange(niceTicks(0,dur,Math.max(4,Math.round(W/110))),0,dur);
 if(!left.length&&!right.length){box.innerHTML=s+txt(W/2,H/2,names.l.length||names.r.length?"No value of the ticked variables.":"Tick a variable to show it.")+"</svg>";return}
 function axisOf(vals){var lo=Math.min.apply(null,vals),hi=Math.max.apply(null,vals),pad=(hi-lo)*0.12||Math.abs(hi)*0.1||1;return niceTicks(lo-pad,hi+pad,4)}
 var yl=left.length?axisOf(left):null,yr=right.length?axisOf(right):null;
 var YL=yl?linmap(yl[0],yl[yl.length-1],H-B,T):null,YR=yr?linmap(yr[0],yr[yr.length-1],H-B,T):null;
 if(sel!=null){var st=cycTime(sel);if(st!=null){var sx=X(st).toFixed(1);s+='<line x1="'+sx+'" x2="'+sx+'" y1="'+T+'" y2="'+(H-B)+'" style="stroke:#000;stroke-opacity:.35;stroke-dasharray:3 3"/>'}}
 C.forEach(function(c){c.series.forEach(function(sr){if(!ON[c.key+":"+sr[0]])return;var Y=sr[2]!=="ms"?YR:YL,d="",first=true,m="";if(!Y)return;
  var dg=sr[2]==="ms"||sr[2]==="%"?1:(sr[2]==="counts/s"?0:3);
  c.beats.forEach(function(b){var v=b.m[sr[0]];if(v==null||b.t==null)return;var x=X(b.t),y=Y(v);
   if(b.ok){d+=(first?"M":"L")+x.toFixed(1)+","+y.toFixed(1);first=false}
   var tip=c.name+" beat "+b.b+" (cycle "+b.c+"): "+sr[1]+" "+fm(v,dg)+(sr[2]&&sr[2]!=="R2"?" "+sr[2]:"")+(b.ok?"":" (excluded — "+b.why+")");
   m+='<g class="bk" tabindex="0" role="button" data-cyc="'+b.c+'" aria-label="'+esc(tip)+'"><title>'+esc(tip)+'</title>'+(b.c===sel?'<circle cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="8" style="fill:none;stroke:#000;stroke-width:1.5"/>':"")+marker(sr[4],x,y,c.color,b.ok)+'</g>'});
  s+='<path d="'+d+'" style="fill:none;stroke:'+c.color+';stroke-width:1.2'+(sr[3]?';stroke-dasharray:'+sr[3]:"")+'"/>'+m})});
 function short(a){return a.length>3?a.slice(0,3).join(", ")+" and "+(a.length-3)+" more":a.join(", ")}
 if(yl)s+=yAxis(YL,yl,L-6,"l",short(names.l)+" (ms)",T,H-B);
 if(yr)s+=yAxis(YR,yr,W-R+6,"r",short(names.r)+(runit&&runit!=="R2"?" ("+runit+")":""),T,H-B);
 s+=xAxis(X,xt,H-B+6,"Time (s)",W);
 box.innerHTML=s+"</svg>"}
function drawAvg(c){
 var box=$("fig-avg-"+c.key),note=$("avg-note-"+c.key);if(!box)return;var a=c.avg;
 if(!a){box.innerHTML='<p class="nodata">No beat with a resolved onset and peak.</p>';note.textContent="";return}
 var W=widthOf(box),H=Math.round(Math.min(300,Math.max(220,W*0.55))),l=60,r=16,T=10,B=46;
 var ys=a.y.filter(function(v){return v!=null}),lo=Math.min(-0.1,Math.min.apply(null,ys)),hi=Math.max(1.1,Math.max.apply(null,ys));
 var xt=niceTicks(a.t[0],a.t[a.t.length-1],5),yt=niceTicks(lo,hi,5),X=linmap(xt[0],xt[xt.length-1],l,W-r),Y=linmap(yt[0],yt[yt.length-1],H-B,T);
 var s=svgOpen(W,H,"Average beat of "+c.label),dash={"50":"2 3","75":"","90":"7 3"};
 ["50","75","90"].forEach(function(Lv){var lev=1-(+Lv)/100,y=Y(lev).toFixed(1);s+='<line x1="'+l+'" x2="'+(W-r)+'" y1="'+y+'" y2="'+y+'" style="stroke:#888;stroke-width:.8;stroke-dasharray:'+(dash[Lv]||"1 0")+'"/>';
  var m=a.med[Lv];if(m!=null&&m>=xt[0]&&m<=xt[xt.length-1]){var x=X(m);s+='<line x1="'+x.toFixed(1)+'" x2="'+x.toFixed(1)+'" y1="'+T+'" y2="'+(H-B)+'" style="stroke:#000;stroke-width:.8;stroke-dasharray:'+(dash[Lv]||"1 0")+'"/>'
   +txt(x+(x>W-r-90?-4:4),Y(lev)-5,c.prefix+Lv+" "+fm(m,0)+" ms",x>W-r-90?"end":"start")}});
 var d="",first=true;a.y.forEach(function(v,i){if(v==null){first=true;return}d+=(first?"M":"L")+X(a.t[i]).toFixed(1)+","+Y(v).toFixed(1);first=false});
 s+='<path d="'+d+'" style="fill:none;stroke:'+c.color+';stroke-width:1.6"/>';
 s+='<line class="pa" x1="'+l+'" x2="'+l+'" y1="'+Y(yt[0]).toFixed(1)+'" y2="'+Y(yt[yt.length-1]).toFixed(1)+'"/>';
 var yd=dec(yt);yt.forEach(function(v){var y=Y(v).toFixed(1);s+='<line class="pa" x1="'+l+'" x2="'+(l-4)+'" y1="'+y+'" y2="'+y+'"/>'+txt(l-7,+y+4,fm(v,yd),"end")});
 s+='<text transform="translate('+(l-44)+','+((T+H-B)/2).toFixed(1)+') rotate(-90)" text-anchor="middle">Scaled (onset 0, peak 1)</text>';
 var xd=dec(xt);s+='<line class="pa" x1="'+l+'" x2="'+(W-r)+'" y1="'+(H-B+6)+'" y2="'+(H-B+6)+'"/>';
 xt.forEach(function(v){var x=X(v).toFixed(1);s+='<line class="pa" x1="'+x+'" x2="'+x+'" y1="'+(H-B+6)+'" y2="'+(H-B+10)+'"/>'+txt(+x,H-B+23,fm(v,xd))});
 s+=txt((l+W-r)/2,H-6,"Time from onset (ms)");
 box.innerHTML=s+"</svg>";
 note.textContent="Mean of "+a.n+(a.of_accepted?" accepted":"")+" beats aligned at their onset, each scaled between its onset and peak values (a display aid, not a measurement). Horizontal lines: the "+c.prefix+"50/75/90 levels; vertical lines: the median "+c.prefix+"50/75/90 of the accepted beats, from the onset."}
function drawB2B(c){
 var box=$("fig-bb-"+c.key);if(!box)return;var pts=c.beats.filter(function(b){return b.v75!=null&&b.b!=null});
 if(!pts.length){box.innerHTML='<p class="nodata">No '+esc(c.prefix)+'75 measured.</p>';return}
 var W=widthOf(box),H=Math.round(Math.min(300,Math.max(220,W*0.55))),l=60,r=16,T=10,B=46,vs=pts.map(function(b){return b.v75}),lo=Math.min.apply(null,vs),hi=Math.max.apply(null,vs),pad=(hi-lo)*0.15||5;
 var bi=pts.map(function(b){return b.b}),x0=Math.min.apply(null,bi),x1=Math.max.apply(null,bi);if(x1===x0)x1=x0+1;
 var xt=niceTicks(x0,x1,Math.min(8,Math.max(2,x1-x0))),yt=niceTicks(lo-pad,hi+pad,5),X=linmap(xt[0],xt[xt.length-1],l,W-r),Y=linmap(yt[0],yt[yt.length-1],H-B,T);
 var s=svgOpen(W,H,"Beat-to-beat "+c.prefix+"75 of "+c.label),d="",first=true;
 pts.forEach(function(b){if(!b.ok){first=true;return}d+=(first?"M":"L")+X(b.b).toFixed(1)+","+Y(b.v75).toFixed(1);first=false});
 s+='<path d="'+d+'" style="fill:none;stroke:'+c.color+';stroke-width:1"/>';
 pts.forEach(function(b){var tip="Beat "+b.b+": "+fm(b.v75,1)+" ms"+(b.ok?"":" (excluded — "+b.why+")");s+='<g class="bk" tabindex="0" role="button" data-cyc="'+b.c+'"><title>'+esc(tip)+'</title>'+marker("ci",X(b.b),Y(b.v75),c.color,b.ok)+'</g>'});
 s+='<line class="pa" x1="'+l+'" x2="'+l+'" y1="'+Y(yt[0]).toFixed(1)+'" y2="'+Y(yt[yt.length-1]).toFixed(1)+'"/>';
 var yd=dec(yt);yt.forEach(function(v){var y=Y(v).toFixed(1);s+='<line class="pa" x1="'+l+'" x2="'+(l-4)+'" y1="'+y+'" y2="'+y+'"/>'+txt(l-7,+y+4,fm(v,yd),"end")});
 s+='<text transform="translate('+(l-46)+','+((T+H-B)/2).toFixed(1)+') rotate(-90)" text-anchor="middle">'+esc(c.prefix)+'75 (ms)</text>';
 var xd=dec(xt);s+='<line class="pa" x1="'+l+'" x2="'+(W-r)+'" y1="'+(H-B+6)+'" y2="'+(H-B+6)+'"/>';
 xt.forEach(function(v){var x=X(v).toFixed(1);s+='<line class="pa" x1="'+x+'" x2="'+x+'" y1="'+(H-B+6)+'" y2="'+(H-B+10)+'"/>'+txt(+x,H-B+23,fm(v,xd))});
 s+=txt((l+W-r)/2,H-6,"Beat");box.innerHTML=s+"</svg>"}
function selInfo(){var el=$("sel-info");if(!el)return;if(sel==null){el.textContent="Click a beat (trace, chart or table) to find it in the others.";return}
 var parts=[];C.forEach(function(c){c.beats.forEach(function(b){if(b.c!==sel)return;parts.push(c.name+" beat "+b.b+": "+(b.v75!=null?c.prefix+"75 "+fm(b.v75,1)+" ms":"no "+c.prefix+"75")+(b.ok?"":" (excluded — "+b.why+")"))})});
 el.textContent="Cycle "+sel+" — "+(parts.join("; ")||"no beat")}
var tab="rec";
function draw(){if(tab==="rec"){drawTraces();drawChart()}else C.forEach(function(c){drawAvg(c);drawB2B(c)});selInfo()}
function onTab(id){tab=id==="ana"?"ana":"rec";draw()}
function onTheme(){}
function select(cyc,fromRow){sel=(sel===cyc&&fromRow)?null:cyc;
 document.querySelectorAll("tr.sel").forEach(function(r){r.classList.remove("sel")});
 document.querySelectorAll('#cycle-box tr[data-cyc="'+sel+'"]').forEach(function(row){row.classList.add("sel");
  var bx=row.closest(".cscroll");if(!fromRow&&bx)bx.scrollTop=Math.max(0,row.offsetTop-bx.clientHeight/2)});
 draw()}
// the beat panels scroll down together (rows line up by cycle); sideways each on its own
var CP=Array.prototype.slice.call(document.querySelectorAll("#cycle-box .cscroll")),syncing=null;
CP.forEach(function(p){p.addEventListener("scroll",function(){if(syncing&&syncing!==p)return;syncing=p;
 CP.forEach(function(q){if(q!==p&&q.scrollTop!==p.scrollTop)q.scrollTop=p.scrollTop});
 clearTimeout(p._t);p._t=setTimeout(function(){syncing=null},80)})});
document.addEventListener("click",function(e){var g=e.target.closest("[data-cyc]");if(!g||e.target.closest(".th"))return;
 if(tab!=="rec")setTab("rec");select(+g.getAttribute("data-cyc"),g.tagName==="TR")});
document.addEventListener("keydown",function(e){var g=e.target.closest&&e.target.closest("[data-cyc]");if(g&&(e.key==="Enter"||e.key===" ")){e.preventDefault();select(+g.getAttribute("data-cyc"),g.tagName==="TR")}});
document.addEventListener("change",function(e){var t=e.target;if(!t||!t.hasAttribute("data-series"))return;
 var u=t.getAttribute("data-unit");ON[t.getAttribute("data-series")]=t.checked;
 if(t.checked&&u!=="ms")document.querySelectorAll("input[data-series]").forEach(function(o){var ou=o.getAttribute("data-unit");
  if(o!==t&&o.checked&&ou!=="ms"&&ou!==u){o.checked=false;ON[o.getAttribute("data-series")]=false}});
 drawChart()});
var rz=null;window.addEventListener("resize",function(){clearTimeout(rz);rz=setTimeout(draw,150)});
draw();
"""

def series_controls(outputs: Sequence["ChannelOutput"], views: Sequence["TraceView"], colors: Mapping[str, str],
                    *, attr: str = "data-series", sid: str = "series",
                    extra: Sequence[tuple[str, str, str, str]] = ()) -> str:
    """The chart's variables, grouped as the beat table (timing, durations, relaxation, rates, amplitude): one row
    per metric, one checkbox per channel (in the channel's colour); the 75 % duration is ticked at first.

    The region tabs reuse it with an attribute (``attr``) and id prefix (``sid``) of their own and ``extra``
    metrics."""

    per_channel = [(o, v, channel_metrics(v.prefix, extra)) for o, v in zip(outputs, views)]
    if not per_channel:
        return ""
    head = "".join(f'<span class="chk" title="{esc(o.name)} {esc(o.kind)}"><span class="sw" style="background:'
                   f'{colors[o.name]}"></span>{esc(o.name)}</span>' for o, _, _ in per_channel)
    sets = []
    for group, title, _ in METRIC_GROUPS:
        rows = [f'<div class="mrow mhead"><span class="ml"></span>{head}</div>']
        positions = _positions(per_channel[0][2])
        for i, (pos, metric) in enumerate(zip(positions, per_channel[0][2])):
            if metric[0] != group:
                continue
            labels = list(dict.fromkeys(m[2][i][3] for m in per_channel))
            unit = metric[4]
            dash, _ = line_style(per_channel[0][1].prefix, per_channel[0][2][i][2], pos)
            stroke = f' stroke-dasharray="{dash}"' if dash else ""
            swatch = (f'<svg width="20" height="10" aria-hidden="true"><line x1="1" x2="19" y1="5" y2="5" '
                      f'stroke="currentColor" stroke-width="2"{stroke}/></svg>')
            boxes = []
            for output, view, metrics in per_channel:
                column, label = metrics[i][2], metrics[i][3]
                box_id = f"{sid}-{output.name}-{column}".replace(" ", "_")
                checked = " checked" if column == f"{view.prefix}75" else ""
                boxes.append(f'<span class="chk"><input type="checkbox" id="{esc(box_id)}" style="accent-color:'
                             f'{colors[output.name]}" aria-label="{esc(output.name)} {esc(metric_title(label, unit))}" '
                             f'{attr}="{esc(output.name)}:{esc(column)}" data-unit="{esc(unit)}"{checked}></span>')
            unit_text = f' <span class="mu">{esc(unit)}</span>' if unit and unit != "R2" else ""
            rows.append(f'<div class="mrow"><span class="ml">{swatch}{esc(" / ".join(labels))}{unit_text}</span>'
                        f'{"".join(boxes)}</div>')
        sets.append(f'<fieldset class="mgset mg-{group}"><legend>{esc(title)}</legend>{"".join(rows)}</fieldset>')
    return f'<div class="series" role="group" aria-label="Variables shown in the chart">{"".join(sets)}</div>'


def render(recording: "Recording", outputs: Mapping[str, "ChannelOutput"], views: Sequence["TraceView"],
           beats: pd.DataFrame, warnings: Sequence[str], record: list[tuple[str, str]], roi_image: str | None,
           roi_text: str, links: list[tuple[str, str, str]], version: str, created: str | None = None,
           done: str | None = None, decisions: str | None = None, regions_dir: Path | str | None = None) -> str:
    """The page. ``done`` replaces the "what was done" table (study series); ``decisions`` adds a card of
    reviewer decisions before the notes. ``regions_dir`` is the results folder: its ``layers/`` and ``hotspots/``
    folders, when present, add the Layers and Hotspots tabs (see ``region_page``); without them the page is the
    same, byte for byte."""

    created = created or _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    outs = list(outputs.values())
    colors = channel_colors([(o.name, o.kind) for o in outs])
    window_given = bool(outs and outs[0].summary["window"]["given_ms"] is not None)
    data = {"id": recording.stem, "window_given": window_given,
            "channels": [channel_data(o, v, beats[beats.channel.eq(o.name)], colors[o.name])
                         for o, v in zip(outs, views)]}
    roi_html = ((f'<figure class="paper"><img class="fig" src="{roi_image}" alt="ROI over the reference image"></figure>'
                 if roi_image else "") + f'<p class="sub">{esc(roi_text or "No ROI picture.")}</p>')
    legend = ('<div class="row leg"><span>Filled marker: accepted beat; open marker: excluded beat (reason on '
              'hover).</span>' + ('<span><i class="sw" style="background:#000;opacity:.12"></i>analysed window</span>'
                                  if window_given else "")
              + ('<span>Grey ticks at the bottom: stimulus pulses.</span>' if any(v.pulses_frames is not None for v in views)
                 else "") + "</div>")
    rec = [
        '<div class="cols2">'
        f'<div class="card ac"><p class="h2">Record</p>{kv_table(record, "Record")}</div>'
        f'<div class="card ac roi"><p class="h2">Region of interest</p>{roi_html}</div></div>',
        '<div class="card ac"><p class="h2">Traces</p>'
        '<div id="fig-traces" class="figbox paper"></div>' + legend
        + '<p class="h3">Beat by beat, on the same time axis</p>'
        + series_controls(outs, views, colors)
        + '<div id="fig-b2b" class="figbox paper"></div>'
        '<p class="sub">Values in ms on the left axis; a value in another unit, when ticked, on the right axis. '
        'One unit other than ms at a time: ticking one unticks the variables in another unit. Lines join accepted '
        'beats; open markers: excluded beats.</p>'
        '<p class="selinfo" id="sel-info" aria-live="polite"></p></div>',
        '<div class="card"><div class="spread"><p class="h2">Beats by cycle</p>'
        '<a class="btn" href="beats.csv" download>Download CSV (beats.csv)</a></div>'
        + cycle_table(beats, outs, views, colors)
        + '<p class="sub">One panel per channel, one row per cycle (see <i>cycle</i> in the files description): the rows of the panels line up by cycle and scroll down together; each panel scrolls sideways on its own, the cycle and the time of the beat staying on the left. Next to the cycle, the channel\'s marker: filled, beat included; open, excluded (the reason on hover). Grey row: that channel\'s beat is excluded; a value not measured shows its status and reason on hover. beats.csv also has the landmarks, the onset variants of the amplitude and the tau fit size.</p></div>',
        f'<div class="card"><p class="h2">What was done</p>'
        f'{done if done is not None else done_table(outs, views, window_given)}</div>',
        f'<div class="card"><p class="h2">Reviewer decisions</p>{decisions}</div>' if decisions else "",
        f'<div class="card wn"><p class="h2">Notes and warnings</p>{notes_list(warnings, views, outs)}</div>',
    ]
    file_links = "".join(f'<li><a href="{esc(href)}">{esc(label)}</a>{" — " + esc(note) if note else ""}</li>'
                         for label, href, note in links)
    ana = ['<div class="gr">' + "".join(
        f'<div class="vw"><div class="card"><p class="h2"><span class="sw" style="background:{colors[o.name]}"></span> '
        f'{esc(o.name)} {esc(o.kind)}: average beat</p><div id="fig-avg-{esc(o.name)}" class="figbox paper"></div>'
        f'<p class="sub" id="avg-note-{esc(o.name)}"></p></div>'
        f'<div class="card"><p class="h2">{esc(o.name)}: {esc(v.prefix)}75 beat to beat</p>'
        f'<div id="fig-bb-{esc(o.name)}" class="figbox paper"></div></div>'
        f'<div class="card"><p class="h2">{esc(o.name)} {esc(o.kind)}: beats</p>{_beat_table(v)}'
        f'<p class="sub">Values as measured (ms unless stated). Medians in the header use {esc(v.accepted_rule)}.</p>'
        f'</div></div>' for o, v in zip(outs, views)) + "</div>",
        f'<div class="card"><p class="h2">Files of this recording</p><ul>{file_links}</ul></div>']
    if not outs:
        rec = ['<p class="nodata">No channel of this recording was measured.</p>']
    meta = [(k, v) for k, v in record if k in ("Frequency",)]
    tabs, panels, script, css = [("rec", "Recording"), ("ana", "Analysis")], ["".join(rec), "".join(ana)], SCRIPT, PAGE_CSS
    regions = region_tabs(regions_dir, outs, views, colors) if regions_dir is not None else None
    if regions is not None:
        tabs, panels = tabs + regions.tabs, panels + regions.panels
        data["regions"] = regions.data
        script, css = script + regions.script, css + "\n" + regions.css
    html = page(title=f"{recording.stem} — TransientKit", name=recording.stem, subtitle=esc(recording.path), meta=meta,
                version=version, indicators=header_rows(views, outs, colors), tabs=tabs,
                panels=panels, data=data, script=script,
                foot=f"Written {esc(created)} by {esc(version)}. Every value comes from the measured tables; the "
                     "average beat and the drawing of long traces are display aids.")
    return html.replace("</head>", css + "\n</head>", 1)
