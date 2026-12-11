"""The region tabs of the page of one video (``report.html``): **Layers** and **Hotspots**.

A tab is present only when the results folder holds its folder (``layers/`` or ``hotspots/``, see
``dev/regions_contract.md``, "Output layout"); without them the page is exactly the one of version 0.1.0. Each tab
shows, top to bottom: the regions as a map drawn from ``labels.npy`` (a click on a region selects it) beside the
saved picture (``layers.png`` / ``hotspots.png``); the region traces (``trace.csv``) stacked on one time axis per
channel, with the beat-by-beat chart of the selected region below on the same axis; the region selector above the
beat table, which is the table of the Recording tab (Ch0 | Ch1 halves, same columns and colours, cycle and time
frozen on the left) for the rows of the selected region in ``beats.csv``, with F0 and dF/F0 added to the
amplitude group; and the summary table, one row per region and channel (``summary.csv``).

Everything is read from the folders when the page is written and embedded in it: the page stays one file that
loads nothing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import pandas as pd

from .page_style import esc, fmt, sortable_table
from .recording_page import _decimate

if TYPE_CHECKING:  # pragma: no cover
    from .recording_page import TraceView
    from .video import ChannelOutput

# (tab id, folder, tab title, picture file)
ANALYSES = (("lay", "layers", "Layers", "layers.png"), ("hot", "hotspots", "Hotspots", "hotspots.png"))
# The per-beat columns the region tables add to the main ones, in the amplitude group: (group, column, label, unit).
EXTRA = (("amp", "F0", "F0", "counts"), ("amp", "dF_F0_pct", "dF/F0", "%"))
WHOLE = "whole"
WHOLE_COLOR = "#555555"
HOTSPOT_COLORS = {"H1": "#CC79A7", "H2": "#E69F00"}  # Okabe-Ito, apart from the channel colours
MAP_PX = 360  # the region map is drawn about this wide


def region_name(label: str) -> str:
    return "Whole" if label == WHOLE else label


def region_code(label: str) -> int | None:
    """The value of a region in ``labels.npy``: ``Lk`` and ``Hk`` are ``k``."""

    match = re.fullmatch(r"[LH](\d+)", label)
    return int(match.group(1)) if match else None


def viridis_hex(n: int) -> list[str]:
    """``n`` colours of viridis from dark (L1) to light, as the layer picture."""

    from matplotlib import colormaps

    cmap = colormaps["viridis"]
    return ["#%02x%02x%02x" % tuple(int(round(255 * c)) for c in cmap(x)[:3]) for x in np.linspace(0.0, 0.9, max(n, 1))][:n]


@dataclass
class RegionSet:
    """One region folder of a results folder, as read from disk."""

    key: str
    folder: Path
    title: str
    beats: pd.DataFrame
    summary: pd.DataFrame
    labels: np.ndarray | None
    traces: pd.DataFrame | None
    picture: Path | None
    info: dict = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        """``whole`` then the regions, in the order of ``summary.csv`` (then of ``beats.csv``)."""

        order = list(dict.fromkeys([*self.summary.get("region", pd.Series(dtype=str)).astype(str),
                                    *self.beats.get("region", pd.Series(dtype=str)).astype(str)]))
        return [WHOLE] + [n for n in order if n != WHOLE]

    def colors(self) -> dict[str, str]:
        regions = [n for n in self.names if n != WHOLE]
        if self.key == "hot":
            palette = [HOTSPOT_COLORS.get(n, "#009E73") for n in regions]
        else:
            palette = viridis_hex(len(regions))
        return {WHOLE: WHOLE_COLOR, **dict(zip(regions, palette))}


def read_region_sets(results_dir: Path | str | None) -> list[RegionSet]:
    """The region folders of ``results_dir`` that hold at least ``beats.csv`` and ``summary.csv``."""

    if results_dir is None:
        return []
    sets = []
    for key, name, title, picture in ANALYSES:
        folder = Path(results_dir) / name
        if not (folder / "beats.csv").is_file() or not (folder / "summary.csv").is_file():
            continue
        labels = np.load(folder / "labels.npy") if (folder / "labels.npy").is_file() else None
        traces = pd.read_csv(folder / "trace.csv") if (folder / "trace.csv").is_file() else None
        info = {}
        if (folder / "regions.json").is_file():
            info = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
        sets.append(RegionSet(key, folder, title, pd.read_csv(folder / "beats.csv"), pd.read_csv(folder / "summary.csv"),
                              None if labels is None else np.asarray(labels), traces,
                              folder / picture if (folder / picture).is_file() else None, info))
    return sets


# ---------------------------------------------------------------------------------------------------------------
# Embedded data


def _rle(labels: np.ndarray) -> list[int]:
    """Run lengths of the label image, row by row: ``[value, count, value, count, …]``."""

    flat = np.asarray(labels).ravel()
    if not len(flat):
        return []
    edges = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate([[0], edges])
    counts = np.diff(np.concatenate([starts, [len(flat)]]))
    out = np.empty(2 * len(starts), dtype=np.int64)
    out[0::2] = flat[starts]
    out[1::2] = counts
    return out.tolist()


def _anchor(labels: np.ndarray, code: int) -> list[int] | None:
    """Where to write a region's name ``[row, column]``: among its pixels farthest inside it (most erosions
    survived, so on the middle line of a ring), the one nearest to its centroid."""

    mask = np.asarray(labels) == code
    yy, xx = np.nonzero(mask)
    if not len(yy):
        return None
    core = mask
    while True:
        padded = np.pad(core, 1)
        inner = core & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        if not inner.any():
            break
        core = inner
    cy, cx = np.nonzero(core)
    i = int(np.argmin(np.hypot(cy - yy.mean(), cx - xx.mean())))
    return [int(cy[i]), int(cx[i])]


def region_data(rs: RegionSet, outputs: Sequence["ChannelOutput"], views: Sequence["TraceView"]) -> dict:
    from .video_page import beat_rows, channel_metrics, chart_series

    names = rs.names
    codes = {n: region_code(n) for n in names if n != WHOLE}
    data: dict = {"key": rs.key, "title": rs.title, "names": names, "colors": rs.colors(), "codes": codes}
    if rs.labels is not None and rs.labels.ndim == 2:
        data.update(shape=list(rs.labels.shape), rle=_rle(rs.labels),
                    anchors={n: _anchor(rs.labels, c) for n, c in codes.items() if c is not None})
    traces: dict[str, dict[str, list]] = {}
    step = 1.0
    if rs.traces is not None:
        for column in rs.traces.columns:
            if "__" not in column:
                continue
            channel, region = column.split("__", 1)
            values, step = _decimate(pd.to_numeric(rs.traces[column], errors="coerce").to_numpy(float))
            traces.setdefault(channel, {})[region] = values
    data.update(traces=traces, step=step)
    beats: dict[str, dict[str, list]] = {}
    series = {}
    for output, view in zip(outputs, views):
        metrics = channel_metrics(view.prefix, EXTRA)
        series[output.name] = chart_series(view.prefix, metrics)
        for region in names:
            part = rs.beats[rs.beats.region.astype(str).eq(region) & rs.beats.channel.astype(str).eq(output.name)]
            beats.setdefault(region, {})[output.name] = beat_rows(output, view.prefix, part, metrics)
    data.update(beats=beats, series=series)
    return data


# ---------------------------------------------------------------------------------------------------------------
# HTML


def _about(rs: RegionSet) -> str:
    """One sentence on how the regions were made (from ``regions.json``)."""

    info = rs.info
    regions = [n for n in rs.names if n != WHOLE]
    if rs.key == "lay":
        n = info.get("n_layers") or len(regions)
        if info.get("geometry") == "parallel":
            how = "a manual angle" if info.get("direction") == "manual" else "the long axis of the ROI"
            angle = info.get("angle_deg")
            text = (f"{n} parallel bands of equal width across the ROI, perpendicular to {how}"
                    + (f" ({fmt(angle, 1)}°)" if angle is not None else "") + "; L1 at the negative end.")
        else:
            edge = info.get("edge_exclusion_um")
            text = (f"{n} concentric layers of equal relative depth from the edge of the ROI"
                    + (f" (after excluding the outer {fmt(edge, 0)} µm)" if edge else "")
                    + f"; L1 outermost, L{n} at the centre.")
    else:
        text = ("The two areas of highest activity (ΔF/F0 of the mean beat) inside the ROI, H1 the higher. "
                if regions else "No hotspot was found. ")
        ranking = info.get("ranking")
        if isinstance(ranking, dict) and str(ranking.get("rule", "")).startswith("area"):
            v = ranking.get("mean_map_values") or [None, None]
            text += (f"H1 is the larger of the two areas because their mean ΔF/F0 differ by less than "
                     f"{fmt(100 * float(ranking.get('near_equal_activity', 0.05)), 0)} % "
                     f"({fmt(v[0], 2)} % and {fmt(v[1], 2)} %). ")
        missing = [h for h in ("H1", "H2") if h not in regions]
        if missing:
            why = info.get("reason") or info.get("note") or info.get("why")
            text += f"Not found: {', '.join(missing)}" + (f" ({why})." if why else ".")
        reference = info.get("reference")
        if isinstance(reference, dict) and reference.get("series"):
            if reference.get("shift_px") is not None:
                text += (f" Defined on the reference series {reference['series']} and moved by "
                         f"{reference.get('shift_px')} px (dy, dx)")
                text += (f", the shift that best overlaps the organoid outlines (overlap {fmt(reference['outline_dice'], 2)})."
                         if reference.get("alignment") == "outline" and reference.get("outline_dice") is not None
                         else ".")
            elif not str(info.get("reason") or "").startswith("different zoom or frame"):
                text += f" The reference series {reference['series']} has no hotspot to move."
        choice = info.get("reference_choice")
        if isinstance(choice, dict) and choice.get("reference_series"):
            text += (f" Reference series of {choice.get('preparation')}: {choice['reference_series']} "
                     f"({CHOICE_TEXT.get(str(choice.get('source')), choice.get('source'))}).")
    return text


def _summary_table(rs: RegionSet, outputs: Sequence["ChannelOutput"]) -> str:
    kinds = {o.name: o.kind for o in outputs}
    columns = [("region", "Region"), ("channel", "Channel"), ("area", "Area (µm²)"), ("npx", "Pixels"),
               ("dff", "dF/F0 median (%)")]
    columns += [(f"d{level}", f"APD/CTD{level} median (ms)") for level in (50, 75, 90)]
    rows, attrs = [], []
    for row in rs.summary.to_dict("records"):
        region, channel = str(row.get("region")), str(row.get("channel"))
        prefix = str(row.get("primary_metric") or "")[:-2] or ("APD" if kinds.get(channel) == "voltage" else "CTD")

        def with_n(value, n, digits):
            v = _value(value)
            count = _value(n)
            text = "–" if v is None else fmt(v, digits) + (f' <span class="mu">({int(count)})</span>'
                                                         if count is not None else "")
            return text, v

        cells = [(f'<span class="sw" style="background:{rs.colors().get(region, WHOLE_COLOR)}"></span> '
                  f'{esc(region_name(region))}', rs.names.index(region) if region in rs.names else 99),
                 (f'{esc(channel)} <span class="mu">{esc(kinds.get(channel, row.get("kind", "")))}</span>', channel),
                 (fmt(_value(row.get("area_um2")), 0), _value(row.get("area_um2"))),
                 (fmt(_value(row.get("n_px")), 0), _value(row.get("n_px"))),
                 with_n(row.get("dF_F0_pct_median"), row.get("dF_F0_pct_n"), 2)]
        for level in (50, 75, 90):
            cells.append(with_n(row.get(f"{prefix}{level}_median"), row.get(f"{prefix}{level}_n"), 1))
        rows.append(cells)
        attrs.append({"data-rsel": f"{rs.key}:{region}", "tabindex": "0"})
    return sortable_table(columns, rows, f"{rs.title}: summary by region and channel",
                          numeric=["area", "npx", "dff", "d50", "d75", "d90"], row_attrs=attrs, frozen=2)


def _value(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def region_panel(rs: RegionSet, outputs: Sequence["ChannelOutput"], views: Sequence["TraceView"],
                 colors: Mapping[str, str], picture_uri: str | None) -> str:
    from .video_page import cycle_table, series_controls

    k = rs.key
    folder = rs.folder.name
    names = rs.names
    region_colors = rs.colors()
    picker = "".join(
        f'<button type="button" data-rsel="{k}:{esc(n)}" aria-pressed="{"true" if n == WHOLE else "false"}">'
        f'<span class="sw" style="background:{region_colors[n]}"></span> {esc(region_name(n))}</button>' for n in names)
    tables = "".join(
        f'<div data-rreg="{k}:{esc(n)}"{"" if n == WHOLE else " hidden"}>'
        + cycle_table(rs.beats[rs.beats.region.astype(str).eq(n)], outputs, views, colors,
                      box_id=f"rcycle-{k}-{n}", row_attr="data-rcyc", extra=EXTRA,
                      caption=f"Beats of {region_name(n)}", digits={"dF_F0_pct": 2})
        + "</div>" for n in names)
    has_map = rs.labels is not None and rs.labels.ndim == 2
    map_html = (f'<div class="rmapw"><canvas id="rmap-{k}" class="rmap" role="img" tabindex="-1" '
                f'aria-label="Map of the {esc(rs.title.lower())} on the frame (grey: no region): click a region to select it"></canvas></div>'
                f'<div class="row leg">' + "".join(
                    f'<span><i class="sw" style="background:{region_colors[n]}"></i>{esc(n)}</span>'
                    for n in names if n != WHOLE) + "</div>"
                if has_map else '<p class="nodata">No labels.npy: no map.</p>')
    picture = (f'<figure class="paper"><img class="fig" src="{picture_uri}" alt="{esc(rs.title)} picture">'
               f'</figure><p class="sub">Saved as {esc(folder)}/{esc(rs.picture.name)}.</p>'
               if picture_uri and rs.picture is not None else '<p class="nodata">No picture.</p>')
    return (
        '<div class="cols2">'
        f'<div class="card ac"><p class="h2">{esc(rs.title)}</p>{map_html}'
        f'<p class="sub">{esc(_about(rs))} Click a region (map, traces or summary) to select it; click it again '
        'or outside the regions for the whole ROI.</p></div>'
        f'<div class="card ac roi"><p class="h2">Picture</p>{picture}</div></div>'
        f'<div class="card ac"><p class="h2">Traces of the {esc(rs.title.lower())}</p>'
        f'<div id="rfig-tr-{k}" class="figbox paper"></div>'
        '<div class="row leg"><span>One strip per region and channel, each on its own scale (counts); the '
        'selected region is shaded, with its beats (filled: accepted; open: excluded).</span></div>'
        f'<p class="h3">Beat by beat, on the same time axis: <span data-rname="{k}">Whole</span></p>'
        + series_controls(outputs, views, colors, attr=f"data-rs-{k}", sid=f"rs-{k}", extra=EXTRA)
        + f'<div id="rfig-bb-{k}" class="figbox paper"></div>'
        '<p class="sub">Values in ms on the left axis; a value in another unit, when ticked, on the right axis. One '
        'unit other than ms at a time. Lines join accepted beats; open markers: excluded beats.</p>'
        f'<p class="selinfo" id="rsel-info-{k}" aria-live="polite"></p></div>'
        f'<div class="card"><div class="spread"><p class="h2">Beats by cycle</p>'
        f'<a class="btn" href="{esc(folder)}/beats.csv" download>Download CSV ({esc(folder)}/beats.csv)</a></div>'
        f'<div class="rpick"><span class="mu">Region</span><div class="seg" role="group" '
        f'aria-label="Region shown in the table and the chart">{picker}</div></div>'
        + tables
        + '<p class="sub">The table of the Recording tab for the selected region: one panel per channel, one row per '
          'cycle of the whole ROI (every region is measured on the beats of the whole ROI, so the cycles are the '
          'same). Added in the amplitude group: F0, the mean of the region trace over the 3 frames centred on the '
          'beat\'s trough, and dF/F0 = raw amplitude / F0 × 100. Whole: the rows of beats.csv.</p></div>'
        f'<div class="card"><div class="spread"><p class="h2">Summary by region</p>'
        f'<a class="btn" href="{esc(folder)}/summary.csv" download>Download CSV ({esc(folder)}/summary.csv)</a></div>'
        + _summary_table(rs, outputs)
        + '<p class="sub">Medians over the accepted beats of each region, with their number in brackets (APD for '
          'voltage, CTD for calcium). Click a row to select its region.</p></div>')


@dataclass
class RegionTabs:
    tabs: list[tuple[str, str]]
    panels: list[str]
    data: list[dict]
    css: str
    script: str


def region_tabs(results_dir: Path | str | None, outputs: Sequence["ChannelOutput"], views: Sequence["TraceView"],
                colors: Mapping[str, str]) -> RegionTabs | None:
    """The extra tabs of the page, or ``None`` when the results folder holds no region folder."""

    sets = read_region_sets(results_dir)
    if not sets or not outputs:
        return None
    from .report import _small_png_uri

    return RegionTabs(
        tabs=[(rs.key, rs.title) for rs in sets],
        panels=[region_panel(rs, outputs, views, colors,
                             _small_png_uri(rs.picture, width=900) if rs.picture is not None else None)
                for rs in sets],
        data=[region_data(rs, outputs, views) for rs in sets],
        css=CSS, script=SCRIPT)


CSS = """<style>
.rmapw{background:#fff;border:1px solid var(--bd);border-radius:8px;padding:6px;display:flex;justify-content:center}
canvas.rmap{width:100%;max-width:420px;height:auto;image-rendering:pixelated;cursor:pointer}
.rpick{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:2px 0 8px}
.rpick .seg button{display:inline-flex;align-items:center;gap:5px}
.rpick .sw{width:10px;height:10px}
.rst{cursor:pointer}
</style>"""


CHOICE_TEXT = {"default": "the default reference", "file": "chosen in references.csv",
               "window": "chosen in the settings window", "samples.csv": "chosen in samples.csv"}

SCRIPT = r"""
// region tabs (Layers, Hotspots): data in D.regions, one entry per tab
var RG={},CH={};D.channels.forEach(function(c){CH[c.key]=c});
(D.regions||[]).forEach(function(g){RG[g.key]=g;g.sel="whole";g.cyc=null;g.on={};
 D.channels.forEach(function(c){g.on[c.key+":"+c.prefix+"75"]=true});
 if(g.rle){var n=g.shape[0]*g.shape[1],lab=new Int16Array(n),i=0;for(var k=0;k<g.rle.length;k+=2){lab.fill(g.rle[k],i,i+g.rle[k+1]);i+=g.rle[k+1]}g.lab=lab}
 g.byCode={};Object.keys(g.codes||{}).forEach(function(nm){if(g.codes[nm]!=null)g.byCode[g.codes[nm]]=nm})});
var rtab=null,_onTab=onTab;
onTab=function(id){if(RG[id]){rtab=id;rdraw(RG[id])}else{rtab=null;_onTab(id)}};
window.addEventListener("load",function(){var h=(location.hash||"").slice(1);if(RG[h])setTab(h)});
function rname(nm){return nm==="whole"?"Whole":nm}
function rgb(h){return [parseInt(h.slice(1,3),16),parseInt(h.slice(3,5),16),parseInt(h.slice(5,7),16)]}
function rbeats(g,ch){return ((g.beats[g.sel]||{})[ch])||[]}
function rcycTime(g,cyc){var ts=[];D.channels.forEach(function(c){rbeats(g,c.key).forEach(function(b){if(b.c===cyc&&b.t!=null)ts.push(b.t)})});return ts.length?ts.reduce(function(a,b){return a+b},0)/ts.length:null}
function rdrawMap(g){
 var cv=$("rmap-"+g.key);if(!cv||!g.lab)return;var h=g.shape[0],w=g.shape[1],sc=Math.max(1,Math.floor(360/Math.max(h,w)));
 cv.width=w*sc;cv.height=h*sc;var ctx=cv.getContext("2d"),img=ctx.createImageData(w,h),cols={};
 g.names.forEach(function(nm){if(nm!=="whole")cols[g.codes[nm]]=rgb(g.colors[nm])});
 for(var i=0;i<h*w;i++){var v=g.lab[i],c=cols[v];if(!c){img.data[4*i]=img.data[4*i+1]=img.data[4*i+2]=238;img.data[4*i+3]=255;continue}var on=g.sel==="whole"||g.byCode[v]===g.sel;
  img.data[4*i]=c[0];img.data[4*i+1]=c[1];img.data[4*i+2]=c[2];img.data[4*i+3]=on?255:70}
 var off=document.createElement("canvas");off.width=w;off.height=h;off.getContext("2d").putImageData(img,0,0);
 ctx.imageSmoothingEnabled=false;ctx.clearRect(0,0,cv.width,cv.height);ctx.drawImage(off,0,0,w*sc,h*sc);
 if(g.sel!=="whole"&&g.codes[g.sel]!=null){var code=g.codes[g.sel];ctx.strokeStyle="#000";ctx.lineWidth=Math.max(1.5,sc/4);ctx.beginPath();
  for(var y=0;y<h;y++)for(var x=0;x<w;x++){if(g.lab[y*w+x]!==code)continue;
   if(y===0||g.lab[(y-1)*w+x]!==code){ctx.moveTo(x*sc,y*sc);ctx.lineTo((x+1)*sc,y*sc)}
   if(y===h-1||g.lab[(y+1)*w+x]!==code){ctx.moveTo(x*sc,(y+1)*sc);ctx.lineTo((x+1)*sc,(y+1)*sc)}
   if(x===0||g.lab[y*w+x-1]!==code){ctx.moveTo(x*sc,y*sc);ctx.lineTo(x*sc,(y+1)*sc)}
   if(x===w-1||g.lab[y*w+x+1]!==code){ctx.moveTo((x+1)*sc,y*sc);ctx.lineTo((x+1)*sc,(y+1)*sc)}}
  ctx.stroke()}
 ctx.font="600 "+Math.max(11,Math.min(16,Math.round(sc*1.6)))+"px Arial,Helvetica,sans-serif";ctx.textAlign="center";ctx.textBaseline="middle";
 Object.keys(g.anchors||{}).forEach(function(nm){var a=g.anchors[nm];if(!a)return;var x=(a[1]+0.5)*sc,y=(a[0]+0.5)*sc;
  ctx.lineWidth=3;ctx.strokeStyle="rgba(255,255,255,.85)";ctx.strokeText(nm,x,y);ctx.fillStyle="#000";ctx.fillText(nm,x,y)})}
function rhit(g,e){var cv=$("rmap-"+g.key),r=cv.getBoundingClientRect(),x=Math.floor((e.clientX-r.left)/r.width*g.shape[1]),y=Math.floor((e.clientY-r.top)/r.height*g.shape[0]);
 if(x<0||y<0||x>=g.shape[1]||y>=g.shape[0])return null;return g.byCode[g.lab[y*g.shape[1]+x]]||null}
function rdrawTraces(g){
 var box=$("rfig-tr-"+g.key);if(!box)return;var W=widthOf(box),SH=48,G=4,GG=18,T=8,B=44,nr=g.names.length,chs=D.channels;
 var H=T+chs.length*(nr*(SH+G)-G)+(chs.length-1)*GG+B,dur=tdur(),X=linmap(0,dur,L,W-R);
 var s=svgOpen(W,H,"Traces of every region of "+g.title.toLowerCase()+" on one time axis"),xt=inRange(niceTicks(0,dur,Math.max(4,Math.round(W/110))),0,dur);
 var selT=g.cyc!=null?rcycTime(g,g.cyc):null;
 chs.forEach(function(c,ci){var top0=T+ci*(nr*(SH+G)-G+GG);
  g.names.forEach(function(nm,ri){var top=top0+ri*(SH+G),bot=top+SH,sig=nm==="whole"?c.sig:((g.traces[c.key]||{})[nm]),step=nm==="whole"?c.step:g.step,on=nm===g.sel,col=g.colors[nm];
   s+='<g class="rst" data-rsel="'+g.key+':'+esc(nm)+'" role="button" tabindex="0" aria-label="'+esc(c.name+" "+rname(nm))+'"><title>'+esc(c.name+" "+c.kind+", "+rname(nm)+": click to select")+'</title>';
   s+='<rect x="'+L+'" y="'+top+'" width="'+(W-L-R)+'" height="'+SH+'" style="fill:'+(on?"#000":"#fff")+';fill-opacity:'+(on?".06":"0")+'"/>';
   s+=txt(L-8,top+SH/2+4,rname(nm),"end",' style="fill:'+col+';font-weight:'+(on?"700":"400")+'"');
   if(!sig){s+=txt((L+W-R)/2,top+SH/2+4,"no trace")+"</g>";return}
   var v=sig.filter(function(x){return x!=null}).sort(function(x,y){return x-y});if(!v.length){s+="</g>";return}
   var lo=v[Math.floor(0.002*(v.length-1))],hi=v[Math.ceil(0.998*(v.length-1))],pad=(hi-lo)*0.08||1,Y=linmap(lo-pad,hi+pad,bot,top),cy=function(w){return Y(Math.max(lo-pad,Math.min(hi+pad,w)))};
   var px=W-L-R,per=sig.length/px,d="",first=true;
   if(per>3){for(var k=0;k<px;k++){var a=Math.floor(k*per),b=Math.min(sig.length,Math.floor((k+1)*per)),mn=Infinity,mx=-Infinity,imn=-1,imx=-1;
     for(var j=a;j<b;j++){var w=sig[j];if(w==null)continue;if(w<mn){mn=w;imn=j}if(w>mx){mx=w;imx=j}}
     if(imn<0){first=true;continue}var x=X(a*step*c.dt/1000).toFixed(1),y1=cy(imn<=imx?mn:mx),y2=cy(imn<=imx?mx:mn);
     d+=(first?"M":"L")+x+","+y1.toFixed(1)+(mn<mx?"L"+x+","+y2.toFixed(1):"");first=false}}
   else sig.forEach(function(w,j){if(w==null){first=true;return}d+=(first?"M":"L")+X(j*step*c.dt/1000).toFixed(1)+","+cy(w).toFixed(1);first=false});
   s+='<path d="'+d+'" style="fill:none;stroke:'+col+';stroke-width:'+(on?1.3:0.9)+';stroke-linejoin:round"/></g>';
   if(selT!=null){var sx=X(selT).toFixed(1);s+='<line x1="'+sx+'" x2="'+sx+'" y1="'+top+'" y2="'+bot+'" style="stroke:#000;stroke-opacity:.35;stroke-dasharray:3 3;pointer-events:none"/>'}
   if(on)rbeats(g,c.key).forEach(function(b){if(b.pf==null)return;var jj=Math.round(b.pf/step),w=null;for(var q=0;q<3&&w==null;q++)w=sig[Math.min(sig.length-1,jj+q)];if(w==null)return;
    var x=X(b.pf*c.dt/1000),y=cy(w)-5,tip=c.name+" "+rname(nm)+" beat "+b.b+" (cycle "+b.c+")"+(b.ok?"":": excluded — "+b.why);
    s+='<g class="bk" tabindex="0" role="button" data-rcyc="'+b.c+'" aria-label="'+esc(tip)+'"><title>'+esc(tip)+'</title>'+(b.c===g.cyc?'<circle cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="7" style="fill:none;stroke:#000;stroke-width:1.5"/>':"")+marker("ci",x,y,c.color,b.ok,3.4)+'</g>'})});
  var gt=top0,gb=top0+nr*(SH+G)-G;s+='<line class="pa" x1="'+(L-1)+'" x2="'+(L-1)+'" y1="'+gt+'" y2="'+gb+'"/>';
  s+='<text transform="translate('+(L-56)+','+((gt+gb)/2).toFixed(1)+') rotate(-90)" text-anchor="middle" style="fill:'+c.color+'">'+esc(c.label)+'</text>';
  if(c.pulses)c.pulses.forEach(function(f){var t=f*c.dt/1000;if(t<0||t>dur)return;var x=X(t).toFixed(1);s+='<line x1="'+x+'" x2="'+x+'" y1="'+(gb-6)+'" y2="'+gb+'" style="stroke:#666;stroke-width:1"/>'})});
 s+=xAxis(X,xt,H-B+6,"Time (s)",W);box.innerHTML=s+"</svg>"}
function rdrawChart(g){
 var box=$("rfig-bb-"+g.key);if(!box)return;var W=widthOf(box),H=250,T=10,B=48,dur=tdur(),X=linmap(0,dur,L,W-R);
 var left=[],right=[],names={l:[],r:[]},runit=null,chs=D.channels;
 chs.forEach(function(c){(g.series[c.key]||[]).forEach(function(sr){if(!g.on[c.key+":"+sr[0]])return;var r=sr[2]!=="ms";if(r)runit=sr[2];
  (r?names.r:names.l).push((chs.length>1?c.name+" ":"")+sr[1]);
  rbeats(g,c.key).forEach(function(b){var v=b.m[sr[0]];if(v!=null&&b.t!=null)(r?right:left).push(v)})})});
 var s=svgOpen(W,H,"Beat-by-beat values of "+rname(g.sel)+" on the time axis of the traces"),xt=inRange(niceTicks(0,dur,Math.max(4,Math.round(W/110))),0,dur);
 if(!left.length&&!right.length){box.innerHTML=s+txt(W/2,H/2,names.l.length||names.r.length?"No value of the ticked variables.":"Tick a variable to show it.")+"</svg>";return}
 function axisOf(vals){var lo=Math.min.apply(null,vals),hi=Math.max.apply(null,vals),pad=(hi-lo)*0.12||Math.abs(hi)*0.1||1;return niceTicks(lo-pad,hi+pad,4)}
 var yl=left.length?axisOf(left):null,yr=right.length?axisOf(right):null;
 var YL=yl?linmap(yl[0],yl[yl.length-1],H-B,T):null,YR=yr?linmap(yr[0],yr[yr.length-1],H-B,T):null;
 if(g.cyc!=null){var st=rcycTime(g,g.cyc);if(st!=null){var sx=X(st).toFixed(1);s+='<line x1="'+sx+'" x2="'+sx+'" y1="'+T+'" y2="'+(H-B)+'" style="stroke:#000;stroke-opacity:.35;stroke-dasharray:3 3"/>'}}
 chs.forEach(function(c){(g.series[c.key]||[]).forEach(function(sr){if(!g.on[c.key+":"+sr[0]])return;var Y=sr[2]!=="ms"?YR:YL,d="",first=true,m="";if(!Y)return;
  var dg=sr[2]==="ms"||sr[2]==="%"?1:(sr[2]==="counts/s"?0:3);
  rbeats(g,c.key).forEach(function(b){var v=b.m[sr[0]];if(v==null||b.t==null)return;var x=X(b.t),y=Y(v);
   if(b.ok){d+=(first?"M":"L")+x.toFixed(1)+","+y.toFixed(1);first=false}
   var tip=c.name+" "+rname(g.sel)+" beat "+b.b+" (cycle "+b.c+"): "+sr[1]+" "+fm(v,dg)+(sr[2]&&sr[2]!=="R2"?" "+sr[2]:"")+(b.ok?"":" (excluded — "+b.why+")");
   m+='<g class="bk" tabindex="0" role="button" data-rcyc="'+b.c+'" aria-label="'+esc(tip)+'"><title>'+esc(tip)+'</title>'+(b.c===g.cyc?'<circle cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="8" style="fill:none;stroke:#000;stroke-width:1.5"/>':"")+marker(sr[4],x,y,c.color,b.ok)+'</g>'});
  s+='<path d="'+d+'" style="fill:none;stroke:'+c.color+';stroke-width:1.2'+(sr[3]?';stroke-dasharray:'+sr[3]:"")+'"/>'+m})});
 function short(a){return a.length>3?a.slice(0,3).join(", ")+" and "+(a.length-3)+" more":a.join(", ")}
 if(yl)s+=yAxis(YL,yl,L-6,"l",short(names.l)+" (ms)",T,H-B);
 if(yr)s+=yAxis(YR,yr,W-R+6,"r",short(names.r)+(runit&&runit!=="R2"?" ("+runit+")":""),T,H-B);
 s+=xAxis(X,xt,H-B+6,"Time (s)",W);box.innerHTML=s+"</svg>"}
function rinfo(g){var el=$("rsel-info-"+g.key);if(!el)return;if(g.cyc==null){el.textContent="Click a beat (trace, chart or table) to find it in the others.";return}
 var parts=[];D.channels.forEach(function(c){rbeats(g,c.key).forEach(function(b){if(b.c!==g.cyc)return;parts.push(c.name+" beat "+b.b+": "+(b.v75!=null?c.prefix+"75 "+fm(b.v75,1)+" ms":"no "+c.prefix+"75")+(b.m.dF_F0_pct!=null?", dF/F0 "+fm(b.m.dF_F0_pct,2)+" %":"")+(b.ok?"":" (excluded — "+b.why+")"))})});
 el.textContent=rname(g.sel)+", cycle "+g.cyc+" — "+(parts.join("; ")||"no beat")}
function rdraw(g){rdrawMap(g);rdrawTraces(g);rdrawChart(g);rinfo(g)}
function rrows(g){document.querySelectorAll('#p-'+g.key+' tr.sel').forEach(function(r){r.classList.remove("sel")});
 var box=$("rcycle-"+g.key+"-"+g.sel);if(!box||g.cyc==null)return;
 box.querySelectorAll('tr[data-rcyc="'+g.cyc+'"]').forEach(function(row){row.classList.add("sel")})}
function rpick(g,nm){if(g.names.indexOf(nm)<0)nm="whole";g.sel=nm;
 document.querySelectorAll('[data-rsel^="'+g.key+':"]').forEach(function(b){if(b.tagName==="BUTTON")b.setAttribute("aria-pressed",b.getAttribute("data-rsel")===g.key+":"+nm?"true":"false")});
 document.querySelectorAll('[data-rreg^="'+g.key+':"]').forEach(function(e){e.hidden=e.getAttribute("data-rreg")!==g.key+":"+nm});
 document.querySelectorAll('[data-rname="'+g.key+'"]').forEach(function(e){e.textContent=rname(nm)});
 freeze();rsync(g);rrows(g);rdraw(g)}
function rselect(g,cyc,fromRow){g.cyc=(g.cyc===cyc&&fromRow)?null:cyc;rrows(g);
 var box=$("rcycle-"+g.key+"-"+g.sel);if(!fromRow&&box&&g.cyc!=null)box.querySelectorAll('tr[data-rcyc="'+g.cyc+'"]').forEach(function(row){var bx=row.closest(".cscroll");if(bx)bx.scrollTop=Math.max(0,row.offsetTop-bx.clientHeight/2)});
 rdrawTraces(g);rdrawChart(g);rinfo(g)}
// the panels of a region table scroll down together, as in the Recording tab
function rsync(g){var box=$("rcycle-"+g.key+"-"+g.sel);if(!box||box._sync)return;box._sync=true;
 var P=Array.prototype.slice.call(box.querySelectorAll(".cscroll")),busy=null;
 P.forEach(function(p){p.addEventListener("scroll",function(){if(busy&&busy!==p)return;busy=p;
  P.forEach(function(q){if(q!==p&&q.scrollTop!==p.scrollTop)q.scrollTop=p.scrollTop});
  clearTimeout(p._rt);p._rt=setTimeout(function(){busy=null},80)})})}
function rgroup(el){var p=el.closest&&el.closest("section[role=tabpanel]");return p?RG[p.id.slice(2)]:null}
document.addEventListener("click",function(e){var t=e.target;if(!t.closest)return;
 var cv=t.closest("canvas.rmap");if(cv){var g=RG[cv.id.slice(5)],nm=rhit(g,e);rpick(g,!nm||nm===g.sel?"whole":nm);return}
 var s=t.closest("[data-rsel]");if(s&&!t.closest(".th")){var kv=s.getAttribute("data-rsel").split(":"),g=RG[kv[0]];
  if(g)rpick(g,s.tagName==="BUTTON"?kv[1]:(kv[1]===g.sel&&s.tagName!=="TR"?"whole":kv[1]));return}
 var r=t.closest("[data-rcyc]");if(r){var g=rgroup(r);if(g)rselect(g,+r.getAttribute("data-rcyc"),r.tagName==="TR")}});
document.addEventListener("mousemove",function(e){var cv=e.target;if(!cv.classList||!cv.classList.contains("rmap"))return;var g=RG[cv.id.slice(5)],nm=rhit(g,e);cv.title=nm?rname(nm)+": click to select":"Whole ROI"});
document.addEventListener("keydown",function(e){if(e.key!=="Enter"&&e.key!==" ")return;var t=e.target;if(!t.closest)return;
 var r=t.closest("[data-rcyc]"),s=t.closest("[data-rsel]");
 if(r){var g=rgroup(r);if(g){e.preventDefault();rselect(g,+r.getAttribute("data-rcyc"),r.tagName==="TR")}}
 else if(s&&s.tagName!=="BUTTON"){var kv=s.getAttribute("data-rsel").split(":");if(RG[kv[0]]){e.preventDefault();rpick(RG[kv[0]],kv[1])}}});
document.addEventListener("change",function(e){var t=e.target;if(!t||!t.getAttribute)return;
 Object.keys(RG).forEach(function(k){var a="data-rs-"+k;if(!t.hasAttribute(a))return;var g=RG[k],u=t.getAttribute("data-unit");g.on[t.getAttribute(a)]=t.checked;
  if(t.checked&&u!=="ms")document.querySelectorAll("input["+a+"]").forEach(function(o){var ou=o.getAttribute("data-unit");
   if(o!==t&&o.checked&&ou!=="ms"&&ou!==u){o.checked=false;g.on[o.getAttribute(a)]=false}});
  rdrawChart(g)})});
var rrz=null;window.addEventListener("resize",function(){clearTimeout(rrz);rrz=setTimeout(function(){if(rtab)rdraw(RG[rtab])},150)});
Object.keys(RG).forEach(function(k){rsync(RG[k])});
"""
