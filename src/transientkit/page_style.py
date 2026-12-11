"""Shared look of every HTML page TransientKit writes: one self-contained file per page.

The look is the lab's Estilo Cardiaco (``transientkit.style``, vendored): the colours are its tokens, light by
default and dark behind a button; headings in Manrope and text in Inter when installed, else Segoe UI (no web fonts
and no embedded fonts, so the page stays small and loads nothing). A granate app bar with the product name, then
the recording's title, metadata and indicator boxes, underlined tabs, cards, and sortable tables with a sticky
header and frozen first columns. The granate marks identity only (app bar, selected tab); data keep their colours
(voltage blue, calcium vermillion, Okabe-Ito) and states are said by chips with a word.

The page structure, tables and sorting come from the one-page series report of SparkSimple (same authors, same
licence, GPL-3.0-or-later). A page holds its CSS and JS inline, its data as embedded JSON and its images as
``data:`` URIs; it loads nothing (Content-Security-Policy ``default-src 'none'``) and works opened from disk.
"""

from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .style import colors as _token_colors, font_stack as _font_stack

CSP = ("default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; "
       "base-uri 'none'; form-action 'none'")

# The page's CSS variables, from the Estilo Cardiaco tokens (light on ``.om``, dark on ``.om.dark``, the class the
# theme button sets). The short names are the page's own and stay, because the page scripts and the study pages
# use them; each one is now a token. Interface: surfaces, ink, borders, the granate (``brand``: top bar and the
# selected-tab marker only), ``brand-ink`` (links, the selected tab's label), ``brand-tint`` (the selected row),
# ``focus``; chips and notes: the status pairs (ok, warn, bad, info). Plots: the data colours (accepted beat
# ``data-3``, excluded ``data-calcium``, APD50/75/90 ``data-voltage``/``data-3``/``data-4``, stimulus ``data-4``,
# trace ``data-ink``); the granate never colours data.
_VAR_TOKENS = (
    ("bg", "surface-0"), ("surf", "surface-1"), ("s2", "surface-2"), ("bd", "border"), ("bdc", "border-control"),
    ("tx", "ink"), ("mu", "ink-muted"), ("grid", "border"),
    ("brand", "brand"), ("brandh", "brand-hover"), ("onbrand", "on-brand"), ("bink", "brand-ink"),
    ("sel", "brand-tint"), ("focus", "focus"),
    ("okb", "ok-bg"), ("okt", "ok-ink"), ("wnb", "warn-bg"), ("wnt", "warn-ink"), ("nob", "bad-bg"), ("not", "bad-ink"),
    ("crb", "bad-bg"), ("crt", "bad-ink"), ("acb", "info-bg"), ("act", "info-ink"), ("acs", "info-bg"),
    ("lbb", "surface-2"), ("lbt", "ink-muted"),
    ("ok", "data-3"), ("no", "data-calcium"), ("ac", "data-voltage"), ("wn", "data-calcium-2"), ("lb", "data-4"),
    ("v", "data-3"), ("ca", "data-calcium"), ("sig", "data-ink"), ("chv", "data-voltage"), ("chc", "data-calcium"),
)


def _theme_vars(theme: str) -> str:
    c = _token_colors(theme)
    return f"color-scheme:{theme};" + ";".join(f"--{name}:{c[token]}" for name, token in _VAR_TOKENS)


_FONTS = (f"--font-display:{_font_stack('display')};--font-sans:{_font_stack('sans')};"
          f"--font-mono:{_font_stack('mono')}")

CSS = (r"""
*{box-sizing:border-box}
body{margin:0}
.om{""" + _theme_vars("light") + ";" + _FONTS + r""";
font-family:var(--font-sans);background:var(--bg);color:var(--tx);font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased;line-height:1.5;min-height:100vh;font-size:14px}
.om.dark{""" + _theme_vars("dark") + r"""}
.wrap{width:100%;padding:16px 16px 40px;display:flex;flex-direction:column;gap:16px}
.card{background:var(--surf);border:1px solid var(--bd);border-radius:10px;padding:16px;min-width:0;display:flex;flex-direction:column;gap:12px}
[hidden]{display:none!important}
h1{margin:0;font-family:var(--font-display);font-size:22px;line-height:28px;font-weight:700;overflow-wrap:anywhere}
.h2{font-family:var(--font-display);font-size:17px;line-height:24px;font-weight:700;margin:0}
.h3{font-family:var(--font-display);font-size:14px;line-height:20px;font-weight:700;margin:4px 0 0}
.sub{font-size:12px;line-height:16px;color:var(--mu);margin:0}
p{margin:0}
a{color:var(--bink)}
.om :focus-visible{outline:2px solid var(--focus);outline-offset:2px}
a:focus-visible{border-radius:3px}
code,.mono{font-family:var(--font-mono);font-size:12px;overflow-wrap:anywhere}
.row{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}
.spread{display:flex;flex-wrap:wrap;gap:8px 12px;justify-content:space-between;align-items:center}
.chip{display:inline-flex;align-items:center;gap:4px;font-size:12px;line-height:16px;font-weight:600;padding:2px 10px;border-radius:999px;background:var(--acb);color:var(--act);white-space:nowrap}
.chip.ok{background:var(--okb);color:var(--okt)}.chip.no{background:var(--nob);color:var(--not)}.chip.i{background:var(--acb);color:var(--act)}
.chip.w{background:var(--wnb);color:var(--wnt)}.chip.lb{background:var(--lbb);color:var(--lbt)}.chip.c{background:var(--crb);color:var(--crt)}
.chip.mu{background:var(--s2);color:var(--mu)}
.dotc{width:8px;height:8px;border-radius:50%;background:currentColor}
.btn{font:inherit;font-size:13px;font-weight:500;color:var(--tx);background:var(--surf);border:1px solid var(--bdc);border-radius:6px;min-height:32px;min-width:32px;padding:0 12px;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:6px;text-decoration:none}
.btn:hover{background:var(--s2)}
.sv{width:100%;height:auto;display:block}
.tx{fill:var(--mu);font-size:13px;font-family:inherit}
.txs{fill:var(--tx);font-size:13px;font-weight:600;font-family:inherit}
.axl{stroke:var(--mu);stroke-width:1;fill:none}
.gl{stroke:var(--grid);stroke-width:1}
.tbox{overflow:auto;border:1px solid var(--bd);border-radius:10px;max-height:520px;background:var(--surf)}
table{border-collapse:collapse;width:100%;font-size:13px}
th{text-align:left;padding:0;border-bottom:1px solid var(--bd);white-space:nowrap;position:sticky;top:0;z-index:1}
th.plain{padding:6px 8px;font-size:12px;font-weight:600;color:var(--mu)}
.th{font:inherit;font-size:12px;font-weight:600;color:var(--mu);background:transparent;border:0;cursor:pointer;min-height:34px;padding:0 8px;display:inline-flex;align-items:center;gap:3px;width:100%}
.th:hover{color:var(--tx)}
td{padding:6px 8px;border-bottom:1px solid var(--bd);white-space:nowrap}
td.wr{white-space:normal;min-width:220px}
td.n,th.n .th{text-align:right;justify-content:flex-end}
tr:last-child td{border-bottom:0}
tbody tr:hover td{background:var(--bg)}
tr.sel td{background:var(--sel)}
.tbox th:first-child,.tbox td:first-child{position:sticky;left:0}
.tbox th:first-child{z-index:2}
.tbox td:first-child{z-index:1;background:var(--surf);box-shadow:inset -1px 0 0 var(--bd)}
tbody tr:hover td:first-child{background:var(--bg)}
table.kv{width:auto}
table.kv th{position:static;background:transparent;border-bottom:1px solid var(--bd);padding:6px 16px 6px 0;font-size:12px;font-weight:600;color:var(--mu);vertical-align:top}
table.kv td{white-space:normal;overflow-wrap:anywhere}
/* table colours: headers on surface-2; a column that belongs to one channel is underlined in that channel's data
   colour (voltage blue, calcium vermillion); zebra rows, light bands for the metric groups; greyed rows stay grey */
.om{--thb:var(--s2);--zb:color-mix(in srgb,var(--tx) 4%,transparent)}
th{background:var(--thb)}
th.ch-voltage{box-shadow:inset 0 -3px 0 var(--chv)}
th.ch-calcium{box-shadow:inset 0 -3px 0 var(--chc)}
th.ch-voltage,th.ch-calcium,th.ch-voltage .th,th.ch-calcium .th{color:var(--tx)}
tbody tr:nth-child(even) td{background-image:linear-gradient(var(--zb),var(--zb))}
.mg-tim{--mg:#56B4E9}.mg-dur{--mg:#009E73}.mg-rel{--mg:#CC79A7}.mg-rate{--mg:#E69F00}.mg-amp{--mg:#F0E442}.mg-id{--mg:var(--mu)}
th[class*="mg-"]{background:color-mix(in srgb,var(--mg) 24%,var(--surf))}
td[class*="mg-"]{background-color:color-mix(in srgb,var(--mg) 8%,var(--surf))}
.om.dark th[class*="mg-"]{background:color-mix(in srgb,var(--mg) 30%,var(--surf))}
.om.dark td[class*="mg-"]{background-color:color-mix(in srgb,var(--mg) 11%,var(--surf))}
th[class*="mg-"] .th,th[class*="mg-"]{color:var(--tx)}
th.gs,td.gs{border-left:1px solid var(--bd)}
table tr.out td,table td.ex{color:var(--mu);background-color:color-mix(in srgb,var(--mu) 16%,var(--surf))}
table tr.out td a{color:var(--mu)}
.om.dark table tr.out td,.om.dark table td.ex{background-color:color-mix(in srgb,var(--mu) 28%,var(--surf))}
table tr.sel td{background:var(--sel)}
/* frozen columns (class fz, offsets set by the page script): they stay on the left while the table scrolls
   sideways, opaque so scrolled cells never show through */
.tbox .fz{position:sticky;z-index:1;background-color:var(--surf)}
.tbox th.fz{z-index:3;background-color:var(--thb)}
.tbox .fzl{box-shadow:inset -1px 0 0 var(--bd)}
.tbox tbody tr:hover .fz{background-color:var(--bg)}
.tbox tr.out .fz{background-color:color-mix(in srgb,var(--mu) 16%,var(--surf))}
.om.dark .tbox tr.out .fz{background-color:color-mix(in srgb,var(--mu) 28%,var(--surf))}
.tbox tr.sel .fz{background-color:var(--sel)}
.bm{display:inline-block;width:9px;height:9px;border-radius:50%;border:1.6px solid var(--c);margin-left:4px;vertical-align:-1px;box-sizing:border-box}
.bm.ok{background:var(--c)}.bm.ex{background:var(--surf)}
.gr{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:16px;align-items:start}
.cols2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px;align-items:start}
.vw{display:flex;flex-direction:column;gap:16px;min-width:0}
figure{margin:0}
img.fig{max-width:100%;height:auto;display:block;border-radius:6px;background:#fff}
/* header: the granate app bar (product name, version, theme button), then the recording's title, metadata and
   indicators on surface-0, then the tabs */
.hdr{background:var(--bg);border-bottom:1px solid var(--bd)}
.appbar{display:flex;align-items:center;gap:12px;min-height:44px;padding:0 16px;background:var(--brand);color:var(--onbrand)}
.appname{font-family:var(--font-display);font-weight:700;font-size:15px;letter-spacing:.01em}
.appbar .sp{flex:1}
.appbar .ver{font-size:12px;color:var(--onbrand)}
.appbar .btn{min-height:28px;padding:0 10px;font-size:12px;background:transparent;color:var(--onbrand);border-color:var(--onbrand)}
.appbar .btn:hover{background:var(--brandh)}
.appbar :focus-visible{outline-color:var(--onbrand)}
.hdr-in{padding:12px 16px 4px;display:flex;flex-direction:column;gap:8px}
.hrow{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:4px 16px}
.hl1{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 16px;min-width:0}
.hl1 .sub{overflow-wrap:anywhere;min-width:0}
.hr1{display:flex;flex-wrap:wrap;align-items:center;gap:6px;justify-content:flex-end}
.hr1 .btn{min-height:28px;padding:0 10px;font-size:12px}
.kvs{display:flex;flex-wrap:wrap;gap:2px 16px;align-items:baseline}
.kvs div{display:flex;flex-direction:row;gap:5px;align-items:baseline;line-height:1.2}
.kvs .l{font-size:12px;color:var(--mu)}
.kvs .v{font-size:14px;font-weight:600}
.hrow2{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:8px;padding-bottom:4px}
.ind{display:flex;flex-direction:column;background:var(--surf);border:1px solid var(--bd);border-radius:10px;padding:4px 12px;line-height:1.15;min-width:0}
.ind .l{font-size:12px;font-weight:600;color:var(--mu);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:flex;align-items:center;gap:6px}
.ind[style*="--kc"] .l::before{content:"";flex:none;width:8px;height:8px;border-radius:50%;background:var(--kc)}
.ind .v{font-size:24px;line-height:28px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ind .v small{font-size:12px;font-weight:400;color:var(--mu);margin-left:4px}
.ind.ok{background:var(--okb);border-color:var(--okb)}.ind.ok .v,.ind.ok .l,.ind.ok .v small{color:var(--okt)}
.ind.no{background:var(--nob);border-color:var(--nob)}.ind.no .v,.ind.no .l,.ind.no .v small{color:var(--not)}
.ind.ac{background:var(--acb);border-color:var(--acb)}.ind.ac .v,.ind.ac .l,.ind.ac .v small{color:var(--act)}
.ind.w{background:var(--wnb);border-color:var(--wnb)}.ind.w .v,.ind.w .l,.ind.w .v small{color:var(--wnt)}
.tabs{display:flex;flex-wrap:wrap;justify-content:flex-start;gap:4px;padding:0 12px}
.tab{font:inherit;font-size:13px;line-height:20px;font-weight:600;color:var(--mu);background:transparent;border:0;border-bottom:3px solid transparent;border-radius:0;min-height:36px;padding:8px 12px 5px;margin-bottom:-1px;cursor:pointer;white-space:nowrap}
.tab:hover{color:var(--tx)}
.tab[aria-selected=true]{color:var(--bink);border-bottom-color:var(--brand)}
main section[role=tabpanel]{display:flex;flex-direction:column;gap:16px}
.seg{display:inline-flex;flex-wrap:wrap;background:var(--surf);border:1px solid var(--bdc);border-radius:6px;padding:2px;gap:2px}
.seg button{font:inherit;font-size:12px;font-weight:500;color:var(--mu);background:transparent;border:1px solid transparent;border-radius:4px;min-height:30px;padding:0 10px;cursor:pointer}
.seg button:hover{color:var(--tx)}
.seg button[aria-pressed=true]{background:var(--sel);color:var(--tx);font-weight:600;border-color:var(--bd)}
/* warnings and steps */
.warns{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px}
.warns li{background:var(--wnb);color:var(--tx);padding:6px 10px;border-radius:6px}
.warns li.no{background:var(--nob)}
.warns li.i{background:var(--acb)}
.warns li b{color:var(--wnt)}.warns li.no b{color:var(--not)}.warns li.i b{color:var(--act)}
ol.steps{margin:0;padding:0;list-style:none;counter-reset:st;display:flex;flex-direction:column;gap:12px}
ol.steps>li{counter-increment:st;display:grid;grid-template-columns:30px minmax(0,1fr);gap:4px 10px;align-items:start}
ol.steps>li::before{content:counter(st);display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:var(--s2);color:var(--mu);font-weight:600;font-size:13px}
ol.steps>li>div{display:flex;flex-direction:column;gap:6px;min-width:0}
.leg{font-size:12px;color:var(--mu);gap:6px 16px}
.leg span{display:inline-flex;align-items:center;gap:5px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:middle}
.bk{cursor:pointer}
.nodata{color:var(--mu);font-style:italic;border:1px dashed var(--bd);border-radius:10px;padding:16px;text-align:center}
details.more{background:var(--surf);border:1px solid var(--bd);border-radius:10px;padding:6px 16px}
details.more>summary{cursor:pointer;font-family:var(--font-display);font-size:14px;font-weight:700;min-height:30px;display:flex;align-items:center}
details.more>div{display:flex;flex-direction:column;gap:12px;padding:6px 0 10px}
.foot{text-align:center;margin-top:6px}
@media (max-width:800px){.cols2{grid-template-columns:minmax(0,1fr)}.gr{grid-template-columns:minmax(0,1fr)}h1{font-size:18px}.ind .v{font-size:20px}.wrap{padding:10px 10px 30px}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media print{.tabs,.hr1 .btn,.appbar .btn{display:none}section[role=tabpanel][hidden]{display:flex!important}}
""")

# Shared helpers: theme button, tabs (with arrow keys), sortable tables (cells carry data-v), axes for SVG plots.
JS_COMMON = r"""
var $=function(id){return document.getElementById(id)};
var esc=function(s){return String(s==null?"":s).replace(/[&<>"']/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]})};
var fm=function(v,d){return (v==null||!isFinite(v))?"—":Number(v).toFixed(d).replace("-","−")};
function niceTicks(lo,hi,n){
 if(!(hi>lo)){hi=lo+(Math.abs(lo)*0.1||1)}
 var raw=(hi-lo)/n,mag=Math.pow(10,Math.floor(Math.log10(raw)));
 var st_=[1,2,2.5,5,10].map(function(m){return m*mag}).find(function(s){return s>=raw-1e-12})||10*mag;
 var t=Math.floor(lo/st_+1e-9)*st_,out=[+t.toFixed(12)];
 while(out[out.length-1]<hi-1e-9*st_)out.push(+(out[out.length-1]+st_).toFixed(12));
 return out}
function dec(ticks){var s_=ticks.length>1?Math.abs(ticks[1]-ticks[0]):1,d=0;while(d<5&&Math.abs(s_*Math.pow(10,d)-Math.round(s_*Math.pow(10,d)))>1e-6)d++;return d}
function plot(o){ // axes that start and end on a labelled tick; xr: exact x range
 var W_=o.W,H_=o.H,l=o.l||58,r=o.r||14,t=o.t||14,b=o.b||42;
 if(o.xr)o.xt=o.xt.filter(function(v){return v>=o.xr[0]-1e-9&&v<=o.xr[1]+1e-9});
 var x0=o.xr?o.xr[0]:o.xt[0],x1=o.xr?o.xr[1]:o.xt[o.xt.length-1],y0=o.yt[0],y1=o.yt[o.yt.length-1],xd=dec(o.xt),yd=dec(o.yt);
 var X=function(v){return l+(v-x0)/(x1-x0)*(W_-l-r)},Y=function(v){return t+(y1-v)/(y1-y0)*(H_-t-b)};
 var s="";
 o.yt.forEach(function(v){s+='<line class="gl" x1="'+l+'" x2="'+(W_-r)+'" y1="'+Y(v).toFixed(1)+'" y2="'+Y(v).toFixed(1)+'"/>'});
 s+='<line class="axl" x1="'+l+'" y1="'+t+'" x2="'+l+'" y2="'+(H_-b)+'"/><line class="axl" x1="'+l+'" y1="'+(H_-b)+'" x2="'+(W_-r)+'" y2="'+(H_-b)+'"/>';
 o.yt.forEach(function(v){s+='<text class="tx" x="'+(l-7)+'" y="'+(Y(v)+4).toFixed(1)+'" text-anchor="end">'+fm(v,yd)+'</text>'});
 o.xt.forEach(function(v){s+='<line class="axl" x1="'+X(v).toFixed(1)+'" x2="'+X(v).toFixed(1)+'" y1="'+(H_-b)+'" y2="'+(H_-b+4)+'"/><text class="tx" x="'+X(v).toFixed(1)+'" y="'+(H_-b+18)+'" text-anchor="middle">'+fm(v,xd)+'</text>'});
 if(o.xlab)s+='<text class="tx" x="'+((l+W_-r)/2).toFixed(1)+'" y="'+(H_-4)+'" text-anchor="middle">'+esc(o.xlab)+'</text>';
 if(o.ylab)s+='<text class="tx" x="'+(l+6)+'" y="'+(t+12)+'">'+esc(o.ylab)+'</text>';
 return {s:s,X:X,Y:Y,l:l,r:r,t:t,b:b}}
function svgOpen(W,H,label){return '<svg class="sv" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+esc(label)+'">'}
function widthOf(el){return Math.max(320,Math.min(2400,Math.round((el&&el.clientWidth)||900)))}
var TH={theme:"light"};
function applyTheme(){var a=$("app");a.className="om"+(TH.theme==="dark"?" dark":"");var b=$("theme");if(b){b.textContent=TH.theme==="dark"?"Light":"Dark";b.setAttribute("aria-pressed",TH.theme==="dark"?"true":"false")}}
function setTab(id,focus){document.querySelectorAll('[role=tab]').forEach(function(b){var on=b.getAttribute("data-tab")===id;b.setAttribute("aria-selected",on?"true":"false");b.tabIndex=on?0:-1;var p=$(b.getAttribute("aria-controls"));if(p)p.hidden=!on;if(on&&focus)b.focus()});
 freeze();if(typeof onTab==="function")onTab(id)}
// frozen columns: the left offset of each .fz cell is the width of the columns before it (last header row)
function freeze(){document.querySelectorAll("table[data-frozen]").forEach(function(t){var n=+t.getAttribute("data-frozen"),head=t.tHead?t.tHead.rows[t.tHead.rows.length-1]:null;if(!head||!t.offsetWidth)return;
 var lefts=[0];for(var i=0;i<n;i++)lefts.push(lefts[i]+head.cells[i].getBoundingClientRect().width);
 Array.prototype.forEach.call(t.rows,function(r){var c=0;Array.prototype.forEach.call(r.cells,function(cell){if(cell.classList.contains("fz")&&c<n)cell.style.left=lefts[c]+"px";c+=cell.colSpan})})})}
var frz=null;window.addEventListener("resize",function(){clearTimeout(frz);frz=setTimeout(freeze,120)});
window.addEventListener("load",freeze);
function sortTable(btn){
 var th=btn.closest("th"),tr=th.parentNode,idx=Array.prototype.indexOf.call(tr.children,th),tbl=th.closest("table"),body=tbl.tBodies[0];
 var dir=th.getAttribute("aria-sort")==="ascending"?-1:1;
 tr.querySelectorAll("th").forEach(function(h){h.setAttribute("aria-sort","none");var m=h.querySelector(".ar");if(m)m.textContent=""});
 th.setAttribute("aria-sort",dir===1?"ascending":"descending");var ar=th.querySelector(".ar");if(ar)ar.textContent=dir===1?"▲":"▼";
 var rows=Array.prototype.slice.call(body.rows);
 function key(r){var c=r.children[idx];var v=c?(c.hasAttribute("data-v")?c.getAttribute("data-v"):c.textContent):"";var n=parseFloat(v);return (v!==""&&isFinite(n)&&/^\s*[-+]?[\d.]/.test(v))?{n:n}:{s:v.toLowerCase()}}
 rows.sort(function(a,b){var x=key(a),y=key(b);var ex=(x.s===""||x.s==="—"),ey=(y.s===""||y.s==="—");if(ex&&ey)return 0;if(ex)return 1;if(ey)return -1;
  if(x.n!=null&&y.n!=null)return (x.n-y.n)*dir;if(x.n!=null)return -1;if(y.n!=null)return 1;return (x.s<y.s?-1:x.s>y.s?1:0)*dir});
 rows.forEach(function(r){body.appendChild(r)})}
document.addEventListener("click",function(e){
 var t=e.target.closest("[data-tab],.th,#theme");if(!t)return;
 if(t.id==="theme"){TH.theme=TH.theme==="dark"?"light":"dark";applyTheme();if(typeof onTheme==="function")onTheme();return}
 if(t.hasAttribute("data-tab")){setTab(t.getAttribute("data-tab"));return}
 if(t.classList.contains("th")){sortTable(t);return}});
document.addEventListener("keydown",function(e){
 var t=e.target;if(!(t&&t.getAttribute&&t.getAttribute("role")==="tab"))return;
 if(["ArrowRight","ArrowLeft","Home","End"].indexOf(e.key)<0)return;
 var tabs=Array.prototype.slice.call(document.querySelectorAll('[role=tab]')),i=tabs.indexOf(t),n=e.key==="Home"?0:(e.key==="End"?tabs.length-1:(i+(e.key==="ArrowRight"?1:-1)+tabs.length)%tabs.length);
 e.preventDefault();setTab(tabs[n].getAttribute("data-tab"),true)});
"""


# ---------------------------------------------------------------------------------------------------------------
# Small builders (all return escaped HTML)

def esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    if isinstance(value, str):
        return value.strip() in ("", "nan", "NaN", "None")
    try:
        import pandas as pd
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def fmt(value: object, digits: int = 1) -> str:
    """Number with ``digits`` decimals (``–`` when missing); text as is (escaped)."""

    if is_missing(value):
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}".replace("-", "−")
    return esc(value)


def chip(text: str, cls: str = "i", title: str | None = None) -> str:
    tip = f' title="{esc(title)}"' if title else ""
    return f'<span class="chip {cls}"{tip}><span class="dotc"></span>{esc(text)}</span>'


def indicator(label: str, value: str, unit: str = "", cls: str = "", color: str | None = None,
              title: str | None = None) -> str:
    """One indicator box; ``value`` is already-formatted HTML-safe text."""

    style = f' style="--kc:{color}"' if color else ""
    tip = f' title="{esc(title)}"' if title else ""
    small = f"<small>{esc(unit)}</small>" if unit else ""
    return (f'<div class="ind {cls}"{style}{tip}><span class="l">{esc(label)}</span>'
            f'<span class="v">{value}{small}</span></div>')


def kv_table(rows: Iterable[tuple[str, str]], label: str = "Details") -> str:
    """Key/value table; values are HTML."""

    body = "".join(f"<tr><th scope='row'>{esc(k)}</th><td>{v}</td></tr>" for k, v in rows)
    return f'<table class="kv" aria-label="{esc(label)}"><tbody>{body}</tbody></table>'


def sortable_table(columns: Sequence[tuple[str, str]], rows: Sequence[Sequence[tuple[str, object]]],
                   label: str, numeric: Iterable[str] = (), wrap: Iterable[str] = (), max_height: int | None = None,
                   row_attrs: Sequence[dict] | None = None, header_classes: Mapping[str, str] | None = None,
                   frozen: int = 1) -> str:
    """A table sorted by clicking its headers.

    ``columns``: (key, header). ``rows``: per row, per column, ``(html, sort_value)``;
    the sort value goes to ``data-v`` (numbers sort as numbers, blanks last). ``header_classes``: extra classes
    of a column's header (``ch-voltage``/``ch-calcium`` tints it by channel kind); a row attribute
    ``class="out"`` greys the row (excluded, not in the statistics, failed). ``frozen``: the first columns stay
    on the left when the table scrolls sideways (the header row stays on top when it scrolls down).
    """

    numeric, wrap = set(numeric), set(wrap)
    if not rows:
        return '<p class="nodata">None.</p>'
    header_classes = header_classes or {}

    def fz(i):
        return ("fz" + (" fzl" if i == frozen - 1 else "")) if i < frozen else ""

    def th_class(i, key):
        classes = " ".join(c for c in ("n" if key in numeric else "", header_classes.get(key, ""), fz(i)) if c)
        return f' class="{classes}"' if classes else ""

    head = "".join(
        f'<th scope="col" aria-sort="none"{th_class(i, key)}><button type="button" class="th">'
        f'{esc(title)}<span class="ar" aria-hidden="true"></span></button></th>' for i, (key, title) in enumerate(columns))
    body = []
    for i, row in enumerate(rows):
        cells = []
        for j, ((key, _), (content, sort_value)) in enumerate(zip(columns, row)):
            names = " ".join(c for c in ("n" if key in numeric else ("wr" if key in wrap else ""), fz(j)) if c)
            cls = f" class='{names}'" if names else ""
            v = "" if is_missing(sort_value) else (repr(float(sort_value)) if isinstance(sort_value, (int, float, np.integer, np.floating)) and not isinstance(sort_value, bool) else str(sort_value))
            cells.append(f'<td{cls} data-v="{esc(v)}">{content}</td>')
        attrs = "".join(f' {k}="{esc(v)}"' for k, v in (row_attrs[i].items() if row_attrs else ()))
        body.append(f"<tr{attrs}>" + "".join(cells) + "</tr>")
    style = f' style="max-height:{int(max_height)}px"' if max_height else ""
    return (f'<div class="tbox"{style}><table aria-label="{esc(label)}" data-frozen="{int(frozen)}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def png_data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def json_ready(value):
    """Plain JSON types; NaN/inf become null; arrays become lists."""

    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_ready(v) for v in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Path):
        return str(value)
    if value is None:
        return None
    try:
        import pandas as pd
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def embed_json(data) -> str:
    """JSON for a ``<script type="application/json">`` block (``</`` cannot close the script)."""

    text = json.dumps(json_ready(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return text.replace("<", "\\u003c")  # valid JSON; nothing in it can close the script element


def _indicator_rows(indicators: str | Sequence[str]) -> str:
    if isinstance(indicators, str):
        return f'<div class="hrow2" aria-label="Summary">{indicators}</div>'
    return ('<div class="hrows" aria-label="Summary">'
            + "".join(f'<div class="hrow2">{row}</div>' for row in indicators) + "</div>")


PRODUCT = "TransientKit"


def _version_number(version: str) -> str:
    """The version shown in the app bar beside the product name: ``"TransientKit 0.1.0"`` -> ``"0.1.0"``."""

    return version[len(PRODUCT):].strip() if version.startswith(PRODUCT + " ") else version


def page(*, title: str, name: str, subtitle: str = "", meta: Sequence[tuple[str, str]] = (), chips: str = "",
         version: str = "", indicators: str | Sequence[str] = "", tabs: Sequence[tuple[str, str]] = (), panels: Sequence[str] = (),
         data=None, script: str = "", foot: str = "") -> str:
    """A complete page: header (name, metadata, chips, theme button, indicators), tabs and their panels.

    ``tabs``: (id, label); ``panels``: HTML of each tab's panel (same order). With one panel
    no tab bar is drawn. ``indicators``: the HTML of one row of indicator boxes, or a list of rows (one per
    channel, say). ``data`` is embedded as JSON (``id="embedded-data"``); ``script`` runs after
    the shared helpers and may define ``onTab(id)`` and ``onTheme()``.
    """

    meta_html = "".join(f'<div><span class="l">{esc(k)}</span><span class="v">{v}</span></div>' for k, v in meta)
    nav = ""
    sections = []
    if len(tabs) > 1:
        nav = ('<nav class="tabs" role="tablist" aria-label="Page sections">' + "".join(
            f'<button type="button" class="tab" role="tab" id="t-{tid}" data-tab="{tid}" aria-controls="p-{tid}" '
            f'aria-selected="{"true" if i == 0 else "false"}" tabindex="{0 if i == 0 else -1}">{esc(label)}</button>'
            for i, (tid, label) in enumerate(tabs)) + "</nav>")
        for i, ((tid, _), body) in enumerate(zip(tabs, panels)):
            sections.append(f'<section id="p-{tid}" role="tabpanel" aria-labelledby="t-{tid}" tabindex="0"'
                            f'{"" if i == 0 else " hidden"}>{body}</section>')
    else:
        sections = [f"<section>{body}</section>" for body in panels]
    data_block = (f'<script type="application/json" id="embedded-data">{embed_json(data)}</script>'
                  if data is not None else "")
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        f"<meta http-equiv=\"Content-Security-Policy\" content=\"{CSP}\">\n"
        f"<title>{esc(title)}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
        '<div class="om" id="app">\n<header class="hdr">'
        f'<div class="appbar"><span class="appname">{PRODUCT}</span><span class="sp"></span>'
        + (f'<span class="ver">{esc(_version_number(version))}</span>' if version else "")
        + '<button class="btn" id="theme" type="button" aria-pressed="false" aria-label="Switch between light and dark mode">Dark</button></div>'
        '<div class="hdr-in"><div class="hrow">'
        f'<div class="hl1"><h1 title="{esc(name)}">{esc(name)}</h1>'
        + (f'<span class="sub">{subtitle}</span>' if subtitle else "")
        + (f'<div class="kvs" aria-label="Metadata">{meta_html}</div>' if meta_html else "")
        + f'</div><div class="hr1">{chips}</div></div>'
        + (_indicator_rows(indicators) if indicators else "")
        + f"</div>{nav}</header>\n<main class=\"wrap\">{''.join(sections)}"
        + (f'<p class="sub foot">{foot}</p>' if foot else "")
        + f"</main>\n</div>\n{data_block}\n<script>\n(function(){{\"use strict\";\n{JS_COMMON}\n{script}\napplyTheme();\n}})();\n</script>\n</body>\n</html>\n"
    )
