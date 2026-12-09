"""Shared look of every HTML page TransientKit writes: one self-contained file per page.

The style is adapted from the one-page series report of SparkSimple (same
authors, same licence, GPL-3.0-or-later): CSS variables with the Okabe-Ito
palette, a light theme by default and a soft dark theme behind a button,
a header with a row of indicator boxes, pill tabs, cards, and sortable tables
with a sticky header and first column. Colour carries one meaning everywhere:
green = enters the statistics / accepted, orange-red = excluded, amber =
warning, blue = ROI / selection.

A page holds its CSS and JS inline, its data as embedded JSON and its images
as ``data:`` URIs; it loads nothing (Content-Security-Policy ``default-src
'none'``) and works opened from disk.
"""

from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

CSP = ("default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; "
       "base-uri 'none'; form-action 'none'")

CSS = r"""
*{box-sizing:border-box}
body{margin:0}
.om{--bg:#FAFBFC;--surf:#FFFFFF;--bd:#E3E7EC;--tx:#1F2630;--mu:#5B6573;--ok:#009E73;--no:#D55E00;--ac:#0072B2;--wn:#E69F00;--lb:#CC79A7;--grid:#E3E7EC;--acs:#E3EFF8;
--okb:#D8F1E8;--okt:#00644A;--nob:#FBE3D3;--not:#8A3800;--acb:#D7E8F4;--act:#004F7C;--wnb:#FCEFCC;--wnt:#755000;--lbb:#F5E2EE;--lbt:#793A62;--crb:#FBE0DA;--crt:#8E2A14;
--v:#009E73;--ca:#D55E00;--sig:#1F2630;
font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;background:var(--bg);color:var(--tx);font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased;line-height:1.45;min-height:100vh;font-size:14px}
.om.dark{--bg:#1E2329;--surf:#262C34;--bd:#38404A;--tx:#E6EAEF;--mu:#A5AFBB;--ok:#2DC9A0;--no:#F08A4B;--ac:#4DA8E0;--wn:#F2B84A;--lb:#E19AC4;--grid:#38404A;--acs:#1F3447;
--okb:#123A31;--okt:#7BE0C2;--nob:#3D2415;--not:#F6A878;--acb:#17324A;--act:#8CC6EC;--wnb:#3A2D10;--wnt:#F2C877;--lbb:#3A2332;--lbt:#EBB0D3;--crb:#43211A;--crt:#FFB4A0;--sig:#E6EAEF}
.wrap{width:100%;padding:12px 16px 40px;display:flex;flex-direction:column;gap:12px}
.card{background:var(--surf);border:1px solid var(--bd);border-top:3px solid var(--cc,var(--bd));border-radius:12px;padding:14px;min-width:0;display:flex;flex-direction:column;gap:10px}
.card.ok{--cc:var(--ok)}.card.no{--cc:var(--no)}.card.ac{--cc:var(--ac)}.card.wn{--cc:var(--wn)}.card.lb{--cc:var(--lb)}
.card.ok>.h2{color:var(--okt)}.card.no>.h2{color:var(--not)}.card.ac>.h2{color:var(--act)}.card.wn>.h2{color:var(--wnt)}.card.lb>.h2{color:var(--lbt)}
[hidden]{display:none!important}
h1{margin:0;font-size:20px;font-weight:600;letter-spacing:-.02em;overflow-wrap:anywhere}
.h2{font-size:15px;font-weight:600;margin:0}
.h3{font-size:13px;font-weight:600;margin:4px 0 0}
.sub{font-size:12px;color:var(--mu);margin:0}
p{margin:0}
a{color:var(--ac)}
a:focus-visible{outline:2px solid var(--ac);outline-offset:2px;border-radius:3px}
code,.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;overflow-wrap:anywhere}
.row{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}
.spread{display:flex;flex-wrap:wrap;gap:8px 12px;justify-content:space-between;align-items:center}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;padding:3px 10px;border-radius:999px;border:1px solid transparent;background:var(--acb);color:var(--act);white-space:nowrap}
.chip.ok{background:var(--okb);color:var(--okt)}.chip.no{background:var(--nob);color:var(--not)}.chip.i{background:var(--acb);color:var(--act)}
.chip.w{background:var(--wnb);color:var(--wnt)}.chip.lb{background:var(--lbb);color:var(--lbt)}.chip.c{background:var(--crb);color:var(--crt)}
.chip.mu{background:var(--bg);color:var(--mu);border-color:var(--bd)}
.dotc{width:8px;height:8px;border-radius:50%;background:currentColor}
.btn{font:inherit;font-size:13px;font-weight:500;color:var(--tx);background:var(--surf);border:1px solid var(--bd);border-radius:8px;min-height:36px;min-width:36px;padding:0 12px;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:6px;text-decoration:none}
.btn:hover{border-color:var(--ac);color:var(--ac)}
.btn:focus-visible,.th:focus-visible,.tab:focus-visible,summary:focus-visible,.seg button:focus-visible,.bk:focus-visible{outline:2px solid var(--ac);outline-offset:2px}
.sv{width:100%;height:auto;display:block}
.tx{fill:var(--mu);font-size:13px;font-family:inherit}
.txs{fill:var(--tx);font-size:13px;font-weight:600;font-family:inherit}
.axl{stroke:var(--mu);stroke-width:1;fill:none}
.gl{stroke:var(--grid);stroke-width:1}
.tbox{overflow:auto;border:1px solid var(--bd);border-radius:8px;max-height:520px}
table{border-collapse:collapse;width:100%;font-size:13px}
th{text-align:left;padding:0;border-bottom:1px solid var(--bd);white-space:nowrap;position:sticky;top:0;z-index:1}
th.plain{padding:5px 8px;font-size:12px;font-weight:600;color:var(--mu)}
.th{font:inherit;font-size:12px;font-weight:600;color:var(--mu);background:transparent;border:0;cursor:pointer;min-height:34px;padding:0 8px;display:inline-flex;align-items:center;gap:3px;width:100%}
.th:hover{color:var(--ac)}
td{padding:5px 8px;border-bottom:1px solid var(--bd);white-space:nowrap}
td.wr{white-space:normal;min-width:220px}
td.n,th.n .th{text-align:right;justify-content:flex-end}
tr:last-child td{border-bottom:0}
tbody tr:hover td{background:var(--bg)}
tr.sel td{background:var(--acs)}
.tbox th:first-child,.tbox td:first-child{position:sticky;left:0}
.tbox th:first-child{z-index:2}
.tbox td:first-child{z-index:1;background:var(--surf);box-shadow:inset -1px 0 0 var(--bd)}
tbody tr:hover td:first-child{background:var(--bg)}
table.kv{width:auto}
table.kv th{position:static;background:transparent;border-bottom:1px solid var(--bd);padding:5px 14px 5px 0;font-size:12px;font-weight:600;color:var(--mu);vertical-align:top;text-transform:uppercase;letter-spacing:.04em}
table.kv td{white-space:normal;overflow-wrap:anywhere}
/* table colours: a tinted header (tinted by channel kind where a column belongs to one channel: voltage blue,
   calcium vermillion, Okabe-Ito), zebra rows, light bands for the metric groups; greyed rows stay grey */
.om{--thb:color-mix(in srgb,var(--ac) 9%,var(--surf));--zb:rgba(31,38,48,.04);--chv:#0072B2;--chc:#D55E00}
.om.dark{--thb:color-mix(in srgb,var(--ac) 16%,var(--surf));--zb:rgba(230,234,239,.05)}
th{background:var(--thb)}
th.ch-voltage{background:color-mix(in srgb,var(--chv) 18%,var(--surf))}
th.ch-calcium{background:color-mix(in srgb,var(--chc) 18%,var(--surf))}
.om.dark th.ch-voltage{background:color-mix(in srgb,var(--chv) 34%,var(--surf))}
.om.dark th.ch-calcium{background:color-mix(in srgb,var(--chc) 30%,var(--surf))}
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
table tr.sel td{background:var(--acs)}
/* frozen columns (class fz, offsets set by the page script): they stay on the left while the table scrolls
   sideways, opaque so scrolled cells never show through */
.tbox .fz{position:sticky;z-index:1;background-color:var(--surf)}
.tbox th.fz{z-index:3;background-color:var(--thb)}
.tbox .fzl{box-shadow:inset -1px 0 0 var(--bd)}
.tbox tbody tr:hover .fz{background-color:var(--bg)}
.tbox tr.out .fz{background-color:color-mix(in srgb,var(--mu) 16%,var(--surf))}
.om.dark .tbox tr.out .fz{background-color:color-mix(in srgb,var(--mu) 28%,var(--surf))}
.tbox tr.sel .fz{background-color:var(--acs)}
.bm{display:inline-block;width:9px;height:9px;border-radius:50%;border:1.6px solid var(--c);margin-left:4px;vertical-align:-1px;box-sizing:border-box}
.bm.ok{background:var(--c)}.bm.ex{background:var(--surf)}
.gr{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:12px;align-items:start}
.cols2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px;align-items:start}
.vw{display:flex;flex-direction:column;gap:12px;min-width:0}
figure{margin:0}
img.fig{max-width:100%;height:auto;display:block;border-radius:8px;background:#fff}
/* header */
.hdr{background:color-mix(in srgb,var(--ac) 8%,var(--surf));border-top:4px solid var(--ac);border-bottom:2px solid var(--ac)}
.hdr-in{padding:8px 16px 2px;display:flex;flex-direction:column;gap:6px}
.hrow{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:4px 14px}
.hl1{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 14px;min-width:0}
.hl1 .sub{overflow-wrap:anywhere;min-width:0}
.hr1{display:flex;flex-wrap:wrap;align-items:center;gap:6px;justify-content:flex-end}
.hr1 .btn{min-height:30px;padding:0 10px;font-size:12px}
.ver{font-size:11px;letter-spacing:.06em;color:var(--mu);margin-right:4px}
.kvs{display:flex;flex-wrap:wrap;gap:2px 16px;align-items:baseline}
.kvs div{display:flex;flex-direction:row;gap:5px;align-items:baseline;line-height:1.2}
.kvs .l{font-size:11px;color:var(--mu);text-transform:uppercase;letter-spacing:.05em}
.kvs .v{font-size:14px;font-weight:600}
.hrow2{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:8px;padding-bottom:4px}
.ind{display:flex;flex-direction:column;background:var(--surf);border:1px solid var(--bd);border-left:4px solid var(--kc,var(--bd));border-radius:8px;padding:4px 12px;line-height:1.15;min-width:0}
.ind .l{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--mu);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ind .v{font-size:24px;font-weight:700;letter-spacing:-.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ind .v small{font-size:11px;font-weight:500;color:var(--mu);margin-left:4px;letter-spacing:0}
.ind.ok{background:var(--okb);--kc:var(--ok)}.ind.ok .v,.ind.ok .l{color:var(--okt)}
.ind.no{background:var(--nob);--kc:var(--no)}.ind.no .v,.ind.no .l{color:var(--not)}
.ind.ac{background:var(--acb);--kc:var(--ac)}.ind.ac .v,.ind.ac .l{color:var(--act)}
.ind.w{background:var(--wnb);--kc:var(--wn)}.ind.w .v,.ind.w .l{color:var(--wnt)}
.tabs{display:flex;flex-wrap:wrap;justify-content:flex-start;gap:4px;padding:0 12px 6px}
.tab{font:inherit;font-size:14px;font-weight:500;color:var(--mu);background:transparent;border:0;border-radius:999px;min-height:32px;padding:0 16px;cursor:pointer;white-space:nowrap}
.tab:hover{background:var(--acs);color:var(--ac)}
.tab[aria-selected=true]{background:var(--acs);color:var(--ac);font-weight:600}
main section[role=tabpanel]{display:flex;flex-direction:column;gap:12px}
.seg{display:inline-flex;flex-wrap:wrap;background:var(--bg);border:1px solid var(--bd);border-radius:8px;padding:2px;gap:2px}
.seg button{font:inherit;font-size:12px;font-weight:500;color:var(--mu);background:transparent;border:0;border-radius:6px;min-height:32px;padding:0 10px;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--surf);color:var(--ac);font-weight:600;box-shadow:0 1px 2px rgba(10,20,30,.15)}
/* warnings and steps */
.warns{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px}
.warns li{border-left:4px solid var(--wn);background:var(--wnb);color:var(--tx);padding:6px 10px;border-radius:6px}
.warns li.no{border-left-color:var(--no);background:var(--nob)}
.warns li.i{border-left-color:var(--ac);background:var(--acb)}
.warns li b{color:var(--wnt)}.warns li.no b{color:var(--not)}.warns li.i b{color:var(--act)}
ol.steps{margin:0;padding:0;list-style:none;counter-reset:st;display:flex;flex-direction:column;gap:12px}
ol.steps>li{counter-increment:st;display:grid;grid-template-columns:30px minmax(0,1fr);gap:4px 10px;align-items:start}
ol.steps>li::before{content:counter(st);display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:var(--acb);color:var(--act);font-weight:700;font-size:13px}
ol.steps>li>div{display:flex;flex-direction:column;gap:6px;min-width:0}
.leg{font-size:12px;color:var(--mu);gap:6px 16px}
.leg span{display:inline-flex;align-items:center;gap:5px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:middle}
.bk{cursor:pointer}
.nodata{color:var(--mu);font-style:italic;border:1px dashed var(--bd);border-radius:8px;padding:14px;text-align:center}
details.more{background:var(--surf);border:1px solid var(--bd);border-left:4px solid var(--wn);border-radius:12px;padding:6px 14px}
details.more>summary{cursor:pointer;font-size:15px;font-weight:600;min-height:30px;display:flex;align-items:center}
details.more>div{display:flex;flex-direction:column;gap:12px;padding:6px 0 10px}
.foot{text-align:center;margin-top:6px}
@media (max-width:800px){.cols2{grid-template-columns:minmax(0,1fr)}.gr{grid-template-columns:minmax(0,1fr)}h1{font-size:18px}.ind .v{font-size:20px}.wrap{padding:10px 10px 30px}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media print{.tabs,.hr1 .btn{display:none}section[role=tabpanel][hidden]{display:flex!important}}
"""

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
        '<div class="om" id="app">\n<header class="hdr"><div class="hdr-in"><div class="hrow">'
        f'<div class="hl1"><h1 title="{esc(name)}">{esc(name)}</h1>'
        + (f'<span class="sub">{subtitle}</span>' if subtitle else "")
        + (f'<div class="kvs" aria-label="Metadata">{meta_html}</div>' if meta_html else "")
        + f'</div><div class="hr1">{chips}<span class="ver">{esc(version)}</span>'
        '<button class="btn" id="theme" type="button" aria-pressed="false" aria-label="Switch between light and dark mode">Dark</button></div></div>'
        + (_indicator_rows(indicators) if indicators else "")
        + f"</div>{nav}</header>\n<main class=\"wrap\">{''.join(sections)}"
        + (f'<p class="sub foot">{foot}</p>' if foot else "")
        + f"</main>\n</div>\n{data_block}\n<script>\n(function(){{\"use strict\";\n{JS_COMMON}\n{script}\napplyTheme();\n}})();\n</script>\n</body>\n</html>\n"
    )
