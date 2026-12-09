"""Batch mode: every recording of a folder analysed with the same settings.

``analyze_batch(folder, channels=...)`` finds the recordings of a folder
(``find_recordings``: BV Workbench acquisition folders, BV flat exports, every
video series of each ``.lif`` file, multipage ``.tif`` and ``.npy`` stacks),
analyses each one with ``analyze_video`` and the same settings, and writes,
in a new ``<folder>_batch_<timestamp>`` folder:

* one results folder per recording (its ``report.html`` is the recording page
  of single-video mode);
* ``index.html``: one row per recording with a ROI thumbnail, its status and
  what needs attention, each linked to its page (no statistics);
* ``batch.csv``: the same rows as a table.

A recording that fails is listed with its error and the batch goes on. ROIs
are saved in ``rois/`` beside the batch folder (where single-video mode looks
for them too) and reused on the next run; a ROI saved in ``rois/`` beside a
recording is reused too (only read).
"""

from __future__ import annotations

import base64
import datetime as _dt
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import pandas as pd

from .readers import list_lif_series, open_recording, recording_kind
from .readers.bv import ChannelMetadataError, flat_stem
from .video import MEASURED, RoiCancelled, RoiChooser, VideoResult, amplitude_rule_notes, analyze_video, attention_items

STATUS_CHIPS = {"done": ("ok", "done"), "attention": ("w", "check"), "failed": ("no", "failed"),
                "skipped": ("mu", "skipped"), "pending": ("mu", "not run")}


@dataclass
class BatchItem:
    """One recording of a batch: where it is, and what happened to it."""

    label: str
    path: Path
    series: str | None = None
    status: str = "pending"          # pending | done | attention | failed | skipped
    error: str = ""
    notes: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)   # informational only: never changes the status
    result: VideoResult | None = field(default=None, repr=False)


@dataclass
class BatchResult:
    out_dir: Path
    index: Path
    table: Path
    items: list[BatchItem]

    def count(self, status: str) -> int:
        return sum(item.status == status for item in self.items)


def _skipped_folder(path: Path) -> bool:
    name = path.name.casefold()
    return name in {"rois", "cache"} or "_results_" in name or "_batch_" in name or name.startswith("results_")


def find_recordings(folder: Path | str) -> list[BatchItem]:
    """The recordings directly inside ``folder`` (a ``.lif`` file gives one item per series).

    ``.lif`` series that are not videos (no time axis, 3 frames or fewer) are listed as ``skipped``.
    Results folders (``*_results_*``, ``*_batch_*``, ``results_*``) and ``rois/`` are ignored.
    """

    folder = Path(folder)
    items: list[BatchItem] = []
    flat_seen: set[str] = set()
    for entry in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
        if entry.is_dir():
            if not _skipped_folder(entry) and recording_kind(entry) == "bv_folder":
                items.append(BatchItem(entry.name, entry))
            continue
        kind = recording_kind(entry)
        if kind == "bv_video":
            try:
                stem, _ = flat_stem(entry)
            except ChannelMetadataError:
                continue  # a file of an acquisition folder; the folder itself is the recording
            if stem.casefold() not in flat_seen:
                flat_seen.add(stem.casefold())
                items.append(BatchItem(stem, entry))
        elif kind == "lif":
            try:
                series = list_lif_series(entry)
            except Exception as error:  # listed, never hidden
                items.append(BatchItem(entry.stem, entry, status="failed", error=f"{type(error).__name__}: {error}"))
                continue
            for row in series:
                usable = bool(row.get("frame_rate_hz")) and int(row.get("n_frames") or 0) > 3
                items.append(BatchItem(f"{entry.stem}_{row['name']}", entry, series=str(row["name"]),
                                       status="pending" if usable else "skipped",
                                       error="" if usable else "not a video (no time axis or 3 frames or fewer)"))
        elif kind in {"tiff", "npy"}:
            items.append(BatchItem(entry.stem, entry))
    return items


def roles_for(names: Sequence[str], channels: Mapping[str, str]) -> dict[str, str]:
    """The roles of ``channels`` that apply to a recording with channels ``names``.

    Roles are matched by channel name. A one-channel recording whose channel name is not in ``channels``
    (``.npy``/``.tif`` channels are named after the file) gets the one measured role, when there is one.
    """

    roles = {name: role for name, role in channels.items() if name in names}
    if not any(role in MEASURED for role in roles.values()) and len(names) == 1:
        measured = [role for role in channels.values() if role in MEASURED]
        if len(measured) == 1:
            roles = {names[0]: measured[0]}
    return roles


def _free(path: Path) -> Path:
    candidate, n = path, 2
    while candidate.exists():
        candidate, n = path.with_name(f"{path.name}_{n}"), n + 1
    return candidate


def _safe(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text).strip("._") or "recording"


def analyze_batch(
    folder: Path | str,
    *,
    channels: Mapping[str, str],
    recordings: Sequence[BatchItem] | None = None,
    out_dir: Path | str | None = None,
    results_in: Path | str | None = None,
    roi: str = "auto",
    roi_chooser: RoiChooser | None = None,
    pulses="auto",
    window_ms: Sequence[float | None] | None = None,
    config: Mapping | str | Path | None = None,
    dt_ms: float | None = None,
    um_per_px: float | None = None,
    binning: int = 1,
    progress: Callable[[str], None] | None = None,
) -> BatchResult:
    """Analyse every recording of ``folder`` with the same settings (see the module docstring).

    ``channels`` maps channel names to roles, as in ``analyze_video`` (see ``roles_for`` for recordings
    whose channel names differ). ``roi``: ``"auto"`` by default (a saved ROI, else the automatic proposal);
    with ``roi_chooser`` each ROI is shown for review, and cancelling it skips that recording.
    ``recordings`` (from ``find_recordings``) restricts the batch. Results go to a new
    ``<folder>_batch_<timestamp>`` folder inside ``results_in`` (default: ``folder``) unless ``out_dir`` is
    given; ``rois/`` is beside that folder.
    """

    say = progress or (lambda message: None)
    folder = Path(folder)
    items = list(recordings) if recordings is not None else find_recordings(folder)
    if out_dir is None:
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = _free(Path(results_in or folder) / f"{folder.name}_batch_{stamp}")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; results are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    roi_dir = out.parent / "rois"
    todo = [item for item in items if item.status == "pending"]
    used: set[str] = set()
    for number, item in enumerate(todo, 1):
        say(f"[{number}/{len(todo)}] {item.label} ...")
        name = _safe(item.label)
        while name.casefold() in used:
            name += "_"
        used.add(name.casefold())
        try:
            with open_recording(item.path, series=item.series, dt_ms=dt_ms if dt_ms else 1.0) as recording:
                names = list(recording.channels)
            roles = roles_for(names, channels)
            if not any(role in MEASURED for role in roles.values()):
                raise ValueError(f"none of its channels ({', '.join(names)}) is set as voltage or calcium")
            result = analyze_video(item.path, series=item.series, channels=roles, roi=roi, pulses=pulses,
                                   window_ms=window_ms, config=config, out_dir=out / name, roi_dir=roi_dir,
                                   dt_ms=dt_ms, um_per_px=um_per_px, binning=binning, roi_chooser=roi_chooser)
        except RoiCancelled:
            item.status, item.error = "skipped", "ROI window cancelled"
        except Exception as error:  # the batch goes on; the index lists the error
            item.status, item.error = "failed", f"{type(error).__name__}: {error}"
        else:
            item.result, item.notes = result, attention_items(result)
            item.info = amplitude_rule_notes(result)
            item.status = "attention" if item.notes else "done"
        say(f"    {item.status}" + (f": {item.error}" if item.error else ""))
    table = write_table(out / "batch.csv", items, out)
    index = write_index(out / "index.html", folder, items, out, channels=channels, pulses=pulses,
                        window_ms=window_ms, binning=binning, reviewed=roi_chooser is not None)
    return BatchResult(out_dir=out, index=index, table=table, items=items)


def _channel_values(item: BatchItem) -> dict[str, object]:
    if item.result is None:
        return {}
    first = next(iter(item.result.channels.values()))
    s = first.summary
    return {
        "frequency_hz": s["pulses"]["pacing_frequency_hz"],
        "beats": "; ".join(f"{o.name}: {o.summary['counts']['events']}" for o in item.result.channels.values()),
        "rhythm": "; ".join(f"{o.name}: {o.summary['rhythm_class']}" for o in item.result.channels.values()),
        "roi": f"{s['roi'].get('method') or s['roi'].get('type')} ({s['roi'].get('pixel_count')} px)",
    }


def write_table(path: Path, items: Sequence[BatchItem], out: Path) -> Path:
    rows = []
    for item in items:
        values = _channel_values(item)
        rows.append({
            "recording": item.label, "file": str(item.path), "series": item.series or "", "status": item.status,
            "error": item.error, "attention": " | ".join(item.notes),
            "info": " | ".join(item.info),
            "frequency_hz": values.get("frequency_hz"), "beats": values.get("beats", ""),
            "rhythm": values.get("rhythm", ""), "roi": values.get("roi", ""),
            "report": item.result.report.relative_to(out).as_posix() if item.result is not None else "",
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def roi_thumbnail(path: Path, width: int = 160) -> str | None:
    """A small PNG of ``roi.png`` as a ``data:`` URI (``None`` when missing)."""

    if not Path(path).is_file():
        return None
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((width, width * 4))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


FILTER_SCRIPT = r"""
var q=$("rec-filter");if(q){q.addEventListener("input",function(){var v=q.value.toLowerCase(),n=0,rows=document.querySelectorAll("#rec-table tbody tr");
 rows.forEach(function(r){var on=!v||r.textContent.toLowerCase().indexOf(v)>=0;r.hidden=!on;if(on)n++});$("rec-count").textContent=n+" of "+rows.length+" shown"})}
"""


def write_index(path: Path, folder: Path, items: Sequence[BatchItem], out: Path, *, channels: Mapping[str, str],
                pulses="auto", window_ms=None, binning: int = 1, reviewed: bool = False) -> Path:
    """The batch index page: one row per recording, linked to its page (same look as the study report)."""

    from . import __version__
    from .page_style import chip, esc, fmt, indicator, kv_table, page, sortable_table

    columns = [("recording", "Recording"), ("roi", "ROI"), ("status", "Status"), ("beats", "Beats"),
               ("hz", "Hz"), ("rhythm", "Rhythm"), ("notes", "Needs attention / error")]
    rows, attrs = [], []
    for item in items:
        values = _channel_values(item)
        attrs.append({"class": "out"} if item.status in ("failed", "skipped") else {})
        cls, text = STATUS_CHIPS.get(item.status, ("mu", item.status))
        if item.result is not None:
            link = item.result.report.relative_to(out).as_posix()
            name = f'<a href="{esc(link)}">{esc(item.label)}</a>'
            thumb = roi_thumbnail(item.result.out_dir / "roi.png")
            roi_html = (f'<img src="{thumb}" alt="ROI of {esc(item.label)}" style="width:120px;height:auto;'
                        f'display:block" title="{esc(values.get("roi", ""))}">' if thumb else "–")
        else:
            name, roi_html = esc(item.label), "–"
        notes = item.notes if item.notes else ([item.error] if item.error else [])
        notes_html = "<br>".join(esc(n) for n in notes) if notes else "–"
        if item.info:
            notes_html = ("" if not notes else notes_html + "<br>") + "<span class=\"sub\">" +                 "<br>".join(esc(n) for n in item.info) + "</span>"
        hz = values.get("frequency_hz")
        rows.append([(name, item.label), (roi_html, values.get("roi", "")),
                     (chip(text, cls), f"{list(STATUS_CHIPS).index(item.status) if item.status in STATUS_CHIPS else 9}"),
                     (esc(values.get("beats", "–") or "–"), values.get("beats", "")),
                     (fmt(hz, 2) if hz else "–", hz), (esc(values.get("rhythm", "–") or "–"), values.get("rhythm", "")),
                     (notes_html, " ".join(notes + item.info))])
    table = sortable_table(columns, rows, "Recordings", numeric=["hz"], wrap=["notes"], max_height=900,
                           row_attrs=attrs)
    counts = {status: sum(item.status == status for item in items) for status in STATUS_CHIPS}
    role_text = ", ".join(f"{name}: {role}" for name, role in channels.items())
    pulse_text = {"auto": "from each recording (when it has them)", None: "none (unpaced)"}.get(
        pulses if isinstance(pulses, str) or pulses is None else "", str(pulses))
    window_text = "whole recording" if window_ms is None else \
        f"{fmt(window_ms[0], 0) if window_ms[0] is not None else 'start'} – " \
        f"{fmt(window_ms[1], 0) if window_ms[1] is not None else 'end'} ms"
    settings = kv_table([("Folder", esc(folder)), ("Channels", esc(role_text)), ("Stimulus pulses", esc(pulse_text)),
                         ("Analysis window", esc(window_text)), ("Binning", "2×2" if binning == 2 else "none"),
                         ("ROI", "reviewed for each recording" if reviewed else
                          "automatic (a saved ROI is reused; otherwise the automatic proposal)")], "Settings")
    panel = (
        '<div class="card ac"><div class="spread"><p class="h2">Recordings</p><div class="row">'
        '<label class="sub" for="rec-filter">Filter</label><input id="rec-filter" type="search" class="btn" '
        'style="cursor:text;min-width:220px" placeholder="name, status…"><span class="sub" id="rec-count"></span>'
        '</div></div>'
        f'<div id="rec-table">{table}</div>'
        '<p class="sub">One page per analysed recording (click its name). Status: <b>done</b> = nothing to check (small beats left out by the amplitude rule are noted, not flagged); '
        '<b>check</b> = the analysis finished but some points need your attention (listed); <b>failed</b> = the '
        'recording could not be analysed (error listed); <b>skipped</b> = not a video, or its ROI window was '
        'cancelled. Batch mode computes no statistics.</p></div>'
        f'<div class="card"><p class="h2">Settings used for every recording</p>{settings}</div>')
    indicators = "".join([
        indicator("Recordings", str(len(items))), indicator("Done", str(counts["done"]), cls="ok"),
        indicator("To check", str(counts["attention"]), cls="w"),
        indicator("Failed", str(counts["failed"]), cls="no" if counts["failed"] else ""),
        indicator("Skipped", str(counts["skipped"]))])
    html = page(title=f"{folder.name} — batch", name=folder.name, subtitle="Batch: one page per recording",
                meta=[("Created", esc(_dt.datetime.now().strftime("%Y-%m-%d %H:%M"))), ("Results", esc(out))],
                version=f"TransientKit {__version__}", indicators=indicators, panels=[panel], script=FILTER_SCRIPT)
    Path(path).write_text(html, encoding="utf-8")
    return Path(path)
