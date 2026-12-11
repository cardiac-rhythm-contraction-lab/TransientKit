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

Region analyses (optional, as in single-video mode: ``layers=``, ``hotspots=``)
run on every recording. Hotspots are defined once per *preparation* (D-053):
a ``.lif`` file is one preparation (its video series, in file order); any
other recording (acquisition folder, flat export, ``.tif``, ``.npy``) is its
own preparation. The reference series of a ``.lif`` is its first video series
of the batch with the widest view (D-055, ``default_reference``) unless
``references.csv`` in the batch folder (columns ``file``,
``reference_series``) or the ``references`` argument (the settings window)
names another one. The reference is analysed first; the other series of the
preparation get its H1 and H2 moved by the translation that best overlaps the
organoid outlines (``regions.hotspots.outline_shift``); a series at another
zoom or frame size gets none. When the reference cannot give hotspots, the
other series say why (``reason`` in ``hotspots/regions.json``) and none are
searched on them. The reference used and how it was chosen are written in each
``hotspots/regions.json`` (``reference_choice``) and in ``batch.csv``.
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
from .video import (MEASURED, RoiCancelled, RoiChooser, VideoResult, amplitude_rule_notes, analyze_video,
                    attention_items, region_options)

REFERENCES_FILE = "references.csv"
REFERENCE_SOURCES = ("default", "file", "window")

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
    hotspots: dict | None = None     # with the hotspots option: the reference choice, its role, what was found
    um_per_px: float | None = None   # .lif series: pixel size and frame shape (height, width) from the file's listing
    frame_shape: tuple[int, int] | None = None

    @property
    def preparation(self) -> str:
        """The preparation of the recording: its ``.lif`` file (name), else the recording itself (D-053)."""

        return self.path.name if self.series is not None else self.label


@dataclass
class ReferenceChoice:
    """The reference series of one preparation. ``item``: the reference recording (``None`` when the chosen series
    is not in the batch, ``problem`` says why); ``source``: ``default`` | ``file`` | ``window``."""

    preparation: str
    series: str
    source: str
    item: "BatchItem | None"
    problem: str = ""

    def record(self, role: str) -> dict[str, object]:
        """``reference_choice`` of ``regions.json``."""

        return {"preparation": self.preparation, "reference_series": self.series, "source": self.source,
                "role": role}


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
                                       error="" if usable else "not a video (no time axis or 3 frames or fewer)",
                                       um_per_px=row.get("um_per_px") or None,
                                       frame_shape=(int(row["height"]), int(row["width"]))
                                       if row.get("height") and row.get("width") else None))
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


def read_references(folder: Path | str) -> dict[str, str]:
    """``{file: reference_series}`` of ``references.csv`` in ``folder`` (empty when there is no such file)."""

    path = Path(folder) / REFERENCES_FILE
    if not path.is_file():
        return {}
    table = pd.read_csv(path, dtype=str, keep_default_na=False, sep=None, engine="python")
    columns = {str(c).strip().casefold(): c for c in table.columns}
    if not {"file", "reference_series"} <= set(columns):
        raise ValueError(f"{path}: the columns must be file and reference_series "
                         f"(found: {', '.join(map(str, table.columns))})")
    out: dict[str, str] = {}
    for line, row in enumerate(table.to_dict("records"), start=2):
        name, series = str(row[columns["file"]]).strip(), str(row[columns["reference_series"]]).strip()
        if not name and not series:
            continue
        if not name or not series:
            raise ValueError(f"{path}, line {line}: give both the file and its reference_series")
        if name.casefold() in {k.casefold() for k in out}:
            raise ValueError(f"{path}, line {line}: {name} is listed twice")
        out[name] = series
    return out


def reference_choices(items: Sequence[BatchItem], *, file_choices: Mapping[str, str] | None = None,
                      window_choices: Mapping[str, str] | None = None) -> dict[str, ReferenceChoice]:
    """The reference series of every ``.lif`` preparation of ``items`` (keyed by file name; D-053).

    Default (D-055, ``default_reference``): the first video series of the file among ``items`` (file order) with
    the widest view (the largest pixel size) and, among those, the most common frame shape. ``file_choices``
    (``references.csv``)
    and then ``window_choices`` (the settings window) name another one by file (name or stem) and series name;
    a name that is not a ``.lif`` file of the batch, or a series that is not one of its video series, is an error
    (raised before anything is analysed). Recordings that are not ``.lif`` series are their own reference and are
    not listed here."""

    lifs: dict[str, list[BatchItem]] = {}
    for item in items:
        if item.series is not None:
            lifs.setdefault(item.preparation, []).append(item)
    chosen: dict[str, tuple[BatchItem, str]] = {}
    for given, source, where in ((file_choices, "file", REFERENCES_FILE), (window_choices, "window", "window")):
        for name, series in (given or {}).items():
            key = str(name).strip().casefold()
            preparation = next((p for p in lifs if key in (p.casefold(), Path(p).stem.casefold())), None)
            if preparation is None:
                raise ValueError(f"{where}: {name} is not a .lif file of this batch (only a .lif file has several "
                                 "series; any other recording is its own reference)")
            wanted = str(series).strip().casefold()
            match = [i for i in lifs[preparation] if str(i.series).casefold() == wanted or i.label.casefold() == wanted]
            if not match:
                raise ValueError(f"{where}: {preparation} has no series {series} in this batch "
                                 f"({', '.join(str(i.series) for i in lifs[preparation])})")
            if match[0].status == "skipped" and match[0].error.startswith("not a video"):
                raise ValueError(f"{where}: {preparation} {match[0].series} is not a video series")
            chosen[preparation] = (match[0], source)
    out: dict[str, ReferenceChoice] = {}
    for preparation, series_items in lifs.items():
        if preparation in chosen:
            item, source = chosen[preparation]
            problem = "" if item.status == "pending" else (
                f"the reference series {item.series} is not analysed in this batch ({item.status}"
                + (f": {item.error}" if item.error else "") + ")")
            out[preparation] = ReferenceChoice(preparation, str(item.series), source, None if problem else item,
                                               problem)
            continue
        first = default_reference(series_items)
        if first is not None:
            out[preparation] = ReferenceChoice(preparation, str(first.series), "default", first)
    return out


def default_reference(series_items: Sequence[BatchItem]) -> BatchItem | None:
    """The default reference of a ``.lif`` (D-055): among its pending video series, those of the largest pixel size
    (the widest view; within 1 %), then among them those of the most common frame shape, the first in file order.
    Series without a known pixel size or frame shape do not narrow the choice."""

    pending = [i for i in series_items if i.status == "pending"]
    if not pending:
        return None
    sizes = [float(i.um_per_px) for i in pending if i.um_per_px]
    if sizes:
        widest = max(sizes)
        pending = [i for i in pending if not i.um_per_px or float(i.um_per_px) >= widest * 0.99]
    shapes = [i.frame_shape for i in pending if i.frame_shape]
    if shapes:
        common = max(dict.fromkeys(shapes), key=shapes.count)
        pending = [i for i in pending if not i.frame_shape or i.frame_shape == common]
    return pending[0]


def _empty_reference(shape: tuple[int, int], series: str, why: str, binning: int):
    """A reference with no hotspot (``why`` in ``regions.json``): nothing is moved and nothing is searched."""

    import numpy as np

    from .regions.hotspots import HotspotReference

    return HotspotReference(np.zeros(shape, np.int16), np.zeros((0, 0)), series, None, binning, {"reason": why})


def _processing_order(todo: list[BatchItem], references: Mapping[str, ReferenceChoice]) -> list[BatchItem]:
    """``todo`` in file order, except that the reference series of a preparation comes before its other series."""

    order: list[BatchItem] = []
    seen: set[int] = set()
    pending = {id(item) for item in todo}
    for item in todo:
        choice = references.get(item.preparation) if item.series is not None else None
        ref = choice.item if choice is not None else None
        if ref is not None and id(ref) in pending and id(ref) not in seen:
            order.append(ref)
            seen.add(id(ref))
        if id(item) not in seen:
            order.append(item)
            seen.add(id(item))
    return order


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
    layers: str | None = "off",
    n_layers: int = 5,
    edge_exclusion_um: float = 10.0,
    direction: str = "long_axis",
    angle_deg: float | None = None,
    hotspots: bool = False,
    references: Mapping[str, str] | None = None,
) -> BatchResult:
    """Analyse every recording of ``folder`` with the same settings (see the module docstring).

    ``channels`` maps channel names to roles, as in ``analyze_video`` (see ``roles_for`` for recordings
    whose channel names differ). ``roi``: ``"auto"`` by default (a saved ROI, else the automatic proposal);
    with ``roi_chooser`` each ROI is shown for review, and cancelling it skips that recording.
    ``recordings`` (from ``find_recordings``) restricts the batch. Results go to a new
    ``<folder>_batch_<timestamp>`` folder inside ``results_in`` (default: ``folder``) unless ``out_dir`` is
    given; ``rois/`` is beside that folder.

    Region options (``layers``, ``n_layers``, ``edge_exclusion_um``, ``direction``, ``angle_deg``, ``hotspots``) are
    those of ``analyze_video``, applied to every recording. With ``hotspots``, ``references`` (``{.lif file name:
    series name}``, from the settings window) chooses the reference series of a preparation over
    ``references.csv`` and the default (see the module docstring); nothing is written into ``folder``.
    """

    say = progress or (lambda message: None)
    folder = Path(folder)
    items = list(recordings) if recordings is not None else find_recordings(folder)
    regions = region_options(layers, n_layers=n_layers, edge_exclusion_um=edge_exclusion_um, direction=direction,
                             angle_deg=angle_deg, hotspots=hotspots)
    region_kwargs = {} if not regions.any else {
        "layers": regions.layers, "n_layers": regions.n_layers, "edge_exclusion_um": regions.edge_exclusion_um,
        "direction": regions.direction, "angle_deg": regions.angle_deg, "hotspots": regions.hotspots}
    choices = reference_choices(items, file_choices=read_references(folder), window_choices=references) \
        if regions.hotspots else {}
    if out_dir is None:
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = _free(Path(results_in or folder) / f"{folder.name}_batch_{stamp}")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; results are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    roi_dir = out.parent / "rois"
    todo = [item for item in items if item.status == "pending"]
    if regions.hotspots:
        todo = _processing_order(todo, choices)
    moved_from: dict[str, object] = {}   # preparation -> HotspotReference, or why its reference gives none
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
                measured = [n for n, role in roles.items() if role in MEASURED]
                first = next((n for n in measured if roles[n] == "voltage"), measured[0] if measured else None)
                shape = tuple(recording.channels[first].frame_shape) if first is not None else None
            if not any(role in MEASURED for role in roles.values()):
                raise ValueError(f"none of its channels ({', '.join(names)}) is set as voltage or calcium")
            extra = dict(region_kwargs)
            if regions.hotspots:
                extra.update(_hotspot_arguments(item, choices, moved_from, shape, binning))
            result = analyze_video(item.path, series=item.series, channels=roles, roi=roi, pulses=pulses,
                                   window_ms=window_ms, config=config, out_dir=out / name, roi_dir=roi_dir,
                                   dt_ms=dt_ms, um_per_px=um_per_px, binning=binning, roi_chooser=roi_chooser,
                                   **extra)
        except RoiCancelled:
            item.status, item.error = "skipped", "ROI window cancelled"
        except Exception as error:  # the batch goes on; the index lists the error
            item.status, item.error = "failed", f"{type(error).__name__}: {error}"
        else:
            item.result, item.notes = result, attention_items(result)
            item.info = amplitude_rule_notes(result)
            item.status = "attention" if item.notes else "done"
        if regions.hotspots:
            _after_hotspots(item, choices, moved_from)
        say(f"    {item.status}" + (f": {item.error}" if item.error else ""))
    table = write_table(out / "batch.csv", items, out, regions=regions)
    index = write_index(out / "index.html", folder, items, out, channels=channels, pulses=pulses,
                        window_ms=window_ms, binning=binning, reviewed=roi_chooser is not None, regions=regions)
    return BatchResult(out_dir=out, index=index, table=table, items=items)


def _choice_of(item: BatchItem, choices: Mapping[str, ReferenceChoice]) -> ReferenceChoice:
    if item.series is not None and item.preparation in choices:
        return choices[item.preparation]
    return ReferenceChoice(item.preparation, item.series or item.label, "default", item)


def _hotspot_arguments(item: BatchItem, choices: Mapping[str, ReferenceChoice], moved_from: Mapping[str, object],
                       shape: tuple[int, int] | None, binning: int) -> dict[str, object]:
    """``hotspot_reference`` and ``hotspot_choice`` of ``analyze_video`` for ``item``."""

    choice = _choice_of(item, choices)
    role = "reference" if choice.item is item else "moved"
    item.hotspots = choice.record(role)
    if role == "reference":
        return {"hotspot_choice": dict(item.hotspots)}
    reference = moved_from.get(choice.preparation)
    if reference is None:
        reference = choice.problem or f"the reference series {choice.series} was not analysed"
    if isinstance(reference, str):
        if shape is None:
            raise ValueError(reference)
        reference = _empty_reference(shape, choice.series, reference, binning)
    return {"hotspot_reference": reference, "hotspot_choice": dict(item.hotspots)}


def _after_hotspots(item: BatchItem, choices: Mapping[str, ReferenceChoice], moved_from: dict[str, object]) -> None:
    """Keep the reference's hotspots for the other series of its preparation; note what was found."""

    choice = _choice_of(item, choices)
    if item.hotspots is None:
        item.hotspots = choice.record("reference" if choice.item is item else "moved")
    hot = getattr(item.result, "hotspots", None) if item.result is not None else None
    if hot is not None:
        info = hot.info
        item.hotspots.update(found=", ".join(r["label"] for r in info.get("regions") or []),
                             reason=info.get("reason") or "",
                             shift_px=(info.get("reference") or {}).get("shift_px"))
    failed = None
    if hot is None:
        failed = (getattr(item.result, "region_errors", None) or {}).get("hotspots")
        item.hotspots.update(found="", reason=failed or item.error or f"not analysed ({item.status})", shift_px=None)
    if choice.item is item and item.series is not None:
        if hot is not None:
            moved_from[choice.preparation] = hot.as_reference(series=str(item.series))
        else:
            moved_from[choice.preparation] = (f"the reference series {item.series} could not be analysed: "
                                              f"{failed or item.error or item.status}")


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


REGION_TABS = (("layers", "lay", "Layers"), ("hotspots", "hot", "Hotspots"))
CHOICE_TEXT = {"default": "widest first series (default)", "file": "references.csv", "window": "settings window"}


def _region_columns(item: BatchItem, regions, out: Path) -> dict[str, object]:
    """The region columns of ``batch.csv`` (only when a region option is on)."""

    folders = item.result.regions if item.result is not None else {}
    row: dict[str, object] = {
        "regions": "; ".join(f"{Path(folders[name]).relative_to(out).as_posix()}"
                             for name, _, _ in REGION_TABS if name in folders)}
    if regions.hotspots:
        h = item.hotspots or {}
        shift = h.get("shift_px")
        row.update({"preparation": h.get("preparation", ""), "hotspot_reference": h.get("reference_series", ""),
                    "reference_source": h.get("source", ""), "hotspot_role": h.get("role", ""),
                    "hotspots_found": h.get("found", ""),
                    "hotspot_shift_px": "" if shift is None else f"{shift[0]} {shift[1]}",
                    "hotspot_reason": h.get("reason", "")})
    return row


def write_table(path: Path, items: Sequence[BatchItem], out: Path, *, regions=None) -> Path:
    """``batch.csv``. With a region option on (``regions``: ``video.RegionOptions``) it also has ``regions`` (the
    region folders) and, with hotspots, the preparation, its reference series, how it was chosen (``default``,
    ``file`` = references.csv, ``window``), the role of the row (``reference`` or ``moved``), the hotspots found,
    the shift (dy dx, px) and the reason when fewer than two."""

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
        if regions is not None and regions.any:
            rows[-1].update(_region_columns(item, regions, out))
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


def _regions_text(regions) -> str:
    parts = []
    if regions.layers == "concentric":
        parts.append(f"{regions.n_layers} concentric layers (outer {regions.edge_exclusion_um:g} µm left out)")
    elif regions.layers == "parallel":
        how = "along the long axis of the ROI" if regions.direction == "long_axis" else f"at {regions.angle_deg:g}°"
        parts.append(f"{regions.n_layers} parallel bands {how}")
    if regions.hotspots:
        parts.append("hotspots H1, H2 defined on the reference series of each preparation (a .lif file; by default "
                     "its first series with the widest view) and moved onto its other series by their outlines")
    return "; ".join(parts)


def _regions_cell(item: BatchItem, out: Path, esc) -> tuple[str, str]:
    """The Regions cell of the index: links to the region tabs and where the hotspots come from."""

    if item.result is None:
        return "–", ""
    link = item.result.report.relative_to(out).as_posix()
    parts = [f'<a href="{esc(link)}#{tab}">{label}</a>' for name, tab, label in REGION_TABS
             if name in item.result.regions]
    text = " ".join(label for name, _, label in REGION_TABS if name in item.result.regions)
    h = item.hotspots
    if h:
        found = h.get("found") or "none"
        if h.get("role") == "reference":
            how = (f"reference of {h.get('preparation')} ({CHOICE_TEXT.get(h.get('source'), h.get('source'))})"
                   if item.series is not None else "own hotspots")
        else:
            how = f"from {h.get('reference_series')}"
            if h.get("shift_px") is not None:
                how += f", moved {h['shift_px'][0]}, {h['shift_px'][1]} px"
        note = f"{found}: {how}" + (f". {h['reason']}" if h.get("reason") else "")
        parts.append(f'<span class="sub">{esc(note)}</span>')
        text += " " + note
    return "<br>".join(parts) or "–", text


FILTER_SCRIPT = r"""
var q=$("rec-filter");if(q){q.addEventListener("input",function(){var v=q.value.toLowerCase(),n=0,rows=document.querySelectorAll("#rec-table tbody tr");
 rows.forEach(function(r){var on=!v||r.textContent.toLowerCase().indexOf(v)>=0;r.hidden=!on;if(on)n++});$("rec-count").textContent=n+" of "+rows.length+" shown"})}
"""


def write_index(path: Path, folder: Path, items: Sequence[BatchItem], out: Path, *, channels: Mapping[str, str],
                pulses="auto", window_ms=None, binning: int = 1, reviewed: bool = False, regions=None) -> Path:
    """The batch index page: one row per recording, linked to its page (same look as the study report). With a
    region option on (``regions``), a Regions column links each recording to its Layers and Hotspots tabs and says
    which reference series the hotspots come from."""

    from . import __version__
    from .page_style import chip, esc, fmt, indicator, kv_table, page, sortable_table

    columns = [("recording", "Recording"), ("roi", "ROI"), ("status", "Status"), ("beats", "Beats"),
               ("hz", "Hz"), ("rhythm", "Rhythm"), ("notes", "Needs attention / error")]
    with_regions = regions is not None and regions.any
    if with_regions:
        columns.insert(6, ("regions", "Regions"))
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
        cells = [(name, item.label), (roi_html, values.get("roi", "")),
                 (chip(text, cls), f"{list(STATUS_CHIPS).index(item.status) if item.status in STATUS_CHIPS else 9}"),
                 (esc(values.get("beats", "–") or "–"), values.get("beats", "")),
                 (fmt(hz, 2) if hz else "–", hz), (esc(values.get("rhythm", "–") or "–"), values.get("rhythm", "")),
                 (notes_html, " ".join(notes + item.info))]
        if with_regions:
            cells.insert(6, _regions_cell(item, out, esc))
        rows.append(cells)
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
                          "automatic (a saved ROI is reused; otherwise the automatic proposal)")]
                        + ([("Regions", esc(_regions_text(regions)))] if with_regions else []), "Settings")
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
