"""The ``layers/`` folder of a recording: the ROI cut into layers, each measured on the beats of the whole ROI.

``analyze_layers`` is the entry point of the single-video path: it takes the measured channels of the recording
(``video.ChannelOutput``: the extracted ROI trace with its background, the ``TraceResult``, the summary) and their
ROI, cuts the layers (``regions.geometry`` on the measured image, see ``measure.layer_labels``), builds and measures
every layer trace (``regions.measure``) and writes::

    layers/
      layers.png     the ROI with the layers coloured (viridis, L1 dark) on the reference image, labels on the map
      traces.png     the trace of every layer stacked on one time axis, same colours (whole ROI in black on top)
      labels.npy     int16 image, the frame shape of the ROI: 0 = no layer, k = layer Lk
      trace.csv      frame, time_ms, then <channel>__<region> (the measured trace), whole first, per channel
      beats.csv      region, then the columns of the main beats.csv, then F0, amplitude_counts and dF_F0_pct; whole (the main rows)
                     then L1 ... Ln
      summary.csv    region, area_um2, n_px, then the columns of the main summary.csv, then dF_F0_pct_median and
                     dF_F0_pct_n; one row per region and channel, whole first
      regions.json   analysis, geometry, number of layers, edge exclusion, direction, angle used, the regions,
                     pixel size, binning, beat rule, notes, version

Nothing of the main results folder is changed.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .. import __version__
from .. import video_tables as T
from ..roi import Roi, bin_mask
from .measure import (LayerMap, beat_f0, df_f0_median, empty_f0, layer_labels, match_whole_beats, measure_region,
                      metric_medians, reference_times_ms, region_signals)

FOLDER = "layers"
FILES = {
    "layers.png": "the ROI with the layers coloured (viridis, L1 dark) on the reference image, labels on the map",
    "traces.png": "the trace of every layer stacked on one time axis, same colours, the whole ROI in black on top",
    "labels.npy": "int16 image, the frame shape of the ROI: 0 = no layer, k = layer Lk",
    "trace.csv": "frame, time_ms, then <channel>__<region>: the measured trace of the whole ROI and of each layer",
    "beats.csv": ("region, the columns of the main beats.csv, F0, amplitude_counts and dF_F0_pct; whole (the main rows) "
                  "then L1 ... Ln"),
    "summary.csv": "region, area_um2, n_px, the columns of the main summary.csv, dF_F0_pct_median and dF_F0_pct_n",
    "regions.json": "the geometry, the regions, pixel size, binning, beat rule, notes and version",
}
BEAT_RULE = ("Each region is measured with measure_trace with the arguments of the ROI trace and the event times of "
             "the whole ROI of the same channel as reference events (marked as followed 1:1), with the region's own "
             "event detection switched off (event_detection.prominence_factor = 1e12), so the engine takes the "
             "whole-ROI events, each refined onto the region's highest peak within min(100 ms, 0.36 x the median "
             "interval); with stimulus pulses the paced detector may find them itself. Each region beat takes the number and cycle of the whole-ROI beat it pairs with (nearest "
             "event times closer than half the median whole-ROI beat interval, each beat paired at most once, "
             "closest pairs first); a region beat without a partner has none.")
F0_RULE = ("F0: mean of the measured trace over the 3 frames centred on the beat's trough. amplitude_counts: "
           "amplitude_raw of analysis.raw_event_amplitudes on the measured trace (camera counts, the analysed frames, "
           "the configuration's pre/post-event and trough options) at the beat's own event frame (the whole-ROI event "
           "refined onto the region's peak). dF_F0_pct: amplitude_counts / F0 x 100; blank when F0 <= 0. The raw_amplitude "
           "column is not used (it is measured on the normalised trace). dF_F0_pct_median and dF_F0_pct_n: over the "
           "beats whose raw_amplitude is measured (beats not left out).")
UNITS = {"F0": "camera_counts", "amplitude_counts": "camera_counts", "dF_F0_pct": "percent", "area_um2": "um2", "n_px": "pixels of the measured image"}


@dataclass
class RegionChannel:
    """One region measured on one channel: the measured ``signal``, its ``TraceResult`` (``None`` when it could not
    be measured) and the per-beat ``F0``/``amplitude_counts``/``dF_F0_pct``."""

    region: str
    channel: str
    kind: str
    signal: np.ndarray
    result: object | None
    extras: pd.DataFrame
    note: str = ""


@dataclass
class LayersResult:
    directory: Path
    layers: LayerMap
    channels: list[str]
    measured: dict[tuple[str, str], RegionChannel]
    beats: pd.DataFrame
    summary: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _window(summary: Mapping) -> tuple[int, int] | None:
    window = summary.get("window") or {}
    if window.get("start_frame") is None:
        return None
    return int(window["start_frame"]), int(window["end_frame"])


def _roi_of(rois, name: str) -> Roi:
    return rois if isinstance(rois, Roi) else rois[name]


def analyze_layers(
    out_dir: Path | str,
    recording,
    outputs: Mapping[str, object],
    rois: Mapping[str, Roi] | Roi,
    *,
    pulses_ms: np.ndarray | None = None,
    config: Mapping | str | Path | None = None,
    geometry: str = "concentric",
    n_layers: int = 5,
    edge_exclusion_um: float = 10.0,
    direction: str = "long_axis",
    angle_deg: float | None = None,
    image: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
) -> LayersResult:
    """Cut the ROI into layers, measure every layer of every measured channel and write ``<out_dir>/layers/``.

    ``outputs``: the measured channels in order (voltage first), as ``video.ChannelOutput`` (``name``, ``kind``,
    ``trace``, ``result``, ``summary``). ``rois``: the ROI of each channel (or one ROI for all). ``pulses_ms`` and
    ``config``: as given to the main analysis (the window, pacing frequency, binning and background are read from
    the channel outputs). ``geometry``: ``"concentric"`` (``edge_exclusion_um``) or ``"parallel"`` (``direction``
    ``"long_axis"`` or ``"manual"`` with ``angle_deg``). ``image``: the picture under the layers (default: the
    reference image of the first channel).
    """

    say = progress or (lambda message: None)
    outputs = dict(outputs)
    if not outputs:
        raise ValueError("no measured channel")
    names = list(outputs)
    first = outputs[names[0]]
    roi = _roi_of(rois, names[0])
    notes: list[str] = []
    channels = []
    for name in names:
        other = _roi_of(rois, name)
        if other is roi or (other.image_shape == roi.image_shape and other.hash == roi.hash):
            channels.append(name)
        else:
            notes.append(f"{name}: its ROI differs from the ROI of {names[0]}; the layers are cut on the ROI of "
                         f"{names[0]} only, so {name} is not measured here.")
    binning = int(first.trace.binning)
    um = recording.um_per_px
    dt_ms = float(recording.dt_ms)
    layers = layer_labels(roi.mask, um, binning=binning, geometry=geometry, n_layers=n_layers,
                          edge_exclusion_um=edge_exclusion_um, direction=direction, angle_deg=angle_deg)
    labels = [r["label"] for r in layers.regions]
    for r in layers.regions:
        if not r["n_px"]:
            notes.append(f"{r['label']} has no pixel; it is not measured.")
    measured = measure_channels(recording, outputs, channels, layers.labels, labels, binning=binning,
                                pulses_ms=pulses_ms, config=config, notes=notes, say=say, what="Layers")
    whole_px = int(bin_mask(roi.mask, binning).sum())
    whole_area = None if um is None else float(whole_px * (float(um) * binning) ** 2)
    folder = Path(out_dir) / FOLDER
    say("Layers: writing the tables and figures ...")
    beats, summary = write_layers(folder, recording, outputs, channels, layers, measured, whole_px, whole_area,
                                  notes, image=image)
    return LayersResult(folder, layers, channels, measured, beats, summary, notes)


def measure_channels(recording, outputs: Mapping[str, object], channels: list[str], label_image: np.ndarray,
                     labels: list[str], *, binning: int, pulses_ms: np.ndarray | None,
                     config: Mapping | str | Path | None, notes: list[str],
                     say: Callable[[str], None] = lambda message: None,
                     what: str = "Regions") -> dict[tuple[str, str], RegionChannel]:
    """The whole ROI and every region ``labels`` (``Lk``/``Hk`` = ``label_image == k``) of every channel in
    ``channels``, measured on the beats of the whole ROI (``regions.measure``). Notes are appended to ``notes``."""

    dt_ms = float(recording.dt_ms)
    measured: dict[tuple[str, str], RegionChannel] = {}
    for name in channels:
        o = outputs[name]
        say(f"{what}: extracting {len(labels)} region traces of {name} ...")
        signals = region_signals(recording.channels[name], label_image, labels, binning=binning,
                                 background=o.trace.background)
        whole_times = reference_times_ms(o.result)
        whole_frames = pd.to_numeric(o.result.events.event_frame_trace, errors="coerce").dropna().to_numpy() \
            if len(o.result.events) else np.array([], dtype=float)
        frequency = (o.summary.get("pulses") or {}).get("pacing_frequency_hz")
        window = _window(o.summary)
        measured[("whole", name)] = RegionChannel("whole", name, o.kind, np.asarray(o.trace.signal, float), o.result,
                                                  beat_f0(o.result, o.trace.signal, dt_ms))
        say(f"{what}: measuring the regions of {name} ...")
        for label in labels:
            signal = signals[label]
            result, note = None, ""
            if np.isfinite(signal).any():
                try:
                    result = measure_region(signal, dt_ms, o.kind, whole_times, pulses_ms=pulses_ms, window=window,
                                            frequency_hz=frequency, config=config)
                except ValueError as error:
                    note = f"{label} of {name} could not be measured: {error}"
            else:
                note = f"{label} of {name} has no pixel; it is not measured."
            if note and note not in notes:
                notes.append(note)
            extras = beat_f0(result, signal, dt_ms, whole_frames) if result is not None else empty_f0()
            measured[(label, name)] = RegionChannel(label, name, o.kind, signal, result, extras, note)
    return measured


def beat_f0_empty() -> pd.DataFrame:
    return empty_f0()


def _with_extras(part: pd.DataFrame, extras: pd.DataFrame) -> pd.DataFrame:
    if not len(part):
        return part
    keyed = extras.rename(columns={"beat_index": "beat"})
    out = part.copy()
    beat = pd.to_numeric(out["beat"], errors="coerce")
    values = keyed.set_index("beat")
    for column in ("F0", "amplitude_counts", "dF_F0_pct"):
        out[column] = [values[column].get(b, np.nan) if pd.notna(b) else np.nan for b in beat]
    return out


def layer_beats(outputs: Mapping[str, object], channels: list[str], labels: list[str],
                measured: Mapping[tuple[str, str], RegionChannel]) -> pd.DataFrame:
    """``beats.csv`` of the layers (see the module doc)."""

    whole, _ = T.beats_table([(outputs[n].name, outputs[n].kind, outputs[n].result,
                               outputs[n].summary["primary_metric"]) for n in outputs])
    columns = list(whole.columns)
    frames = []
    whole_rows = whole.copy()
    parts = []
    for name in outputs:
        rows = whole_rows[whole_rows["channel"].eq(name)]
        extras = measured[("whole", name)].extras if ("whole", name) in measured else beat_f0_empty()
        parts.append(_with_extras(rows, extras))
    whole_with = pd.concat(parts).loc[whole_rows.index] if parts else whole_rows
    whole_with.insert(0, "region", "whole")
    frames.append(whole_with)
    order = {n: i for i, n in enumerate(outputs)}
    for label in labels:
        region_parts = []
        for name in channels:
            item = measured.get((label, name))
            if item is None or item.result is None:
                continue
            o = outputs[name]
            part = T.channel_beats(name, o.kind, item.result, o.summary["primary_metric"])
            if not len(part):
                continue
            part = _with_extras(part, item.extras)
            reference = whole[whole["channel"].eq(name)]
            index = match_whole_beats(pd.to_numeric(part["event_frame_trace"], errors="coerce").to_numpy(float),
                                      pd.to_numeric(reference["event_frame_trace"], errors="coerce").to_numpy(float))
            ref_beat = reference["beat"].to_numpy()
            ref_cycle = reference["cycle"].to_numpy()
            part["beat"] = pd.array([ref_beat[i] if i >= 0 else pd.NA for i in index], dtype="Int64")
            part.insert(3, "cycle", pd.array([ref_cycle[i] if i >= 0 else pd.NA for i in index], dtype="Int64"))
            region_parts.append(part)
        if not region_parts:
            continue
        table = pd.concat(region_parts, ignore_index=True, sort=False)
        table["_order"] = table["channel"].map(order)
        table["_frame"] = pd.to_numeric(table["event_frame_trace"], errors="coerce")
        table = table.sort_values(["cycle", "_order", "_frame"], kind="stable", na_position="last")
        table = table.drop(columns=["_order", "_frame"])
        table.insert(0, "region", label)
        frames.append(table)
    out = pd.concat(frames, ignore_index=True, sort=False)
    added = ["F0", "amplitude_counts", "dF_F0_pct"]
    extra = [c for c in out.columns if c not in columns and c != "region" and c not in added]
    return out[["region"] + columns + extra + added]


def layer_summary(outputs: Mapping[str, object], channels: list[str], layers: LayerMap,
                  measured: Mapping[tuple[str, str], RegionChannel], whole_px: int,
                  whole_area: float | None) -> pd.DataFrame:
    """``summary.csv`` of the layers (see the module doc)."""

    rows = []
    for name in outputs:
        o = outputs[name]
        prefix = o.summary["primary_metric"][:-2]
        row = {"region": "whole", "area_um2": whole_area, "n_px": whole_px,
               **T.summary_row(o.name, o.kind, o.result, prefix, o.summary["medians"])}
        median, n = df_f0_median(o.result, measured[("whole", name)].extras) if ("whole", name) in measured \
            else (None, 0)
        rows.append({**row, "dF_F0_pct_median": median, "dF_F0_pct_n": n})
    columns = list(rows[0]) if rows else []
    for region in layers.regions:
        for name in channels:
            item = measured.get((region["label"], name))
            o = outputs[name]
            prefix = o.summary["primary_metric"][:-2]
            row = {"region": region["label"], "area_um2": region["area_um2"], "n_px": region["n_px"]}
            if item is not None and item.result is not None:
                row.update(T.summary_row(name, o.kind, item.result, prefix, metric_medians(item.result, prefix)))
                median, n = df_f0_median(item.result, item.extras)
            else:
                row.update({"channel": name, "kind": o.kind, "n_events": 0, "n_beats": 0, "n_beats_accepted": 0,
                            "primary_metric": o.summary["primary_metric"]})
                median, n = None, 0
            rows.append({**row, "dF_F0_pct_median": median, "dF_F0_pct_n": n})
    table = pd.DataFrame(rows)
    rest = [c for c in table.columns if c not in columns]
    return table[columns + rest] if columns else table


def layer_traces(outputs: Mapping[str, object], channels: list[str], labels: list[str],
                 measured: Mapping[tuple[str, str], RegionChannel], dt_ms: float) -> pd.DataFrame:
    """``trace.csv`` of the layers: frame, time_ms, then ``<channel>__<region>`` per channel, whole first."""

    series = {}
    for name in channels:
        for label in ["whole", *labels]:
            item = measured.get((label, name))
            if item is not None:
                series[f"{name}__{label}"] = np.asarray(item.signal, float)
    n = max((len(v) for v in series.values()), default=0)
    table: dict[str, object] = {"frame": np.arange(n), "time_ms": np.arange(n) * dt_ms}
    for key, values in series.items():
        table[key] = values if len(values) == n else np.r_[values, np.full(n - len(values), np.nan)]
    return pd.DataFrame(table)


def write_layers(folder: Path, recording, outputs: Mapping[str, object], channels: list[str], layers: LayerMap,
                 measured: Mapping[tuple[str, str], RegionChannel], whole_px: int, whole_area: float | None,
                 notes: list[str], *, image: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the ``layers/`` folder (``FILES``); returns ``(beats, summary)``."""

    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} exists and is not empty; results are never overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    labels = [r["label"] for r in layers.regions]
    dt_ms = float(recording.dt_ms)
    np.save(folder / "labels.npy", layers.labels.astype(np.int16))
    layer_traces(outputs, channels, labels, measured, dt_ms).to_csv(folder / "trace.csv", index=False)
    beats = layer_beats(outputs, channels, labels, measured)
    beats.to_csv(folder / "beats.csv", index=False)
    summary = layer_summary(outputs, channels, layers, measured, whole_px, whole_area)
    summary.to_csv(folder / "summary.csv", index=False)
    geometry = layers.geometry
    info = {
        "analysis": "layers", "geometry": geometry["geometry"], "n_layers": geometry["n_layers"],
        "edge_exclusion_um": geometry["edge_exclusion_um"], "direction": geometry["direction"],
        "angle_deg": geometry["angle_deg"],
        "regions": [{"label": r["label"], "n_px": r["n_px"], "area_um2": r["area_um2"],
                     "depth_from": r["depth_from"], "depth_to": r["depth_to"]} for r in layers.regions],
        "whole": {"n_px": whole_px, "area_um2": whole_area},
        "um_per_px": layers.um_per_px, "binning": layers.binning,
        "measured_pixel_um": None if layers.um_per_px is None else layers.um_per_px * layers.binning,
        "channels": channels, "beat_rule": BEAT_RULE, "f0_rule": F0_RULE, "units": UNITS,
        "notes": list(notes), "files": FILES, "transientkit_version": __version__,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    (folder / "regions.json").write_text(json.dumps(_json_safe(info), indent=1) + "\n", encoding="utf-8")
    if image is None:
        image = recording.channels[channels[0]].reference_image() if channels else None
    write_layers_png(folder / "layers.png", layers, image)
    write_traces_png(folder / "traces.png", outputs, channels, labels, measured, dt_ms)
    return beats, summary


def layer_colors(n: int) -> list[tuple[float, float, float, float]]:
    """Viridis colours of L1..Ln, L1 dark."""

    from matplotlib import colormaps

    cmap = colormaps["viridis"]
    return [cmap(x) for x in (np.linspace(0.0, 0.9, n) if n > 1 else [0.0])]


def _label_position(labels: np.ndarray, k: int, geometry: str) -> tuple[float, float] | None:
    ys, xs = np.nonzero(labels == k)
    if not len(xs):
        return None
    if geometry == "concentric":
        # Rings: the label on the ring's top crossing of the vertical line through the centre of the ROI, so the
        # labels of all rings line up.
        cy, cx = np.nonzero(labels > 0)
        column = int(round(cx.mean()))
        on_column = ys[np.abs(xs - column) <= max(1, labels.shape[1] // 200)]
        if len(on_column):
            top = on_column.min()
            low = on_column[on_column <= top + (labels.shape[0] // 40 + 2)]
            return float(column), float(np.median(low))
    distance = (ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2
    i = int(np.argmin(distance))
    return float(xs[i]), float(ys[i])


def write_layers_png(path: Path, layers: LayerMap, image: np.ndarray | None) -> Path:
    from matplotlib.colors import ListedColormap

    from ..figure_style import paper_figure, paper_style, save_png

    labels = layers.labels
    n = len(layers.regions)
    colors = layer_colors(n)
    height, width = labels.shape
    with paper_style():
        fig = paper_figure(figsize=(3.6, 3.6 * height / max(width, 1) + 0.3))
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.9])
        if image is not None:
            shown = np.asarray(image, float)
            lo, hi = np.nanpercentile(shown, [1, 99]) if np.isfinite(shown).any() else (0.0, 1.0)
            ax.imshow(shown, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1, interpolation="nearest")
        overlay = np.ma.masked_equal(labels, 0)
        ax.imshow(overlay, cmap=ListedColormap(colors), vmin=0.5, vmax=n + 0.5, alpha=0.6, interpolation="nearest")
        geometry = layers.geometry["geometry"]
        for k in range(1, n + 1):
            where = _label_position(labels, k, geometry)
            if where is not None:
                ax.text(where[0], where[1], f"L{k}", color="white", fontsize=6, ha="center", va="center",
                        fontweight="bold", bbox={"boxstyle": "round,pad=0.15", "fc": colors[k - 1], "ec": "none",
                                                 "alpha": 0.9})
        ax.set_axis_off()
        g = layers.geometry
        if geometry == "concentric":
            title = f"{n} concentric layers, outer {g['edge_exclusion_um']:g} um excluded (L1 outermost)"
        else:
            title = (f"{n} parallel bands, {'long axis' if g['direction'] == 'long_axis' else 'manual angle'} "
                     f"{g['angle_deg']:.1f} deg (L1 first)")
        ax.set_title(title, fontsize=7)
    return save_png(fig, path)


def write_traces_png(path: Path, outputs: Mapping[str, object], channels: list[str], labels: list[str],
                     measured: Mapping[tuple[str, str], RegionChannel], dt_ms: float,
                     colors: Mapping[str, object] | None = None) -> Path:
    from ..figure_style import paper_figure, paper_style, save_png

    colors = dict(colors) if colors else dict(zip(labels, layer_colors(len(labels))))
    rows = ["whole", *labels]
    with paper_style():
        fig = paper_figure(figsize=(7.0, 1.0 + 0.45 * len(rows) * max(1, len(channels))))
        axes = [fig.add_subplot(len(channels) or 1, 1, i + 1) for i in range(max(1, len(channels)))]
        for ax, name in zip(axes, channels):
            for row, label in enumerate(rows):
                item = measured.get((label, name))
                if item is None:
                    continue
                values = np.asarray(item.signal, float)
                finite = values[np.isfinite(values)]
                if not len(finite):
                    continue
                lo, hi = np.percentile(finite, [1, 99])
                scaled = (values - np.median(finite)) / (hi - lo if hi > lo else 1.0)
                offset = -1.3 * row
                time_s = np.arange(len(values)) * dt_ms / 1000.0
                color = "black" if label == "whole" else colors[label]
                ax.plot(time_s, scaled + offset, color=color, lw=0.5)
                if item.result is not None and len(item.result.beats):
                    frames = pd.to_numeric(item.result.beats.event_frame_trace, errors="coerce").dropna()
                    frames = frames.astype(int).to_numpy()
                    frames = frames[(frames >= 0) & (frames < len(values))]
                    ax.plot(frames * dt_ms / 1000.0, scaled[frames] + offset, "o", ms=1.5, mfc=color, mec="none")
                ax.text(-0.01, offset, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=6, color=color)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_title(f"{name} ({outputs[name].kind}): measured traces, each scaled by its p1-p99 range",
                         fontsize=7, loc="left")
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout()
    return save_png(fig, path)
