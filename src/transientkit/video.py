"""Single-video mode: one recording in, measured tables, figures and an HTML report out.

``analyze_video`` opens a recording, chooses or reuses the ROI, extracts one
mean trace per measured channel, measures it with ``measure_trace`` and writes
one folder (no per-channel folders): ``report.html``, ``roi.png``,
``trace.png``, ``trace.csv``, ``beats.csv`` (one row per beat and channel,
every per-beat metric as columns), ``summary.csv`` (one row per channel) and
``summary.json`` (provenance); see ``FILES`` and ``video_tables``.

Channels have a role: ``"voltage"`` or ``"calcium"`` (measured), ``"reference"``
(a transmission/bright-field image used for the automatic object mask) or
``"ignore"``. When a voltage and a calcium channel are both measured, the
voltage events are passed to the calcium measurement as its reference, as the
study pipeline does.
"""

from __future__ import annotations

import datetime as _dt
import inspect
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import __version__
from . import roi as R
from .api import TraceResult, measure_trace
from .config import EngineConfig, load_config
from .extraction import ExtractedTrace, extract_trace
from .readers import Recording, open_recording, pulses_from_csv

ROLES = ("voltage", "calcium", "reference", "ignore")
MEASURED = ("voltage", "calcium")

NO_PULSES_NO_WINDOW = (
    "No stimulus pulses and no analysis window were given. Without them, beat detection can fail on noisy "
    "voltage traces (seen on real data: 1 beat found instead of 19 when a quiet stretch after the beating part "
    "was included). Check the trace in the report; if beats are missing, run again with an analysis window "
    "that covers only the beating part."
)

RoiChooser = Callable[[np.ndarray, R.Roi, str, "float | None"], "R.Roi | None"]


class RoiCancelled(RuntimeError):
    """The ROI window was cancelled: nothing of the analysis was written."""


@dataclass
class ChannelOutput:
    """One measured channel. ``directory`` is the results folder (shared by the channels); ``summary`` is the
    channel's summary in memory: its ``summary.json`` entry plus the shared fields, counts, rhythm class, SNR and
    medians (the last four are written to ``summary.csv``)."""

    name: str
    kind: str
    directory: Path
    trace: ExtractedTrace
    result: TraceResult
    summary: dict[str, object]


@dataclass
class VideoResult:
    out_dir: Path
    report: Path
    channels: dict[str, ChannelOutput]
    roi_files: dict[str, Path]
    warnings: list[str] = field(default_factory=list)
    regions: dict[str, Path] = field(default_factory=dict)
    # in memory only: the hotspots of this recording (``regions.hotspots.HotspotsResult``), the reference of the
    # other series of its preparation in batch mode
    hotspots: object = field(default=None, repr=False)
    # a region analysis that raised: analysis name ("layers", "hotspots") -> the reason written in its regions.json
    region_errors: dict[str, str] = field(default_factory=dict)


def window_from_ms(window_ms: Sequence[float] | None, dt_ms: float, n_frames: int) -> tuple[int, int] | None:
    """Inclusive frame window of the times ``[start_ms, end_ms]`` (frame ``f`` at ``f * dt_ms``).

    The first frame at or after ``start_ms`` and the last at or before
    ``end_ms`` (the study pipeline's rounding), clipped to the trace.
    """

    if window_ms is None:
        return None
    start_ms, end_ms = (None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in window_ms)
    start = 0 if start_ms is None else max(0, int(np.ceil(start_ms / dt_ms)))
    end = n_frames - 1 if end_ms is None else min(n_frames - 1, int(np.floor(end_ms / dt_ms)))
    if end - start < 3:
        raise ValueError(f"Analysis window {window_ms} ms leaves fewer than 4 frames")
    return start, end


def pacing_frequency_hz(pulses_ms: np.ndarray | None, window: tuple[int, int] | None, dt_ms: float,
                        n_frames: int) -> float | None:
    """1000 / median interval of the pulses inside the analysed frames (``None`` with fewer than 2)."""

    if pulses_ms is None or len(pulses_ms) < 2:
        return None
    start, end = window if window is not None else (0, n_frames - 1)
    inside = np.sort(pulses_ms[(pulses_ms >= start * dt_ms) & (pulses_ms <= end * dt_ms)])
    if len(inside) < 2:
        return None
    return 1000.0 / float(np.median(np.diff(inside)))


def results_dir_in(parent: Path | str, stem: str) -> Path:
    """A new ``<stem>_results_<timestamp>`` folder name inside ``parent``; a suffix is added rather than overwrite."""

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = Path(parent) / f"{stem}_results_{stamp}"
    candidate, n = base, 2
    while candidate.exists():
        candidate, n = base.with_name(f"{base.name}_{n}"), n + 1
    return candidate


def default_out_dir(path: Path, stem: str) -> Path:
    """``<stem>_results_<timestamp>`` next to the input (``analyze_video`` without ``out_dir``)."""

    folder = Path(path).parent
    if not os.access(folder, os.W_OK):
        raise PermissionError(f"The folder of the recording is read-only ({folder}); give out_dir to choose where "
                              "the results go")
    return results_dir_in(folder, stem)


def _accepts_sources(chooser) -> bool:
    try:
        parameters = inspect.signature(chooser).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "sources" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def _resolve_pulses(pulses, recording: Recording) -> tuple[np.ndarray | None, str]:
    if isinstance(pulses, str) and pulses.lower() == "auto":
        if recording.pulses_ms is not None and len(recording.pulses_ms):
            return np.asarray(recording.pulses_ms, float), recording.pulse_source
        return None, "none (the recording has no pulse information)"
    if pulses is None or (isinstance(pulses, str) and pulses.lower() == "none"):
        return None, "none (not used)"
    if isinstance(pulses, (str, Path)):
        values = pulses_from_csv(Path(pulses))
        return values, f"csv:{Path(pulses).name}"
    values = np.sort(np.asarray(pulses, dtype=float))
    return (values if len(values) else None), "given"


def _roi_file(roi_dir: Path, stem: str, channels: Sequence[str]) -> Path:
    safe = "+".join(str(c).replace("/", "_").replace("\\", "_") for c in channels)
    return roi_dir / f"{stem}__{safe}.json"


def saved_roi_candidates(roi_dir: Path, recording: Recording, group: Sequence[str]) -> list[Path]:
    """Where a saved ROI of these channels is looked for: ``rois/`` beside the results, then ``rois/`` beside the
    recording (only read: nothing is ever written next to the recording)."""

    candidates = [_roi_file(roi_dir, recording.stem, group)]
    beside = _roi_file(Path(recording.path).parent / "rois", recording.stem, group)
    if os.path.normcase(os.path.abspath(beside)) != os.path.normcase(os.path.abspath(candidates[0])):
        candidates.append(beside)
    return candidates


def _prepare_roi(recording: Recording, group: list[str], references: list[str], roi, roi_dir: Path,
                 chooser: RoiChooser | None, electrode_margin_px: float,
                 warnings: list[str], look_beside_recording: bool = True) -> tuple[R.Roi, Path, str, Path | None]:
    """ROI for channels sharing one frame shape: (roi, file it is saved to, how it was obtained, saved ROI file
    reused or ``None``)."""

    shape = recording.channels[group[0]].frame_shape
    reference = next((r for r in references if recording.channels[r].frame_shape == shape), None)
    path = _roi_file(roi_dir, recording.stem, group)
    reused: Path | None = None
    cache: dict[str, np.ndarray | None] = {}

    def reference_mean() -> np.ndarray | None:
        if "image" not in cache:
            cache["image"] = recording.channels[reference].mean_image() if reference else None
        return cache["image"]

    def spec_needs_image(spec: Mapping) -> bool:
        return spec.get("type") == "object"

    if isinstance(roi, R.Roi):
        if roi.image_shape != shape:
            raise ValueError(f"ROI shape {roi.image_shape} != video {shape}")
        chosen, how = roi, "given"
    elif isinstance(roi, Mapping):
        image = (reference_mean() if reference else recording.channels[group[0]].mean_image()) if spec_needs_image(roi) else None
        chosen, how = R.build_from_spec(roi, shape, image, recording.um_per_px), "given specification"
    elif isinstance(roi, (str, Path)) and str(roi) not in {"auto", "full_frame", "object", "electrodes"}:
        spec = R.read_roi_spec(Path(roi))
        image = (reference_mean() if reference else recording.channels[group[0]].mean_image()) if spec_needs_image(spec) else None
        chosen, how = R.load_roi(Path(roi), shape, image, recording.um_per_px), f"file {Path(roi).name}"
    else:
        mode = str(roi)
        reference_image = reference_mean()
        proposal, how = None, ""
        candidates = saved_roi_candidates(roi_dir, recording, group) if look_beside_recording else [path]
        saved = next((c for c in candidates if c.is_file()), None)
        if mode == "auto" and saved is not None:
            try:
                spec = R.read_roi_spec(saved)
                image = reference_image
                named = (spec.get("params") or {}).get("reference_channel")
                if (spec_needs_image(spec) and named not in (None, reference) and named in recording.channels
                        and recording.channels[named].frame_shape == shape):
                    image = recording.channels[named].mean_image()
                if spec_needs_image(spec) and image is None:
                    image = recording.channels[group[0]].mean_image()
                proposal = R.load_roi(saved, shape, image, recording.um_per_px)
                reused = saved
                how = f"reused {saved.name}" + ("" if saved == path else f" (saved beside the recording, in {saved.parent})")
            except (R.RoiMismatch, ValueError, KeyError) as error:
                warnings.append("The ROI saved for this recording no longer matches it, so a new one was "
                                "proposed.")
        display = reference_image if reference_image is not None else recording.channels[group[0]].reference_image()
        if proposal is None:
            if mode == "full_frame":
                proposal, how = R.full_frame(shape), "full frame"
            elif mode == "electrodes":
                points = R.suggest_electrodes(display)
                if points is None:
                    raise ValueError("No automatic electrode proposal for this image; mark them in the ROI window")
                proposal, how = R.electrodes(shape, points, electrode_margin_px), "automatic electrode proposal"
            elif mode == "object" or (mode == "auto" and reference is not None):
                image = reference_image if reference is not None else recording.channels[group[0]].mean_image()
                proposal = R.object_roi(image, recording.um_per_px, reference_channel=reference or group[0],
                                        object_is="dark" if reference is not None else "bright")
                how = f"automatic object mask ({proposal.method})"
            else:
                proposal, how = R.full_frame(shape), "full frame (no reference channel for an object mask)"
        chosen = proposal
        if chooser is not None:
            if _accepts_sources(chooser):
                from .roi_window import RoiSources

                images: dict[str, np.ndarray] = {}
                if reference is not None and reference_image is not None:
                    images[reference] = reference_image

                def image_of(name: str) -> np.ndarray:
                    if name not in images:
                        images[name] = recording.channels[name].mean_image()
                    return images[name]

                def object_for(name: str) -> R.Roi:
                    # A channel that is not measured is taken as a transmission image (dark object); a measured
                    # fluorescence channel shows the object bright.
                    return R.object_roi(image_of(name), recording.um_per_px, reference_channel=name,
                                        object_is="bright" if name in group else "dark")

                candidates = [name for name, channel in recording.channels.items() if channel.frame_shape == shape]
                sources = RoiSources(channels=candidates, reference=reference, object_for=object_for,
                                     image_of=image_of)
                picked = chooser(display, proposal, "+".join(group), recording.um_per_px, sources=sources)
            else:
                picked = chooser(display, proposal, "+".join(group), recording.um_per_px)
            if picked is None:
                raise RoiCancelled("ROI choice cancelled")
            if picked is not proposal:
                reused = None
                named = picked.params.get("reference_channel") if picked.type == "object" else None
                how = f"chosen in the ROI window ({picked.method}" + (f", reference {named})" if named else ")")
            chosen = picked
    if reference is None and chosen.type == "object" and chosen.params.get("reference_channel") not in recording.channels:
        warnings.append("Object ROI without a reference channel of the same shape.")
    return chosen, path, how, reused


def _metric_medians(result: TraceResult, prefix: str) -> dict[str, float | None]:
    metrics = result.beat_metrics
    out: dict[str, float | None] = {}
    if not len(metrics):
        return out
    measured = metrics[metrics.measurement_status == "measured"]
    for name in (f"{prefix}50", f"{prefix}75", f"{prefix}90", "rise_time", "tau"):
        values = pd.to_numeric(measured.loc[measured.metric_name == name, "metric_value"], errors="coerce").dropna()
        out[name] = {"median": float(values.median()) if len(values) else None, "n": int(len(values))}
    return out


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def analyze_video(
    path: Path | str,
    *,
    channels: Mapping[str, str] | None = None,
    series: str | int | None = None,
    roi: str | Path | R.Roi | Mapping | None = "auto",
    pulses: str | Path | Sequence[float] | np.ndarray | None = "auto",
    window_ms: Sequence[float | None] | None = None,
    config: Mapping | str | Path | None = None,
    out_dir: Path | str | None = None,
    results_in: Path | str | None = None,
    roi_dir: Path | str | None = None,
    dt_ms: float | None = None,
    um_per_px: float | None = None,
    binning: int = 1,
    subtract_background: bool = True,
    electrode_margin_px: float = R.ELECTRODE_MARGIN_PX,
    roi_chooser: RoiChooser | None = None,
    progress: Callable[[str], None] | None = None,
    layers: str | None = "off",
    n_layers: int = 5,
    edge_exclusion_um: float = 10.0,
    direction: str = "long_axis",
    angle_deg: float | None = None,
    hotspots: bool = False,
    hotspot_reference=None,
    hotspot_choice: Mapping | None = None,
) -> VideoResult:
    """Analyse one video. See the module docstring for the outputs.

    ``channels`` maps channel names to roles (``voltage``, ``calcium``,
    ``reference``, ``ignore``); a one-channel recording may omit it only if
    its single channel is given a kind. ``roi``: ``"auto"`` (a saved ROI in
    ``rois/`` next to the output folder or, read only, in ``rois/`` next to the
    recording; else the object mask of the reference
    channel, else the full frame), ``"full_frame"``, ``"object"``,
    ``"electrodes"`` (automatic proposal), a ``Roi``, a specification mapping
    or a saved ROI JSON. ``pulses``: ``"auto"`` (from the recording), ``None``,
    a CSV of pulse times in ms, or the times themselves. ``window_ms``:
    ``(start_ms, end_ms)`` of the analysed part, either end may be ``None``.
    ``config``: overrides of the packaged defaults, applied to both kinds
    (keys under ``kinds.<kind>`` apply to one). ``roi_chooser(image, proposal,
    label, um_per_px)`` may show the proposal and return the ROI to use
    (``None`` cancels); if it accepts a ``sources`` keyword it also gets a
    ``roi_window.RoiSources`` (the channels whose image can serve as the
    reference of the object mask). Outputs go to a new
    ``<stem>_results_<timestamp>`` folder next to the input (an error if that
    folder is read-only), or inside ``results_in`` when given, unless
    ``out_dir`` names a new or empty folder; saved ROIs go to ``rois/`` beside
    the output folder unless ``roi_dir`` names another folder. Nothing is
    written before the ROI is chosen: a cancelled ROI window
    (``RoiCancelled``) leaves no file behind.

    Region analyses (optional; with both off the outputs are those of 0.1.0): ``layers`` ``"off"`` (or
    ``None``), ``"concentric"`` (rings of equal relative depth after leaving out the outer
    ``edge_exclusion_um``) or ``"parallel"`` (equal-width bands across the ROI along ``direction``:
    ``"long_axis"`` of the mask or ``"manual"`` with ``angle_deg``, 0 = vertical bands left to right), with
    ``n_layers`` from 2 to 10, writes ``layers/``; ``hotspots=True`` writes ``hotspots/`` (the two most active
    areas, H1 and H2; ``hotspot_reference`` (a ``HotspotReference``) and ``hotspot_choice`` (the reference series of
    the preparation and how it was chosen, written in ``regions.json``) are for batch and study modes and stay
    ``None`` for one video). Both
    are measured on the beats of the whole ROI and written before the report, which shows them as tabs; see
    ``docs/outputs.md``.
    """

    say = progress or (lambda message: None)
    regions = region_options(layers, n_layers=n_layers, edge_exclusion_um=edge_exclusion_um, direction=direction,
                             angle_deg=angle_deg, hotspots=hotspots, hotspot_reference=hotspot_reference,
                             hotspot_choice=hotspot_choice)
    path = Path(path)
    recording = open_recording(path, series=series, dt_ms=dt_ms, um_per_px=um_per_px)
    try:
        if out_dir is None and results_in is not None:
            out_dir = results_dir_in(results_in, recording.stem)
        return _analyze(recording, path, channels, roi, pulses, window_ms, config, out_dir, binning,
                        subtract_background, electrode_margin_px, roi_chooser, say, roi_dir, regions)
    finally:
        recording.close()


def _analyze(recording: Recording, path: Path, channels, roi, pulses, window_ms, config, out_dir, binning,
             subtract_background, electrode_margin_px, roi_chooser, say, roi_dir=None,
             regions: "RegionOptions | None" = None) -> VideoResult:
    from .figure_style import channel_colors
    from .report import _trace_view, write_average_png, write_report, write_roi_png, write_trace_png

    warnings: list[str] = list(recording.warnings)
    roles = dict(channels or {})
    unknown = set(roles) - set(recording.channels)
    if unknown:
        raise KeyError(f"Unknown channels {sorted(unknown)}; the recording has {list(recording.channels)}")
    bad = {name: role for name, role in roles.items() if role not in ROLES}
    if bad:
        raise ValueError(f"Unknown roles {bad}; use one of {ROLES}")
    measured = [name for name in recording.channels if roles.get(name) in MEASURED]
    if not measured:
        raise ValueError(f"No channel to measure: give channels={{name: 'voltage'|'calcium'}} for {list(recording.channels)}")
    references = [name for name in recording.channels if roles.get(name) == "reference"]
    n_frames = min(recording.channels[name].n_frames for name in measured)
    window = window_from_ms(window_ms, recording.dt_ms, n_frames)
    pulse_times, pulse_source = _resolve_pulses(pulses, recording)
    if pulse_times is None and window is None:
        warnings.append(NO_PULSES_NO_WINDOW)
    pacing_hz = pacing_frequency_hz(pulse_times, window, recording.dt_ms, n_frames)

    out = Path(out_dir) if out_dir is not None else default_out_dir(path, recording.stem)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; results are never overwritten")
    roi_dir = Path(roi_dir) if roi_dir is not None else out.parent / "rois"

    # One ROI per frame shape (channels of one camera share it).
    groups: dict[tuple[int, int], list[str]] = {}
    for name in measured:
        groups.setdefault(recording.channels[name].frame_shape, []).append(name)
    rois: dict[str, tuple[R.Roi, Path, str, Path | None]] = {}
    for shape, group in groups.items():
        say(f"ROI for {', '.join(group)} ...")
        chosen = _prepare_roi(recording, group, references, roi, roi_dir, roi_chooser, electrode_margin_px, warnings)
        for name in group:
            rois[name] = chosen
    # Every ROI is chosen: from here on the analysis writes.
    out.mkdir(parents=True, exist_ok=True)
    for group in groups.values():
        chosen_roi, roi_path, _, _ = rois[group[0]]
        R.save_roi(roi_path, chosen_roi, {"recording": str(recording.path), "series": recording.metadata.get("series"),
                                          "channels": group})
    write_roi_png(out / "roi.png", recording, groups, rois, references)

    order = sorted(measured, key=lambda name: 0 if roles[name] == "voltage" else 1)
    reference_events = None
    outputs: dict[str, ChannelOutput] = {}
    for name in order:
        kind = roles[name]
        channel = recording.channels[name]
        chosen_roi, roi_file, roi_how, roi_reused = rois[name]
        say(f"Extracting the {kind} trace of {name} ({channel.n_frames} frames) ...")
        trace = extract_trace(channel, chosen_roi, binning=binning, subtract_background=subtract_background,
                              progress=lambda done, total: None)
        channel_warnings = list(trace.notes)
        engine: EngineConfig = load_config(kind, config)
        say(f"Measuring {name} as {kind} ...")
        result = measure_trace(
            trace.signal, recording.dt_ms, kind, pulses_ms=pulse_times, window=window,
            reference_events=reference_events if kind == "calcium" else None,
            confirmed_frequency_hz=pacing_hz, nominal_frequency_hz=pacing_hz, config=engine,
        )
        if kind == "voltage" and reference_events is None:
            reference_events = result.reference
        start, end = window if window is not None else (0, len(trace.signal) - 1)
        duration_s = (end - start + 1) * recording.dt_ms / 1000.0
        n_events = int(len(result.events))
        expected = None
        if pulse_times is not None:
            expected = int(np.sum((pulse_times >= start * recording.dt_ms) & (pulse_times <= end * recording.dt_ms)))
        if expected and n_events < 0.5 * expected:
            channel_warnings.append(f"Only {n_events} events for {expected} stimulus pulses in the analysed window.")
        elif expected is None and duration_s >= 3.0 and n_events < 3:
            channel_warnings.append(f"Only {n_events} events in {duration_s:.1f} s; detection may have failed "
                                    "(give an analysis window or check the ROI).")
        all_warnings = warnings + channel_warnings
        summary = {
            "input": str(recording.path), "format": recording.format, "series": recording.metadata.get("series"),
            "channel": name, "kind": kind, "roles": roles,
            "n_frames": channel.n_frames, "frame_shape": list(channel.frame_shape),
            "dt_ms": recording.dt_ms, "frame_rate_hz": recording.frame_rate_hz, "um_per_px": recording.um_per_px,
            "roi": {**{k: v for k, v in chosen_roi.spec().items() if k != "schema"}, "file": str(roi_file),
                    "obtained": roi_how, "reused_file": None if roi_reused is None else str(roi_reused),
                    "notes": chosen_roi.notes},
            "extraction": {"binning": trace.binning, "pixel_count": trace.pixel_count,
                           "background_subtracted": trace.background is not None,
                           "background_pixel_count": trace.background_pixel_count, "measured_trace": "signal"
                           if trace.background is not None else "raw"},
            "pulses": {"source": pulse_source, "count": 0 if pulse_times is None else int(len(pulse_times)),
                       "in_window": expected, "pacing_frequency_hz": pacing_hz},
            "window": {"start_frame": start, "end_frame": end, "start_ms": start * recording.dt_ms,
                       "end_ms": end * recording.dt_ms, "given_ms": None if window_ms is None else list(window_ms)},
            "reference_events_from": next((n for n in order if roles[n] == "voltage"), None) if kind == "calcium" else None,
            "counts": {"events": n_events, "beats": int(len(result.beats))},
            "rhythm_class": result.rhythm.rhythm_class.iloc[0] if len(result.rhythm) else None,
            "snr": float(result.signal_quality.snr.iloc[0]) if "snr" in result.signal_quality else None,
            "medians": _metric_medians(result, engine.duration_prefix),
            "primary_metric": f"{engine.duration_prefix}75",
            "config_hash": result.config_hash, "engine_version": result.engine_version,
            "transientkit_version": __version__, "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "warnings": all_warnings, "parameters": result.parameters,
        }
        outputs[name] = ChannelOutput(name, kind, out, trace, result, summary)
    say("Writing the tables ...")
    beats = write_tables(out, recording, outputs, warnings)
    write_trace_png(out / "trace.png", outputs, recording.dt_ms, pulse_times)
    write_average_png(out / "average_beat.png", [(_trace_view(o, pulse_times), color) for o, color in zip(
        outputs.values(), channel_colors([(o.name, o.kind) for o in outputs.values()]).values())])
    region_dirs, hotspots, region_errors = _write_regions(regions, out, recording, outputs, rois, references,
                                                          pulse_times, config, say)
    warnings.extend(region_errors.values())
    say("Writing the report ...")
    report = write_report(out / "report.html", recording, outputs, warnings, pulse_times, beats=beats)
    return VideoResult(out_dir=out, report=report, channels=outputs,
                       roi_files={name: rois[name][1] for name in rois}, warnings=warnings, regions=region_dirs,
                       hotspots=hotspots, region_errors=region_errors)


LAYERS = ("off", "concentric", "parallel")
DIRECTIONS = ("long_axis", "manual")
HOTSPOTS_MISSING = ("The hotspots analysis is not available in this version of TransientKit "
                    "(transientkit.regions.hotspots is missing). Run again with hotspots off.")


@dataclass(frozen=True)
class RegionOptions:
    """The region analyses asked for (``region_options`` checks them)."""

    layers: str = "off"
    n_layers: int = 5
    edge_exclusion_um: float = 10.0
    direction: str = "long_axis"
    angle_deg: float | None = None
    hotspots: bool = False
    hotspot_reference: object = None
    hotspot_choice: object = None

    @property
    def any(self) -> bool:
        return self.layers != "off" or self.hotspots


def region_options(layers: str | None = "off", *, n_layers: int = 5, edge_exclusion_um: float = 10.0,
                   direction: str = "long_axis", angle_deg: float | None = None, hotspots: bool = False,
                   hotspot_reference=None, hotspot_choice: Mapping | None = None) -> RegionOptions:
    """The region options of ``analyze_video``, checked before anything is read or written."""

    layers = "off" if layers is None or layers is False else str(layers).lower()
    if layers not in LAYERS:
        raise ValueError(f"layers must be one of {LAYERS}, not {layers!r}")
    if isinstance(n_layers, bool) or not isinstance(n_layers, (int, np.integer, float)) or int(n_layers) != n_layers \
            or not 2 <= int(n_layers) <= 10:
        raise ValueError(f"n_layers must be a whole number from 2 to 10, not {n_layers!r}")
    edge = float(edge_exclusion_um)
    if not math.isfinite(edge) or edge < 0:
        raise ValueError(f"edge_exclusion_um must be 0 or more, not {edge_exclusion_um!r}")
    direction = str(direction).lower()
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, not {direction!r}")
    angle = None if angle_deg is None else float(angle_deg)
    if layers == "parallel" and direction == "manual" and (angle is None or not math.isfinite(angle)):
        raise ValueError("direction='manual' needs angle_deg (0 = vertical bands, left to right)")
    if hotspots:
        hotspots_module()
    return RegionOptions(layers, int(n_layers), edge, direction, angle, bool(hotspots), hotspot_reference,
                         None if hotspot_choice is None else dict(hotspot_choice))


def hotspots_module():
    """``transientkit.regions.hotspots``, imported when first needed; a clear error when it is missing."""

    import importlib

    try:
        return importlib.import_module(".regions.hotspots", __package__)
    except ModuleNotFoundError as error:
        if error.name and error.name.endswith("regions.hotspots"):
            raise RuntimeError(HOTSPOTS_MISSING) from None
        raise


def _write_regions(regions: "RegionOptions | None", out: Path, recording: Recording,
                   outputs: Mapping[str, ChannelOutput], rois: Mapping, references: list[str], pulse_times,
                   config, say) -> tuple[dict[str, Path], object, dict[str, str]]:
    """The ``layers/`` and ``hotspots/`` folders asked for, written before the report (which shows them as tabs).

    The picture under the regions is the image of ``roi.png``: the reference channel of the first measured
    channel's frame size when there is one (else the default of each analysis). A region analysis that raises
    never fails the recording: its folder keeps only ``regions.json`` with the ``reason`` (``region_failed``), and
    the reason is returned (analysis -> text) for the recording's notes."""

    if regions is None or not regions.any:
        return {}, None, {}
    first = next(iter(outputs))
    shape = recording.channels[first].frame_shape
    reference = next((r for r in references if recording.channels[r].frame_shape == shape), None)
    image = recording.channels[reference].reference_image(100).astype(float) if reference else None
    region_rois = {name: rois[name][0] for name in outputs}
    written: dict[str, Path] = {}
    errors: dict[str, str] = {}
    hotspots = None
    if regions.layers != "off":
        from .regions.layers import analyze_layers

        kind = "rings" if regions.layers == "concentric" else "parallel bands"
        say(f"Layers: {regions.n_layers} {kind} ...")
        try:
            result = analyze_layers(out, recording, outputs, region_rois, pulses_ms=pulse_times, config=config,
                                    geometry=regions.layers, n_layers=regions.n_layers,
                                    edge_exclusion_um=regions.edge_exclusion_um, direction=regions.direction,
                                    angle_deg=regions.angle_deg, image=image, progress=say)
            written["layers"] = Path(result.directory)
        except Exception as error:  # the recording's own results stand
            errors["layers"] = region_failed(out / "layers", "layers", error)
            say(errors["layers"])
    if regions.hotspots:
        say("Hotspots: the two most active areas ...")
        try:
            # batch and study modes (a reference choice): the series of a preparation are aligned on the organoid's
            # outline (D-055), the ROI mask, or the silhouette of the mean image without an object mask
            hotspots = hotspots_module().analyze_hotspots(
                out, recording, outputs, region_rois, pulses_ms=pulse_times, config=config,
                reference=regions.hotspot_reference, image=image if regions.hotspot_choice is None else None,
                **({} if regions.hotspot_choice is None else {"choice": regions.hotspot_choice, "align": "outline"}))
            written["hotspots"] = out / "hotspots"
        except Exception as error:  # the recording's own results stand
            errors["hotspots"] = region_failed(out / "hotspots", "hotspots", error, choice=regions.hotspot_choice)
            say(errors["hotspots"])
    return written, hotspots, errors


def region_failed(folder: Path, analysis: str, error: BaseException, *, choice: Mapping | None = None) -> str:
    """A region analysis that raised: ``folder`` (``layers/`` or ``hotspots/``) is emptied of the files the analysis
    had written and keeps only ``regions.json`` with ``status: failed`` and the ``reason`` (no tab in the report).
    Returns the reason, for the recording's notes."""

    reason = (f"The {analysis} analysis failed ({type(error).__name__}: {error}); "
              "the results of the whole ROI are not affected.")
    folder = Path(folder)
    if folder.is_dir():
        for path in folder.iterdir():
            if path.is_file():
                path.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    info: dict[str, object] = {"analysis": analysis, "status": "failed", "reason": reason, "regions": []}
    if choice is not None:
        info["reference_choice"] = dict(choice)
    (folder / "regions.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    return reason


FILES = {
    "report.html": "the page of the recording",
    "roi.png": "the ROI (cyan) and background region (yellow dashed) over the reference image",
    "trace.png": "the measured traces, stacked on one time axis, with the beats",
    "average_beat.png": "the average beat of each channel with its 50/75/90 % levels, a display aid",
    "trace.csv": "frame, time_ms and, per channel, <channel>_raw, <channel>_background, <channel>_signal",
    "beats.csv": "one row per beat and channel: cycle, landmarks, every per-beat metric with its status and reason",
    "summary.csv": "one row per channel: counts, medians, rhythm and signal quality",
    "summary.json": "provenance: input, settings, ROI, window, pulses, warnings, parameters, versions, hashes",
}
# Keys of a channel's in-memory summary written to summary.csv rather than to summary.json.
IN_SUMMARY_CSV = ("counts", "rhythm_class", "snr", "medians")
# Keys shared by every channel, written once at the top of summary.json.
SHARED = ("input", "format", "series", "roles", "dt_ms", "frame_rate_hz", "um_per_px", "transientkit_version",
          "created")


def write_tables(out: Path, recording: Recording, outputs: Mapping[str, ChannelOutput],
                 warnings: list[str]) -> pd.DataFrame:
    """``trace.csv``, ``beats.csv``, ``summary.csv`` and ``summary.json`` of a video (see ``video_tables``).

    Returns the ``beats.csv`` table."""

    from . import video_tables as T

    T.trace_table([(o.name, o.trace) for o in outputs.values()], recording.dt_ms).to_csv(out / "trace.csv",
                                                                                        index=False)
    beats, tolerance = T.beats_table([(o.name, o.kind, o.result, o.summary["primary_metric"])
                                      for o in outputs.values()])
    beats.to_csv(out / "beats.csv", index=False)
    rows = [T.summary_row(o.name, o.kind, o.result, o.summary["primary_metric"][:-2], o.summary["medians"])
            for o in outputs.values()]
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    first = next(iter(outputs.values()), None)
    shared = {key: first.summary[key] for key in SHARED} if first is not None else {}
    channels = {}
    for o in outputs.values():
        entry = {k: v for k, v in o.summary.items() if k not in SHARED and k not in IN_SUMMARY_CSV and k != "channel"}
        entry["warnings"] = [w for w in o.summary["warnings"] if w not in warnings]
        metrics = o.result.beat_metrics
        entry["units"] = dict(zip(metrics.metric_name, metrics.unit)) if len(metrics) else {}
        channels[o.name] = entry
    summary = {**shared, "warnings": list(warnings),
               "cycles": {"rule": T.CYCLE_RULE, "tolerance_ms": tolerance,
                          "reference_channel": first.name if first is not None else None},
               "files": FILES, "channels": channels}
    (out / "summary.json").write_text(json.dumps(_json_safe(summary), indent=1) + "\n", encoding="utf-8")
    return beats


def _left_out_beats(metrics, *, amplitude_rule: bool) -> set[int]:
    """Beats not measured: those left out by the unpaced amplitude rule only, or those left out for any other reason."""

    from .measurements import LOW_RELATIVE_AMPLITUDE

    if not len(metrics) or "measurement_status" not in metrics:
        return set()
    rows = metrics[metrics.measurement_status.eq("not_measured")]
    other = set(rows.loc[rows.measurement_reason.ne(LOW_RELATIVE_AMPLITUDE), "beat_index"].astype(int))
    if not amplitude_rule:
        return other
    return set(rows.loc[rows.measurement_reason.eq(LOW_RELATIVE_AMPLITUDE), "beat_index"].astype(int)) - other


def amplitude_rule_notes(result: VideoResult) -> list[str]:
    """Informational notes (they never change a batch status): beats left out by the unpaced amplitude rule."""

    notes: list[str] = []
    for output in result.channels.values():
        n = len(_left_out_beats(output.result.beat_metrics, amplitude_rule=True))
        if n:
            notes.append(f"{output.name} ({output.kind}): {n} small beat{'s' if n != 1 else ''} left out by the "
                         "amplitude rule (see report).")
    return notes


def attention_items(result: VideoResult) -> list[str]:
    """Plain-words points of a finished analysis that need the user's attention (empty: nothing to check).

    Only these count: beats excluded from the measurements (except those left out by the unpaced amplitude
    rule, see ``amplitude_rule_notes``), beats that do not match the stimulus pulses, few beats, and an
    automatic full-frame ROI because no channel was a reference. Every other note is in the report.
    """

    items: list[str] = []
    full_frame: list[str] = []
    for output in result.channels.values():
        label = f"{output.name} ({output.kind})"
        s = output.summary
        events = int(s["counts"]["events"])
        expected = s["pulses"]["in_window"]
        metrics = output.result.beat_metrics
        excluded = len(_left_out_beats(metrics, amplitude_rule=False))
        if events < 3:
            items.append(f"{label}: only {events} beat{'s' if events != 1 else ''} detected. Check the ROI and, "
                         "without stimulus pulses, give an analysis window covering only the beating part.")
        elif expected and events != expected:
            items.append(f"{label}: {events} beats detected for {expected} stimulus pulses.")
        if excluded:
            items.append(f"{label}: {excluded} of {events} beats were left out of the measurements "
                         "(the reasons are in the report).")
        if "no reference channel" in str(s["roi"].get("obtained", "")):
            full_frame.append(output.name)
    if full_frame:
        items.append(f"{', '.join(full_frame)}: no transmission / reference image of the same size, so the ROI is "
                     "the full frame. Check that this is what you want; with a reference channel the ROI follows "
                     "the preparation.")
    items.extend(getattr(result, "region_errors", {}).values())
    return items
