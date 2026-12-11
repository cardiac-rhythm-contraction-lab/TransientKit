"""Region analyses of a study (optional): layers and hotspots in the series folders, as in single-video mode.

They are asked for in ``experiment.yaml`` under ``regions`` (or with ``analyze_study(regions=...)``)::

    regions:
      layers: concentric        # off | concentric | parallel
      n_layers: 5               # 2 to 10
      edge_exclusion_um: 10     # concentric layers
      direction: long_axis      # parallel bands: long_axis | manual (then angle_deg)
      angle_deg: null
      hotspots: true

Only series read from a video get regions (a trace file has no pixels); the regions are measured on the channels
read from the video file of the series' first video channel (voltage first). Each series folder then holds
``layers/`` and ``hotspots/`` exactly as a single-video results folder (``docs/outputs.md``), and its page has the
Layers and Hotspots tabs. The region tables use the frame clock of the video (frame 0 at 0 ms); the whole-ROI rows
are measured with the study's own settings (pulses, window, beat exclusions, rhythm override, frequency).

Hotspots are defined once per preparation (D-053): the ``preparation`` column of ``samples.csv``. The reference is
by default the preparation's first recording read from a video, in ``samples.csv`` order; an optional ``reference``
column (yes/true on one recording of the preparation) chooses another. The reference is analysed first; the other
recordings of the preparation get its H1 and H2 moved by the translation that best aligns the images. A reference
that gives no hotspots (none found, not a video, or it could not be analysed) gives none to the others: their
``regions.json`` says why under ``reason``. The choice is written in each ``hotspots/regions.json``
(``reference_choice``) and in ``audit.json`` (``regions``). No statistics are computed on the regions.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping

import numpy as np

from .design import Study, StudyError

REGION_KEYS = ("layers", "n_layers", "edge_exclusion_um", "direction", "angle_deg", "hotspots")
YES = ("yes", "true", "y", "1")
NO = ("", "no", "false", "n", "0")


def region_settings(given: Mapping | None):
    """``video.RegionOptions`` of the ``regions`` mapping of ``experiment.yaml`` (``None`` when absent or all off)."""

    from ..video import region_options

    if given is None:
        return None
    if not isinstance(given, Mapping):
        raise StudyError("experiment.yaml: 'regions' must be a mapping (layers, n_layers, edge_exclusion_um, "
                         "direction, angle_deg, hotspots)")
    unknown = sorted(set(given) - set(REGION_KEYS))
    if unknown:
        raise StudyError(f"experiment.yaml: unknown keys in 'regions': {unknown} (known: {', '.join(REGION_KEYS)})")
    try:
        options = region_options(**{k: v for k, v in given.items() if v is not None or k == "angle_deg"})
    except (ValueError, RuntimeError) as error:
        raise StudyError(f"experiment.yaml, regions: {error}") from None
    return options if options.any else None


def reference_marks(values: Mapping[str, list[str]]) -> dict[str, bool]:
    """``{recording: marked}`` from the ``reference`` column (``values``: the column's values per recording)."""

    marks: dict[str, bool] = {}
    for recording, texts in values.items():
        seen = {str(t).strip().casefold() for t in texts}
        bad = sorted(t for t in seen if t not in YES + NO)
        if bad:
            raise StudyError(f"samples.csv: reference '{bad[0]}' of {recording} must be yes/true or blank/no")
        flags = {t in YES for t in seen}
        if len(flags) > 1:
            raise StudyError(f"samples.csv: the channels of {recording} disagree on the reference column")
        marks[recording] = flags.pop()
    return marks


def reference_choices(study: Study, video_recordings: set[str]) -> dict[str, dict]:
    """``{preparation: {preparation, reference_series, source}}``: the reference recording of every preparation."""

    order: dict[str, list[str]] = {}
    for row in study.samples.to_dict("records"):
        recordings = order.setdefault(row["preparation"], [])
        if row["recording"] not in recordings:
            recordings.append(row["recording"])
    out = {}
    for preparation, recordings in order.items():
        marked = [r for r in recordings if study.reference_marks.get(r)]
        if len(marked) > 1:
            raise StudyError(f"samples.csv: preparation {preparation} has more than one reference ({marked})")
        if marked:
            out[preparation] = {"preparation": preparation, "reference_series": marked[0], "source": "samples.csv"}
            continue
        videos = [r for r in recordings if r in video_recordings]
        if videos:
            out[preparation] = {"preparation": preparation, "reference_series": videos[0], "source": "default"}
    return out


def _order(study: Study, choices: Mapping[str, dict]) -> list[str]:
    """Recordings in ``samples.csv`` order, the reference of a preparation before its other recordings."""

    order: list[str] = []
    for row in study.samples.to_dict("records"):
        recording = row["recording"]
        reference = (choices.get(row["preparation"]) or {}).get("reference_series")
        for name in (reference, recording):
            if name and name not in order and name in set(study.samples.recording):
                order.append(name)
    return order


def write_regions(study: Study, root: Path, folders: Mapping[str, str], traces: list, extracted: dict, regions, *,
                  config=None, progress: Callable[[str], None] | None = None) -> dict[str, dict]:
    """Write ``layers/`` and ``hotspots/`` in the folder of every series read from a video. ``folders``:
    ``{recording: series folder name}`` under ``root``. Returns, per recording, what was done (for ``audit.json``):
    ``folders``, ``channels``, ``notes``, ``hotspots`` (the reference choice and what was found), ``error``."""

    say = progress or (lambda message: None)
    videos = {key[1] for key in extracted if isinstance(key, tuple) and len(key) == 3 and key[0] == "roi"}
    choices = reference_choices(study, videos) if regions.hotspots else {}
    preparation_of = dict(zip(study.samples.recording, study.samples.preparation))
    moved_from: dict[str, object] = {}
    done: dict[str, dict] = {}
    by_key = {t.key: t for t in traces}
    recordings = _order(study, choices)
    for n, recording in enumerate(recordings, 1):
        preparation = preparation_of[recording]
        choice = choices.get(preparation)
        role = "reference" if choice and choice["reference_series"] == recording else "moved"
        record: dict[str, object] = {"preparation": preparation, "folders": [], "notes": []}
        if regions.hotspots and choice:
            record["hotspots"] = {**choice, "role": role}
        if recording not in videos:
            record["notes"].append("not read from a video: no regions")
            if role == "reference" and choice:
                moved_from[preparation] = f"the reference recording {recording} is not read from a video"
            done[recording] = record
            continue
        say(f"Regions {n} of {len(recordings)}: {recording} ...")
        (root / folders[recording]).mkdir(parents=True, exist_ok=True)
        try:
            hot = _series_regions(study, root / folders[recording], recording, by_key, extracted, regions, config,
                                  record, choice, role, moved_from.get(preparation))
        except Exception as error:  # recorded in audit.json; the study goes on
            record["error"] = f"{type(error).__name__}: {error}"
            hot = None
        if record.get("hotspots") is not None:
            info = hot.info if hot is not None else {}
            record["hotspots"].update(found=", ".join(r["label"] for r in info.get("regions") or []),
                                      reason=info.get("reason") or record.get("error") or "",
                                      shift_px=(info.get("reference") or {}).get("shift_px"))
        if role == "reference" and choice:
            moved_from[preparation] = hot.as_reference(series=recording) if hot is not None else (
                f"the reference recording {recording} could not be analysed: {record.get('error') or 'no hotspots'}")
        done[recording] = record
    return done


def _series_regions(study: Study, folder: Path, recording: str, by_key: Mapping, extracted: dict, regions, config,
                    record: dict, choice: dict | None, role: str, reference):
    from ..api import measure_trace
    from ..readers import open_recording
    from ..regions.layers import analyze_layers
    from ..video import _metric_medians, hotspots_module, region_failed
    from .measure import beat_exclusions, pulse_times

    samples = {s["channel"]: s for s in study.samples.to_dict("records") if s["recording"] == recording}
    channels = [c for c in study.channels if c in samples and ("roi", recording, c) in extracted
                and (recording, c, "") in by_key]
    if not channels:
        raise ValueError("no channel of this series was read from a video")
    file = samples[channels[0]]["file"]
    other = [c for c in channels if samples[c]["file"] != file]
    for c in other:
        record["notes"].append(f"{c}: read from another video file ({samples[c]['file']}); not measured in the regions")
    channels = [c for c in channels if c not in other]
    record["channels"] = channels
    first = by_key[(recording, channels[0], "")]
    pulses_clock = pulse_times(study).get(recording)
    excluded = beat_exclusions(study)
    video = open_recording(study.folder / file, dt_ms=float(samples[channels[0]]["dt_ms"]) if
                           samples[channels[0]]["dt_ms"] else None)
    try:
        outputs, rois, by_name, references = {}, {}, {}, None
        for c in channels:
            trace = by_key[(recording, c, "")]
            sample = samples[c]
            _, roi, _, name = extracted[("roi", recording, c)]
            by_name[c] = video.channels[name]
            pulses = None if pulses_clock is None else \
                (np.asarray(pulses_clock, float) - trace.anchor_time_ms) + trace.anchor_frame * trace.dt_ms
            nominal = float(sample["frequency_hz"])
            confirmed = float(sample["pacing_frequency_hz"]) if sample["pacing_frequency_hz"] else nominal
            result = measure_trace(trace.values.astype(float), trace.dt_ms, trace.kind, pulses_ms=pulses,
                                   window=(trace.start, trace.end),
                                   reference_events=references if trace.kind == "calcium" else None,
                                   excluded_beats=excluded.get(trace.key),
                                   rhythm_override=trace.rhythm_class_override or None,
                                   confirmed_frequency_hz=confirmed, nominal_frequency_hz=nominal, config=config)
            if trace.kind == "voltage" and references is None:
                references = result.reference
            prefix = "APD" if trace.kind == "voltage" else "CTD"
            primary = study.primary_metric(trace.kind)
            primary = primary if primary[:3] == prefix and primary[3:].isdigit() and len(primary) == 5 else f"{prefix}75"
            outputs[c] = SimpleNamespace(
                name=c, kind=trace.kind, trace=extracted[(recording, c)], result=result,
                summary={"pulses": {"pacing_frequency_hz": confirmed},
                         "window": {"start_frame": trace.start, "end_frame": trace.end},
                         "primary_metric": primary, "medians": _metric_medians(result, prefix)})
            rois[c] = roi
        wrapper = SimpleNamespace(channels=by_name, um_per_px=video.um_per_px, dt_ms=video.dt_ms, stem=recording)
        pulses = None if pulses_clock is None else \
            (np.asarray(pulses_clock, float) - first.anchor_time_ms) + first.anchor_frame * first.dt_ms
        if regions.layers != "off":
            try:
                analyze_layers(folder, wrapper, outputs, rois, pulses_ms=pulses, config=config,
                               geometry=regions.layers, n_layers=regions.n_layers,
                               edge_exclusion_um=regions.edge_exclusion_um, direction=regions.direction,
                               angle_deg=regions.angle_deg)
                record["folders"].append("layers")
            except Exception as error:  # the recording's own results stand; the reason is in regions.json
                record["notes"].append(region_failed(folder / "layers", "layers", error))
        hot = None
        if regions.hotspots:
            kwargs: dict[str, object] = {}
            if record.get("hotspots") is not None:
                kwargs["choice"] = {k: record["hotspots"][k] for k in ("preparation", "reference_series", "source",
                                                                       "role")}
            if role == "moved" and choice:
                kwargs["reference"] = _moved_reference(reference, choice, rois[channels[0]].mask.shape)
            try:
                hot = hotspots_module().analyze_hotspots(folder, wrapper, outputs, rois, pulses_ms=pulses,
                                                         config=config, align="outline", **kwargs)
                record["folders"].append("hotspots")
            except Exception as error:  # as layers
                record["error"] = region_failed(folder / "hotspots", "hotspots", error, choice=kwargs.get("choice"))
                record["notes"].append(record["error"])
        return hot
    finally:
        video.close()


def _moved_reference(reference, choice: Mapping, shape: tuple[int, int]):
    """The reference to move onto a recording: the reference's hotspots, or an empty one that says why."""

    from ..regions.hotspots import HotspotReference

    series = str(choice["reference_series"])
    if reference is None:
        reference = f"the reference recording {series} was not analysed"
    if isinstance(reference, str):
        return HotspotReference(np.zeros(shape, np.int16), np.zeros((0, 0)), series, None, 1, {"reason": reference})
    return reference
