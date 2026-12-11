"""The ``hotspots/`` folder of a recording: the two areas of highest activity, H1 and H2, measured on the beats of
the whole ROI.

The method is the organoid's (``Organoids/scripts/hotspots.py``, ``reference_areas``), on the measured image (binned
when the recording is analysed with 2x2 binning):

1. activity map (``activity_map``): dF/F0 (%) of the mean beat per pixel of the map channel (the voltage channel),
   from the beats of the whole ROI: peak = mean of the 3 frames centred on each beat's event frame, baseline = mean
   of the frames from ``round(-290 ms / dt)`` to ``round(-110 ms / dt)`` before it (frames -8 to -3 at 27.5 fps,
   the organoid's voltage window), each averaged over the beats; map = G(peak - baseline) / max(G(baseline), 0.2)
   x 100, with G a Gaussian of sigma 10 um. The frames are the raw frames (no background subtracted);
2. threshold = Otsu of the map values inside the ROI (``skimage.filters.threshold_otsu``);
3. the pixels above it, opened with a disk of radius round(15 um / pixel) (erosion with the image border counted as
   inside, then dilation: ``skimage.morphology.binary_opening``), holes filled;
4. connected components (8-connected) of at least 0.01 mm2, ranked by their mean map value; the top two are H1, H2.
   Naming rule (D-058): H1 is the more active of the two, unless their mean map values differ by less than
   ``near_equal_activity`` (5 %, relative: |a1 - a2| / max(a1, a2) < 0.05), then H1 is the larger one by area (equal
   areas keep the activity order). ``regions.json`` records which rule named them under ``ranking``;
5. each outline smoothed: Gaussian (sigma 20 um) of the area re-thresholded at 0.5, holes filled, clipped to the ROI,
   largest piece kept.

The two smoothed areas are found independently, as in the organoid; in ``labels.npy`` a pixel of both is given to
H1 (``regions.json`` counts such pixels). With fewer than two components the areas that exist are written and
``regions.json`` says why under ``reason``.

With a ``reference`` (``HotspotReference``: the labels and the image of a reference series, e.g. from a previous
``hotspots/`` folder, ``load_reference``), the hotspots are not searched: the reference areas are moved onto this
recording by the translation that best aligns the reference image with this recording's image
(``reference_shift``: phase cross-correlation, whole pixels of the full-resolution images, as the organoid's
``shift_for``), applied on the measured image (``shifted_labels``: the shift divided by the binning, nearest pixel,
as the organoid's ``shifted``).

Measurement and tables are those of the layers (``regions.layers``): same region traces, beat rule, ``F0``,
``amplitude_counts``, ``dF_F0_pct``, and the same ``trace.csv``/``beats.csv``/``summary.csv`` writers. Nothing of the
main results folder is changed.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .. import __version__
from ..roi import Roi, bin_frames, bin_mask
from .layers import (BEAT_RULE, F0_RULE, UNITS, RegionChannel, _json_safe, _roi_of, layer_beats, layer_summary,
                     layer_traces, measure_channels, write_traces_png)
from .measure import expand_labels

FOLDER = "hotspots"
FILES = {
    "hotspots.png": "the activity map (dF/F0 of the mean beat per pixel) inside the ROI with H1 and H2 outlined",
    "traces.png": "the trace of the whole ROI, H1 and H2 stacked on one time axis",
    "labels.npy": "int16 image, the frame shape of the ROI: 0 = no hotspot, 1 = H1, 2 = H2",
    "trace.csv": "frame, time_ms, then <channel>__<region>: the measured trace of the whole ROI, H1 and H2",
    "beats.csv": ("region, the columns of the main beats.csv, F0, amplitude_counts and dF_F0_pct; whole (the main rows) "
                  "then H1, H2"),
    "summary.csv": "region, area_um2, n_px, the columns of the main summary.csv, dF_F0_pct_median and dF_F0_pct_n",
    "regions.json": "the map, threshold, parameters, the regions, the reference and its shift, notes and version",
}
# The organoid's parameters (scripts/hotspots.py and regions_figure.activity_map).
PARAMETERS = {
    "map_smoothing_um": 10.0,
    "map_peak_frames": 3,
    "map_baseline_window_ms": [-290.0, -110.0],
    "map_baseline_floor": 0.2,
    "opening_um": 15.0,
    "min_area_mm2": 0.01,
    "outline_smoothing_um": 20.0,
    "n_hotspots": 2,
    "near_equal_activity": 0.05,
}
NAMES = ("H1", "H2")
RANK_ACTIVITY = "activity"
RANK_AREA = "area (activity within 5 %)"


# ---------------------------------------------------------------------------------------------------------------
# The method


def baseline_frames(dt_ms: float, window_ms=PARAMETERS["map_baseline_window_ms"]) -> tuple[int, int]:
    """The baseline window ``[lo, hi)`` in frames relative to the event (``(-8, -3)`` at 27.5 fps)."""

    lo, hi = (int(round(float(v) / float(dt_ms))) for v in window_ms)
    if hi <= lo:
        hi = lo + 1
    return lo, hi


def activity_map(channel, event_frames, *, binning: int = 1, um_per_px: float | None, dt_ms: float,
                 smoothing_um: float = PARAMETERS["map_smoothing_um"],
                 baseline_floor: float = PARAMETERS["map_baseline_floor"]) -> tuple[np.ndarray, int]:
    """dF/F0 (%) of the mean beat per pixel of the measured image (binned when ``binning`` = 2, each pixel the mean
    of its 2x2 block), from the beats at ``event_frames`` (see the module doc). Returns ``(map, n_beats used)``.
    A beat is used when its baseline window starts at frame 0 or later and its peak frames are inside the video."""

    lo, hi = baseline_frames(dt_ms)
    n = channel.n_frames
    events = [int(e) for e in np.asarray(event_frames, dtype=float) if np.isfinite(e)]
    events = [e for e in events if e + lo >= 0 and e + 2 < n]
    if not events:
        raise ValueError("no beat with a complete baseline window and peak for the activity map")
    scale = 4.0 if binning == 2 else 1.0

    def frames(start, stop):
        return bin_frames(channel.frames(start, stop), binning).astype(np.float64) / scale

    base = None
    peak = None
    for e in events:
        b = frames(e + lo, e + hi).mean(axis=0)
        p = frames(e - 1, e + 2).mean(axis=0)
        base = b if base is None else base + b
        peak = p if peak is None else peak + p
    base /= len(events)
    peak /= len(events)
    sigma = smoothing_um / (float(um_per_px) * binning) if um_per_px else 1.0
    out = ndi.gaussian_filter(peak - base, sigma) / np.maximum(ndi.gaussian_filter(base, sigma), baseline_floor) * 100
    return out, len(events)


def binary_opening(image: np.ndarray, radius: int) -> np.ndarray:
    """``skimage.morphology.binary_opening`` with a disk (deprecated in skimage 0.26): erosion with the image border
    counted as inside, then dilation."""

    from skimage.morphology import disk

    footprint = disk(radius).astype(bool)
    eroded = ndi.binary_erosion(image, structure=footprint, border_value=True)
    return ndi.binary_dilation(eroded, structure=footprint, border_value=False)


def smooth_outline(area: np.ndarray, mask: np.ndarray, pixel_um: float,
                   smoothing_um: float = PARAMETERS["outline_smoothing_um"]) -> np.ndarray:
    """The organoid's ``smooth_outline``: Gaussian blur of the area re-thresholded at 0.5, holes filled, clipped to the
    ROI, largest piece kept."""

    from skimage import measure

    smooth = ndi.gaussian_filter(area.astype(float), smoothing_um / pixel_um) > 0.5
    smooth = ndi.binary_fill_holes(smooth) & mask
    lab = measure.label(smooth)
    return lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1 if lab.max() else smooth


@dataclass
class HotspotSearch:
    """The hotspots found on one map (measured image). ``areas``: the smoothed areas, H1 first (0 to 2);
    ``threshold``: the Otsu threshold; ``components``: every component above the threshold after the opening, as
    ``(mean map value, area_mm2, kept)``, ranked; ``reason``: why fewer than two areas, else ``None``;
    ``ranking``: with two candidates, how H1/H2 were named (``rule``: ``RANK_ACTIVITY`` or ``RANK_AREA``, the two
    mean map values in the order H1, H2 and the relative difference), else ``None``."""

    areas: list[np.ndarray]
    threshold: float | None
    components: list[dict[str, object]]
    reason: str | None
    ranking: dict[str, object] | None = None


def find_hotspots(amap: np.ndarray, mask: np.ndarray, pixel_um: float, *,
                  opening_um: float = PARAMETERS["opening_um"], min_area_mm2: float = PARAMETERS["min_area_mm2"],
                  smoothing_um: float = PARAMETERS["outline_smoothing_um"],
                  n_hotspots: int = PARAMETERS["n_hotspots"],
                  near_equal_activity: float = PARAMETERS["near_equal_activity"]) -> HotspotSearch:
    """Steps 2-5 of the module doc on the activity map ``amap`` inside ``mask`` (both on the measured image, pixel
    ``pixel_um`` micrometres)."""

    from skimage import filters, measure

    mask = np.asarray(mask, dtype=bool)
    amap = np.asarray(amap, dtype=float)
    values = amap[mask & np.isfinite(amap)]
    if len(values) < 2 or np.ptp(values) == 0:
        return HotspotSearch([], None, [], "the activity map is flat inside the ROI (no threshold)")
    threshold = float(filters.threshold_otsu(values))
    hot = mask & (amap > threshold)
    hot = binary_opening(hot, max(1, int(round(opening_um / pixel_um))))
    hot = ndi.binary_fill_holes(hot)
    lab = measure.label(hot)
    comps = []
    for r in measure.regionprops(lab, intensity_image=np.where(np.isfinite(amap), amap, 0.0)):
        comps.append((float(r.intensity_mean), int(r.label), float(r.area * pixel_um ** 2 / 1e6)))
    comps.sort(reverse=True)
    kept = [c for c in comps if c[2] >= min_area_mm2]
    top = kept[:n_hotspots]
    ranking = None
    if len(top) == 2:
        a1, a2 = top[0][0], top[1][0]
        top_value = max(a1, a2)
        relative = abs(a1 - a2) / top_value if top_value > 0 else 0.0
        by_area = relative < near_equal_activity and top[1][2] > top[0][2]
        if by_area:
            top = [top[1], top[0]]
        ranking = {"rule": RANK_AREA if relative < near_equal_activity else RANK_ACTIVITY,
                   "mean_map_values": [top[0][0], top[1][0]], "relative_difference": float(relative),
                   "near_equal_activity": float(near_equal_activity)}
    areas = [smooth_outline(lab == c[1], mask, pixel_um, smoothing_um) for c in top]
    areas = [a for a in areas if a.any()]
    top_labels = {c[1] for c in top}
    components = [{"mean_map_value": c[0], "area_mm2": c[2], "kept": c[1] in top_labels} for c in comps]
    reason = None
    if len(areas) < n_hotspots:
        small = len(comps) - len(kept)
        reason = (f"{len(kept)} area(s) of at least {min_area_mm2:g} mm2 above the Otsu threshold "
                  f"({threshold:.3g} % dF/F0) after the {opening_um:g} um opening"
                  + (f"; {small} smaller area(s) left out" if small else "")
                  + f": {n_hotspots - len(areas)} hotspot(s) missing")
    return HotspotSearch(areas, threshold, components, reason, ranking)


def area_labels(areas: list[np.ndarray], shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    """int16 label image of the areas (k = Hk); a pixel of several areas goes to the first. Returns
    ``(labels, overlapping pixels)``."""

    labels = np.zeros(shape, dtype=np.int16)
    for k in range(len(areas), 0, -1):
        labels[np.asarray(areas[k - 1], bool)] = k
    overlap = int((np.sum([np.asarray(a, bool) for a in areas], axis=0) > 1).sum()) if len(areas) > 1 else 0
    return labels, overlap


# ---------------------------------------------------------------------------------------------------------------
# The reference shift


def reference_shift(reference_image: np.ndarray, image: np.ndarray) -> tuple[tuple[int, int], float]:
    """The translation ``(dy, dx)`` in whole pixels that moves ``reference_image`` onto ``image`` (phase
    cross-correlation, ``skimage.registration.phase_cross_correlation(image, reference_image)``, as the organoid's
    ``shift_for``), and a score: the correlation of the two images over their overlap after the shift (1 = same)."""

    from skimage.registration import phase_cross_correlation

    reference_image = np.asarray(reference_image, dtype=float)
    image = np.asarray(image, dtype=float)
    if reference_image.shape != image.shape:
        raise ValueError(f"the reference image {reference_image.shape} and the image {image.shape} differ in shape")
    shift, _, _ = phase_cross_correlation(image, reference_image, upsample_factor=1)
    dy, dx = (int(round(float(v))) for v in shift)
    return (dy, dx), overlap_correlation(reference_image, image, (dy, dx))


def overlap_correlation(reference_image: np.ndarray, image: np.ndarray, shift: tuple[int, int]) -> float:
    """Pearson correlation of ``image`` with ``reference_image`` moved by ``shift`` over their overlap."""

    dy, dx = shift
    h, w = image.shape
    if abs(dy) >= h or abs(dx) >= w:
        return float("nan")
    a = image[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
    b = reference_image[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / norm) if norm > 0 else float("nan")


SILHOUETTE_SIGMA_PX = 4.0
ZOOM_TOLERANCE = 0.01  # pixel sizes within 1 % are the same zoom


def silhouette(image: np.ndarray) -> np.ndarray:
    """The organoid's outline from an image when there is no object mask: Gaussian σ = 4 px, above the image's
    median, holes filled (D-055). The median splits the frame in two halves of equal area, so the outline is that of
    the brighter half: the organoid in a full view of it."""

    smooth = ndi.gaussian_filter(np.asarray(image, dtype=float), SILHOUETTE_SIGMA_PX)
    return ndi.binary_fill_holes(smooth > np.median(smooth))


def outline_shift(reference_mask: np.ndarray, mask: np.ndarray) -> tuple[tuple[int, int], float]:
    """The translation ``(dy, dx)`` in whole pixels that best overlaps the outline ``reference_mask`` with ``mask``
    (plain cross-correlation of the two binary masks, zero-padded: no wrap-around), and the overlap after the shift
    as a Dice coefficient (1 = the same outline) (D-055)."""

    a = np.asarray(mask, dtype=bool)
    b = np.asarray(reference_mask, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"the reference outline {b.shape} and the outline {a.shape} differ in shape")
    total = int(a.sum()) + int(b.sum())
    if not a.any() or not b.any():
        return (0, 0), float("nan")
    h, w = a.shape
    size = (2 * h, 2 * w)
    corr = np.fft.irfft2(np.fft.rfft2(a.astype(float), size) * np.conj(np.fft.rfft2(b.astype(float), size)), size)
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = int(iy) - size[0] if iy >= h else int(iy)
    dx = int(ix) - size[1] if ix >= w else int(ix)
    moved = np.zeros_like(b)
    moved[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = b[max(-dy, 0):h + min(-dy, 0),
                                                                    max(-dx, 0):w + min(-dx, 0)]
    return (dy, dx), float(2.0 * (moved & a).sum() / total)


def object_outline(roi_mask: np.ndarray, image_source: Callable[[], np.ndarray]) -> tuple[np.ndarray, str]:
    """The outline used for the alignment: the ROI mask when it outlines an object (less than 99 % of the frame),
    else the silhouette of ``image_source()``. Returns the outline and how it was made."""

    mask = np.asarray(roi_mask, dtype=bool)
    if mask.any() and mask.mean() < 0.99:
        return mask, "ROI mask"
    return silhouette(image_source()), "silhouette of the mean image"


def shifted_labels(grid_labels: np.ndarray, shift: tuple[float, float], binning: int = 1) -> np.ndarray:
    """Labels of the measured image moved by ``shift`` (pixels of the full-resolution image): divided by the binning,
    nearest pixel (``scipy.ndimage.shift``, order 0, outside = 0), as the organoid's ``shifted``."""

    moved = (float(shift[0]) / binning, float(shift[1]) / binning)
    return ndi.shift(np.asarray(grid_labels, dtype=np.int16), moved, order=0, mode="constant", cval=0)


@dataclass
class HotspotReference:
    """Hotspots of a reference series to move onto other series of the same preparation.

    ``labels``: full-resolution int16 labels (1 = H1, 2 = H2), the frame shape; ``image``: the full-resolution image
    of the reference series the other series' images are aligned with (``align="image"``: the temporal mean image
    of the map channel; ``align="outline"``, batch and study: the organoid's outline as a 0/1 image); ``series``: a
    name for ``regions.json``; ``threshold``: the reference's threshold (for the record); ``binning``: the binning
    the labels were cut on; ``um_per_px``: the reference's pixel size (a series of another zoom gets no hotspots)."""

    labels: np.ndarray
    image: np.ndarray
    series: str
    threshold: float | None = None
    binning: int = 1
    info: dict = field(default_factory=dict)
    um_per_px: float | None = None


def load_reference(folder: Path | str, image: np.ndarray, series: str | None = None) -> HotspotReference:
    """The ``HotspotReference`` of a previous ``hotspots/`` folder (``labels.npy`` and ``regions.json``) and the image
    of its recording (the temporal mean image of its map channel, ``Channel.mean_image()``: the folder does not keep
    it). ``series`` defaults to the name of the results folder that holds ``folder``."""

    folder = Path(folder)
    labels = np.load(folder / "labels.npy")
    info = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
    if info.get("analysis") != "hotspots":
        raise ValueError(f"{folder} is not a hotspots folder")
    image = np.asarray(image, dtype=float)
    if image.shape != labels.shape:
        raise ValueError(f"the image {image.shape} is not the frame shape of the labels {labels.shape}")
    return HotspotReference(labels.astype(np.int16), image, series or folder.parent.name,
                            info.get("threshold"), int(info.get("binning") or 1), info, info.get("um_per_px"))


# ---------------------------------------------------------------------------------------------------------------
# The analysis


@dataclass
class HotspotMap:
    """The hotspots on the measured image. ``grid``: int16 labels of the measured image; ``labels``: full resolution;
    ``regions``: per hotspot ``label``, ``n_px`` (pixels of the measured image), ``area_um2``, ``mean_map_value``;
    ``map``: the activity map of this recording (measured image)."""

    grid: np.ndarray
    labels: np.ndarray
    regions: list[dict[str, object]]
    map: np.ndarray
    um_per_px: float | None
    binning: int


@dataclass
class HotspotsResult:
    directory: Path
    hotspots: HotspotMap
    channels: list[str]
    measured: dict[tuple[str, str], RegionChannel]
    beats: pd.DataFrame
    summary: pd.DataFrame
    image: np.ndarray
    info: dict
    notes: list[str] = field(default_factory=list)

    def as_reference(self, series: str | None = None) -> HotspotReference:
        """These hotspots as the reference of other series of the same preparation."""

        return HotspotReference(self.hotspots.labels.copy(), self.image, series or self.directory.parent.name,
                                self.info.get("threshold"), self.hotspots.binning, self.info, self.hotspots.um_per_px)


def _um_text(um) -> str:
    return "unknown pixel size" if not um else f"{float(um):.4g} µm/px"


def _map_channel(outputs: Mapping[str, object], channels: list[str]) -> tuple[str, str | None]:
    for name in channels:
        if str(outputs[name].kind).lower() == "voltage":
            return name, None
    return channels[0], (f"no voltage channel: the activity map is of {channels[0]} ({outputs[channels[0]].kind})")


def _event_frames(result) -> np.ndarray:
    if result is None or not len(result.beats):
        return np.array([], dtype=float)
    return pd.to_numeric(result.beats.event_frame_trace, errors="coerce").dropna().to_numpy(float)


def analyze_hotspots(
    out_dir: Path | str,
    recording,
    outputs: Mapping[str, object],
    rois: Mapping[str, Roi] | Roi,
    *,
    pulses_ms: np.ndarray | None = None,
    config: Mapping | str | Path | None = None,
    reference: HotspotReference | None = None,
    image: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    choice: Mapping[str, object] | None = None,
    align: str = "image",
) -> HotspotsResult:
    """Find (or, with ``reference``, move) H1 and H2, measure them on every measured channel and write
    ``<out_dir>/hotspots/``.

    ``outputs``, ``rois``, ``pulses_ms`` and ``config``: as for ``regions.analyze_layers``. ``reference``: hotspots
    of a reference series (``load_reference`` or ``HotspotsResult.as_reference``); ``None`` = found on this
    recording. ``image``: the full-resolution image of this recording aligned with the reference image (default:
    the temporal mean image of the map channel, ``Channel.mean_image()``); it is kept in the result
    (``as_reference``). ``choice`` (batch and study modes): the reference series of the preparation and how it was
    chosen, written as ``reference_choice`` in ``regions.json`` (absent when ``None``). ``align``: ``"image"``
    (phase correlation of the images) or ``"outline"`` (batch and study, D-055: the cross-correlation of the
    organoid outlines, ``object_outline``; the outline is kept as the result's image and its overlap with the moved
    reference outline is written as ``outline_dice``).

    A series whose pixel size differs from the reference's by more than 1 %, or whose frame shape differs, gets no
    hotspots: ``reason`` = "different zoom or frame from the reference <series>".

    A reference without hotspots (``labels`` all 0, e.g. a reference series that could not be analysed, with the why
    in ``info["reason"]``) moves nothing: no shift is computed and ``reason`` says why."""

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
            notes.append(f"{name}: its ROI differs from the ROI of {names[0]}; the hotspots are found on the ROI of "
                         f"{names[0]} only, so {name} is not measured here.")
    binning = int(first.trace.binning)
    um = recording.um_per_px
    dt_ms = float(recording.dt_ms)
    pixel_um = None if um is None else float(um) * binning
    map_name, note = _map_channel(outputs, channels)
    if note:
        notes.append(note)
    map_channel = recording.channels[map_name]
    if align not in ("image", "outline"):
        raise ValueError(f"align must be 'image' or 'outline', not {align!r}")
    outline_source = None
    if align == "outline":
        def mean_image():
            say(f"Hotspots: mean image of {map_name} (no object mask: its silhouette is the outline) ...")
            return map_channel.mean_image()

        outline, outline_source = object_outline(roi.mask, mean_image if image is None else lambda: image)
        image = outline.astype(float)
    elif image is None:
        say(f"Hotspots: mean image of {map_name} ...")
        image = map_channel.mean_image()
    image = np.asarray(image, dtype=float)
    grid_mask = bin_mask(roi.mask, binning)
    say(f"Hotspots: activity map of {map_name} ...")
    amap, n_map_beats = activity_map(map_channel, _event_frames(outputs[map_name].result), binning=binning,
                                     um_per_px=um, dt_ms=dt_ms)
    if pixel_um is None:
        notes.append("no pixel size: the micrometre parameters are taken as pixels of the measured image")
    pixel = pixel_um if pixel_um is not None else 1.0
    reason = None
    shift_info = None
    ranking = None
    if reference is None:
        search = find_hotspots(amap, grid_mask, pixel)
        ranking = search.ranking
        threshold = search.threshold
        grid, overlap = area_labels(search.areas, grid_mask.shape)
        reason = search.reason
        components = search.components
    elif not np.asarray(reference.labels).any():
        grid, overlap, threshold, components = np.zeros(grid_mask.shape, np.int16), 0, reference.threshold, []
        shift_info = {"series": reference.series, "shift_px": None, "score": None, "shift_measured_px": None}
        reason = "the reference has no hotspot" + (f" ({reference.info['reason']})" if reference.info.get("reason")
                                                   else "")
    elif tuple(reference.labels.shape) != tuple(roi.mask.shape) or (
            reference.um_per_px and um and abs(float(um) / float(reference.um_per_px) - 1.0) > ZOOM_TOLERANCE):
        grid, overlap, threshold, components = np.zeros(grid_mask.shape, np.int16), 0, reference.threshold, []
        shift_info = {"series": reference.series, "shift_px": None, "score": None, "shift_measured_px": None}
        reason = f"different zoom or frame from the reference {reference.series}"
        notes.append(f"the reference {reference.series}: {reference.labels.shape[1]} x {reference.labels.shape[0]} px"
                     f" at {_um_text(reference.um_per_px)}; this series: {roi.mask.shape[1]} x {roi.mask.shape[0]} px"
                     f" at {_um_text(um)}")
    else:
        if align == "outline":
            (dy, dx), score = outline_shift(np.asarray(reference.image) > 0.5, image > 0.5)
        else:
            (dy, dx), score = reference_shift(reference.image, image)
        ref_grid = reference.labels[::binning, ::binning][:grid_mask.shape[0], :grid_mask.shape[1]] \
            if binning == 2 else reference.labels
        if binning == 2 and not np.array_equal(expand_labels(ref_grid, roi.mask.shape, 2), reference.labels):
            ref_grid = np.zeros(grid_mask.shape, np.int16)
            for k in (1, 2):
                ref_grid[bin_mask(reference.labels == k, 2)] = k
        grid = shifted_labels(ref_grid, (dy, dx), binning)
        overlap = 0
        threshold = reference.threshold
        components = []
        ranking = reference.info.get("ranking")  # the names come from the reference only
        shift_info = {"series": reference.series, "shift_px": [dy, dx], "score": score,
                      "shift_measured_px": [dy / binning, dx / binning]}
        if align == "outline":
            shift_info.update(alignment="outline", outline=outline_source, outline_dice=score)
        found = sorted(int(k) for k in np.unique(grid) if k)
        present = sorted(int(k) for k in np.unique(reference.labels) if k)
        missing = [f"H{k}" for k in (1, 2) if k not in found]
        if missing:
            lost = [h for h in missing if int(h[1:]) in present]
            reason = ("the reference has " + (", ".join(f"H{k}" for k in present) or "no hotspot")
                      + (f"; {', '.join(lost)} moved outside the image by the shift" if lost else ""))
            if reference.info.get("reason"):
                reason += f" ({reference.info['reason']})"
        outside = int(((grid > 0) & ~grid_mask).sum())
        if outside:
            notes.append(f"{outside} hotspot pixels of the measured image fall outside this recording's ROI after "
                         "the shift; they are kept (as in the organoid analysis)")
    labels_full = expand_labels(grid, roi.mask.shape, binning)
    regions = []
    for k, name in enumerate(NAMES, start=1):
        where = grid == k
        if not where.any():
            continue
        n_px = int(where.sum())
        regions.append({"label": name, "n_px": n_px,
                        "area_um2": None if pixel_um is None else float(n_px * pixel_um ** 2),
                        "mean_map_value": float(np.nanmean(amap[where])),
                        **({} if not ranking else {"ranking": ranking["rule"],
                                                   "ranking_mean_map_values": ranking["mean_map_values"]})})
    hotspots = HotspotMap(grid, labels_full, regions, amap, None if um is None else float(um), binning)
    labels = [r["label"] for r in regions]
    measured = measure_channels(recording, outputs, channels, labels_full, labels, binning=binning,
                                pulses_ms=pulses_ms, config=config, notes=notes, say=say, what="Hotspots")
    whole_px = int(grid_mask.sum())
    whole_area = None if pixel_um is None else float(whole_px * pixel_um ** 2)
    info = {
        "analysis": "hotspots", "map": "dF_F0", "map_channel": map_name, "map_beats": n_map_beats,
        "threshold": threshold, "threshold_source": "this recording" if reference is None else "reference",
        "parameters": {**PARAMETERS, "map_baseline_frames": list(baseline_frames(dt_ms))},
        "regions": regions, "reason": reason, "reference": shift_info,
        **({} if choice is None else {"reference_choice": dict(choice)}),
        "ranking": ranking, "components": components, "overlap_px": overlap,
        "whole": {"n_px": whole_px, "area_um2": whole_area},
        "um_per_px": hotspots.um_per_px, "binning": binning, "measured_pixel_um": pixel_um,
        "channels": channels, "beat_rule": BEAT_RULE, "f0_rule": F0_RULE, "units": {**UNITS, "mean_map_value":
                                                                                    "percent dF/F0", "threshold": "percent dF/F0"},
        "notes": list(notes), "files": FILES, "transientkit_version": __version__,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    folder = Path(out_dir) / FOLDER
    say("Hotspots: writing the tables and figures ...")
    beats, summary = write_hotspots(folder, recording, outputs, channels, hotspots, measured, whole_px, whole_area,
                                    info, roi_mask=grid_mask)
    return HotspotsResult(folder, hotspots, channels, measured, beats, summary, image, info, notes)


def write_hotspots(folder: Path, recording, outputs: Mapping[str, object], channels: list[str], hotspots: HotspotMap,
                   measured: Mapping[tuple[str, str], RegionChannel], whole_px: int, whole_area: float | None,
                   info: dict, *, roi_mask: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the ``hotspots/`` folder (``FILES``); returns ``(beats, summary)``."""

    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} exists and is not empty; results are never overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    labels = [r["label"] for r in hotspots.regions]
    dt_ms = float(recording.dt_ms)
    np.save(folder / "labels.npy", hotspots.labels.astype(np.int16))
    layer_traces(outputs, channels, labels, measured, dt_ms).to_csv(folder / "trace.csv", index=False)
    beats = layer_beats(outputs, channels, labels, measured)
    beats.to_csv(folder / "beats.csv", index=False)
    summary = layer_summary(outputs, channels, hotspots, measured, whole_px, whole_area)
    summary.to_csv(folder / "summary.csv", index=False)
    (folder / "regions.json").write_text(json.dumps(_json_safe(info), indent=1) + "\n", encoding="utf-8")
    write_hotspots_png(folder / "hotspots.png", hotspots, roi_mask, info)
    write_traces_png(folder / "traces.png", outputs, channels, labels, measured, dt_ms, colors=HOTSPOT_COLORS)
    return beats, summary


HOTSPOT_COLORS = {"H1": "#CC79A7", "H2": "#E69F00"}  # as the report (region_page.HOTSPOT_COLORS)


def write_hotspots_png(path: Path, hotspots: HotspotMap, roi_mask: np.ndarray, info: Mapping) -> Path:
    from ..figure_style import paper_figure, paper_style, save_png

    amap = np.where(roi_mask, hotspots.map, np.nan)
    height, width = amap.shape
    finite = amap[np.isfinite(amap)]
    top = float(np.nanpercentile(finite, 99)) if len(finite) else 1.0
    with paper_style():
        fig = paper_figure(figsize=(3.9, 3.6 * height / max(width, 1) + 0.4))
        ax = fig.add_axes([0.02, 0.02, 0.8, 0.86])
        image = ax.imshow(amap, cmap="magma", vmin=0, vmax=top if top > 0 else 1.0, interpolation="nearest")
        if roi_mask.any() and not roi_mask.all():
            ax.contour(roi_mask.astype(float), levels=[0.5], colors="0.6", linewidths=0.5)
        for region in hotspots.regions:
            k = int(region["label"][1:])
            area = hotspots.grid == k
            color = HOTSPOT_COLORS[region["label"]]
            ax.contour(area.astype(float), levels=[0.5], colors=[color], linewidths=1.4)
            depth = ndi.distance_transform_edt(np.pad(area, 1))[1:-1, 1:-1]
            y, x = np.unravel_index(np.argmax(depth), area.shape)
            ax.text(x, y, region["label"], color="white", fontsize=7, fontweight="bold", ha="center", va="center",
                    bbox={"boxstyle": "round,pad=0.15", "fc": color, "ec": "none", "alpha": 0.9})
        ax.set_axis_off()
        bar = fig.add_axes([0.84, 0.1, 0.03, 0.7])
        fig.colorbar(image, cax=bar).set_label("dF/F0 of the mean beat (%)", fontsize=6)
        bar.tick_params(labelsize=6)
        threshold = info.get("threshold")
        reference = info.get("reference")
        if reference and reference.get("shift_px") is None:
            title = f"No hotspot to move from the reference series {reference['series']}"
        elif reference:
            title = (f"H1, H2 of {reference['series']}, moved by {reference['shift_px']} px (dy, dx)")
        else:
            title = ("H1, H2: Otsu threshold "
                     + (f"{threshold:.1f} %" if threshold is not None else "none")
                     + f", opening {PARAMETERS['opening_um']:g} um, >= {PARAMETERS['min_area_mm2']:g} mm2")
        if info.get("reason"):
            title += "\n" + str(info["reason"])
        ax.set_title(title, fontsize=6)
    return save_png(fig, path)
