"""Regions of interest: full frame, automatic object mask, polygon, and the strip between two electrodes.

Every ROI is a boolean mask of the image plus a small specification (type and
parameters) from which the mask is rebuilt exactly; ``save_roi``/``load_roi``
keep that specification in a JSON file with the image shape and the mask's
geometry hash (SHA-256 of the shape as int64 and the bit-packed mask), and a
reloaded ROI must give the same hash.

* ``full_frame``: every pixel.
* ``object``: the largest object of a reference image, by Otsu threshold
  (``object_is="dark"`` for a transmission/bright-field image where the tissue
  is dark, ``"bright"`` for a fluorescence mean image), small objects removed,
  holes filled, opened, largest object again. The whole field is used when
  the object covers more than 90 % of it, or when the pixel size is finer than
  ``inside_tissue_um_per_px`` (a zoomed field lying inside the tissue, with no
  edge to find). The background is everything farther than a gap from the
  object (30 µm, or ``background_gap_px`` without a calibration).
* ``polygon``: the pixels inside a polygon given by its vertices (x, y).
* ``electrodes``: two electrode segments, each extended to the image edges; the
  ROI is the strip between them, ``margin_px`` (default 14) inside each line.
  ``sector_grid`` divides it into square cells aligned with the electrodes.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy import ndimage as ndi

ROI_TYPES = ("full_frame", "object", "polygon", "electrodes")
ROI_SCHEMA = "transientkit.roi/1"

# Object-mask defaults (from the organoid analysis this was ported from).
OBJECT_DEFAULTS: dict[str, object] = {
    "object_is": "dark",
    "smoothing_um": 7.0,
    "opening_um": 10.0,
    "smoothing_px": 4.0,       # used only without a pixel-size calibration
    "opening_px": 6,           # idem
    "min_object_fraction": 0.02,
    "whole_field_fraction": 0.9,
    "inside_tissue_um_per_px": 1.0,
    "background_gap_um": 30.0,
    "background_gap_px": 17,   # used only without a pixel-size calibration
}
ELECTRODE_MARGIN_PX = 14.0
MIN_BACKGROUND_PIXELS = 100    # in the (binned) image the trace is averaged on


def geometry_hash(mask: np.ndarray) -> str:
    boolean = np.asarray(mask).astype(bool)
    digest = hashlib.sha256()
    digest.update(np.asarray(boolean.shape, dtype=np.int64).tobytes())
    digest.update(np.packbits(boolean, bitorder="little").tobytes())
    return digest.hexdigest()


@dataclass
class Roi:
    """A mask with the specification that rebuilds it."""

    type: str
    params: dict[str, object]
    mask: np.ndarray
    background: np.ndarray | None = None
    method: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def image_shape(self) -> tuple[int, int]:
        return int(self.mask.shape[0]), int(self.mask.shape[1])

    @property
    def hash(self) -> str:
        return geometry_hash(self.mask)

    @property
    def pixel_count(self) -> int:
        return int(self.mask.sum())

    def spec(self) -> dict[str, object]:
        out = {
            "schema": ROI_SCHEMA, "type": self.type, "params": self.params, "method": self.method,
            "image_shape": list(self.image_shape), "geometry_hash": self.hash, "pixel_count": self.pixel_count,
        }
        if self.background is not None:
            out["background_hash"] = geometry_hash(self.background)
            out["background_pixel_count"] = int(self.background.sum())
        return out


# --- full frame and polygon ---------------------------------------------------------------

def full_frame(shape: tuple[int, int]) -> Roi:
    return Roi("full_frame", {}, np.ones(tuple(int(v) for v in shape), dtype=bool), method="full_frame")


def polygon_mask(shape: tuple[int, int], vertices_xy) -> np.ndarray:
    from skimage.draw import polygon2mask

    points = np.asarray(vertices_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("A polygon needs at least three (x, y) vertices")
    return polygon2mask(tuple(int(v) for v in shape), points[:, ::-1])


def polygon(shape: tuple[int, int], vertices_xy) -> Roi:
    mask = polygon_mask(shape, vertices_xy)
    if not mask.any():
        raise ValueError("The polygon contains no pixel")
    points = np.round(np.asarray(vertices_xy, dtype=float), 2).tolist()
    return Roi("polygon", {"vertices_xy": points}, mask, method="polygon")


# --- automatic object mask -----------------------------------------------------------------

def _largest(mask: np.ndarray) -> np.ndarray:
    from skimage import measure

    lab = measure.label(mask)
    if lab.max() == 0:
        return mask
    return lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1


def _remove_smaller_than(mask: np.ndarray, min_size: int) -> np.ndarray:
    """``mask`` without its 4-connected objects of fewer than ``min_size`` pixels.

    The same result as scikit-image's ``remove_small_objects(mask, min_size=...)`` (deprecated since 0.26; its
    replacement ``max_size`` removes objects smaller than *or equal to* the value and does not exist before 0.26),
    computed with SciPy so it does not depend on the scikit-image version.
    """

    mask = np.asarray(mask, bool)
    if min_size <= 0:
        return mask.copy()
    labels, _ = ndi.label(mask, ndi.generate_binary_structure(mask.ndim, 1))
    sizes = np.bincount(labels.ravel())
    out = mask.copy()
    out[(sizes < min_size)[labels]] = False
    return out


def _binary_opening(mask: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    """Binary opening as scikit-image's deprecated ``binary_opening`` (``mode="ignore"``) computes it.

    Erosion with the pixels beyond the border taken as set, then dilation with them taken as unset, so the
    border neither erodes nor grows the object.
    """

    eroded = ndi.binary_erosion(mask, structure=footprint, border_value=True)
    return ndi.binary_dilation(eroded, structure=footprint, border_value=False)


def object_mask(image: np.ndarray, um_per_px: float | None = None, **params) -> tuple[np.ndarray, str]:
    """``(mask, method)`` of the largest object of ``image`` (see the module docstring)."""

    from skimage import filters, morphology

    p = {**OBJECT_DEFAULTS, **params}
    unknown = set(params) - set(OBJECT_DEFAULTS)
    if unknown:
        raise KeyError(f"Unknown object-mask parameters: {sorted(unknown)}")
    if p["object_is"] not in ("dark", "bright"):
        raise ValueError("object_is must be 'dark' or 'bright'")
    image = np.asarray(image)
    limit = p["inside_tissue_um_per_px"]
    if um_per_px is not None and limit is not None and um_per_px < float(limit):
        return np.ones(image.shape, bool), "whole_field_inside_tissue"
    if um_per_px is not None:
        sigma = max(1.0, float(p["smoothing_um"]) / um_per_px)
        radius = max(1, int(round(float(p["opening_um"]) / um_per_px)))
    else:
        sigma = max(1.0, float(p["smoothing_px"]))
        radius = max(1, int(p["opening_px"]))
    smooth = filters.gaussian(image, sigma)
    threshold = filters.threshold_otsu(smooth)
    m = smooth < threshold if p["object_is"] == "dark" else smooth > threshold
    m = _remove_smaller_than(m, int(float(p["min_object_fraction"]) * m.size))
    m = ndi.binary_fill_holes(_largest(m))
    m = _binary_opening(m, morphology.disk(radius))
    m = ndi.binary_fill_holes(_largest(m))
    if m.mean() > float(p["whole_field_fraction"]):
        return np.ones_like(m, bool), "whole_field"
    if not m.any():
        return np.ones_like(m, bool), "whole_field_no_object"
    method = "transmission_otsu" if p["object_is"] == "dark" else "fluorescence_otsu"
    return m, method


def background_mask(mask: np.ndarray, um_per_px: float | None = None, gap_um: float | None = None,
                    gap_px: int | None = None) -> np.ndarray:
    """Pixels farther than the gap from ``mask`` (``gap_um`` with a calibration, else ``gap_px``)."""

    if um_per_px is not None:
        gap = int(round(float(OBJECT_DEFAULTS["background_gap_um"] if gap_um is None else gap_um) / um_per_px))
    else:
        gap = int(OBJECT_DEFAULTS["background_gap_px"] if gap_px is None else gap_px)
    return ~ndi.binary_dilation(mask, iterations=max(gap, 1))


def object_roi(image: np.ndarray, um_per_px: float | None = None, reference_channel: str | None = None,
               **params) -> Roi:
    p = {**OBJECT_DEFAULTS, **params}
    mask, method = object_mask(image, um_per_px, **params)
    background = None
    if not method.startswith("whole_field"):
        background = background_mask(mask, um_per_px, p["background_gap_um"], p["background_gap_px"])
    spec = {**p, "reference_channel": reference_channel, "um_per_px": um_per_px}
    notes = [] if um_per_px is not None else ["No pixel-size calibration: smoothing, opening and background gap in pixels."]
    return Roi("object", spec, mask, background=background, method=method, notes=notes)


# --- electrodes --------------------------------------------------------------------------

def build_roi(shape: tuple[int, int], lines: np.ndarray, margin_px: float) -> tuple[np.ndarray, float]:
    """Strip between two electrode segments ``[[x1, y1, x2, y2], ...]`` extended to the edges, and its angle."""

    lines = np.asarray(lines, dtype=float)
    directions = lines[:, 2:4] - lines[:, 0:2]
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 5):
        raise ValueError("Each electrode must be at least 5 pixels long")
    # The segments are the two lateral boundaries of the ROI, extended to the
    # image edges; the side facing the other electrode is the valid half-plane.
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    roi = np.ones(shape, dtype=bool)
    midpoints = (lines[:, :2] + lines[:, 2:4]) / 2
    for index, line in enumerate(lines):
        x1, y1, x2, y2 = line
        signed_distance = ((x2 - x1) * (yy - y1) - (y2 - y1) * (xx - x1)) / np.hypot(x2 - x1, y2 - y1)
        other = midpoints[1 - index]
        other_side = ((x2 - x1) * (other[1] - y1) - (y2 - y1) * (other[0] - x1))
        roi &= signed_distance * np.sign(other_side) >= margin_px
    if int(roi.sum()) < 100:
        raise ValueError("The resulting ROI is too small")
    unit_directions = directions / lengths[:, None]
    if float(np.dot(unit_directions[0], unit_directions[1])) < 0:
        unit_directions[1] *= -1
    mean_direction = unit_directions.sum(axis=0)
    theta = float(np.arctan2(mean_direction[1], mean_direction[0]))
    return roi, theta


def build_grid(roi: np.ndarray, theta: float, rows: int = 6, cols: int = 6) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Square sectors aligned with the electrodes; ``rows``/``cols`` are the minimum counts."""

    if not roi.any():
        raise ValueError("Cannot build a grid on an empty ROI")
    yy, xx = np.mgrid[:roi.shape[0], :roi.shape[1]]
    tangent = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-np.sin(theta), np.cos(theta)])
    along = xx * tangent[0] + yy * tangent[1]
    across = xx * normal[0] + yy * normal[1]
    # One cell size on both axes: cells are square in electrode-aligned
    # coordinates, anchored at the initial ROI edge; the remainder is a
    # partial or empty sector at the far edge.
    along_min, along_max = float(along[roi].min()), float(along[roi].max())
    across_min, across_max = float(across[roi].min()), float(across[roi].max())
    cell_size = min((along_max - along_min) / rows, (across_max - across_min) / cols)
    actual_rows = max(1, int(np.ceil((along_max - along_min) / cell_size)))
    actual_cols = max(1, int(np.ceil((across_max - across_min) / cell_size)))
    along_edges = along_min + np.arange(actual_rows + 1) * cell_size
    across_edges = across_min + np.arange(actual_cols + 1) * cell_size
    masks = []
    for r in range(actual_rows):
        for c in range(actual_cols):
            along_ok = (along >= along_edges[r]) & (along <= along_edges[r + 1] if r == actual_rows - 1 else along < along_edges[r + 1])
            across_ok = (across >= across_edges[c]) & (across <= across_edges[c + 1] if c == actual_cols - 1 else across < across_edges[c + 1])
            masks.append(roi & along_ok & across_ok)
    return tuple(masks), along_edges, across_edges


def electrode_lines(points_xy) -> np.ndarray:
    """Four (x, y) points (electrode 1: 1-2, electrode 2: 3-4) as ``[[x1, y1, x2, y2], [x3, y3, x4, y4]]``."""

    points = np.asarray(points_xy, dtype=float)
    if points.shape == (2, 4):
        return points
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Electrodes need four finite (x, y) points")
    return np.asarray([[*points[0], *points[1]], [*points[2], *points[3]]], dtype=float)


def electrodes(shape: tuple[int, int], points_xy, margin_px: float = ELECTRODE_MARGIN_PX) -> Roi:
    lines = electrode_lines(points_xy)
    mask, theta = build_roi(tuple(int(v) for v in shape), lines, float(margin_px))
    params = {"lines_xyxy": lines.tolist(), "margin_px": float(margin_px), "theta_radians": theta}
    return Roi("electrodes", params, mask, method="electrode_strip")


def sector_grid(roi: Roi, rows: int = 6, cols: int = 6) -> tuple[np.ndarray, ...]:
    """Sector masks of an electrode ROI (row-major: along the electrodes, then across the gap)."""

    if roi.type != "electrodes":
        raise ValueError("Sectors are defined for electrode ROIs")
    masks, _, _ = build_grid(roi.mask, float(roi.params["theta_radians"]), rows, cols)
    return masks


def _normalise_image(image: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, (1, 99))
    return np.clip((image - low) / max(high - low, np.finfo(float).eps), 0, 1)


def suggest_electrodes(image: np.ndarray) -> np.ndarray | None:
    """Propose two long, near-parallel high-contrast lines as four (x, y) points, or ``None``.

    A compact Hough-like search on the image gradient. It only initialises the
    manual selection: tissue texture can be stronger than a faint electrode
    edge, so the proposal must be checked by eye.
    """

    img = _normalise_image(np.asarray(image, dtype=float))
    img = ndi.gaussian_filter(img, 1.2)
    gx = ndi.sobel(img, axis=1)
    gy = ndi.sobel(img, axis=0)
    magnitude = np.hypot(gx, gy)
    threshold = np.percentile(magnitude, 94)
    yy, xx = np.where(magnitude >= threshold)
    if len(xx) < 80:
        return None
    if len(xx) > 18000:
        take = np.linspace(0, len(xx) - 1, 18000, dtype=int)
        xx, yy = xx[take], yy[take]
    weights = magnitude[yy, xx]
    height, width = image.shape
    diagonal = float(np.hypot(height, width))
    rho_edges = np.linspace(-diagonal, diagonal, int(2 * diagonal) + 2)
    angles = np.deg2rad(np.arange(0, 180, 2.0))
    min_separation = diagonal * 0.08
    best = None
    for theta in angles:
        rho = -np.sin(theta) * xx + np.cos(theta) * yy
        hist, edges = np.histogram(rho, bins=rho_edges, weights=weights)
        first = int(np.argmax(hist))
        masked = hist.copy()
        radius = max(3, int(min_separation / (edges[1] - edges[0])))
        masked[max(0, first - radius): min(len(masked), first + radius + 1)] = 0
        second = int(np.argmax(masked))
        if masked[second] <= 0:
            continue
        rho1 = (edges[first] + edges[first + 1]) / 2
        rho2 = (edges[second] + edges[second + 1]) / 2
        separation = abs(rho1 - rho2)
        score = float(hist[first] + masked[second]) * min(1.0, separation / (diagonal * .22))
        if best is None or score > best[0]:
            best = (score, theta, first, second, edges)
    if best is None:
        return None
    _, theta, first_idx, second_idx, edges = best
    rho1 = (edges[first_idx] + edges[first_idx + 1]) / 2
    rho2 = (edges[second_idx] + edges[second_idx + 1]) / 2
    direction = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-np.sin(theta), np.cos(theta)])

    def endpoints(rho: float) -> np.ndarray | None:
        point = rho * normal
        candidates: list[np.ndarray] = []
        for x in (0.0, width - 1.0):
            if abs(direction[0]) > 1e-9:
                t = (x - point[0]) / direction[0]
                y = point[1] + t * direction[1]
                if 0 <= y <= height - 1:
                    candidates.append(np.array([x, y]))
        for y in (0.0, height - 1.0):
            if abs(direction[1]) > 1e-9:
                t = (y - point[1]) / direction[1]
                x = point[0] + t * direction[0]
                if 0 <= x <= width - 1:
                    candidates.append(np.array([x, y]))
        if len(candidates) < 2:
            return None
        distances = [(float(np.linalg.norm(a - b)), a, b) for i, a in enumerate(candidates) for b in candidates[i + 1:]]
        _, a, b = max(distances, key=lambda item: item[0])
        return np.vstack((a, b))

    first, second = endpoints(rho1), endpoints(rho2)
    if first is None or second is None:
        return None
    return np.vstack((first, second))


# --- binning -----------------------------------------------------------------------------

def bin_frames(frames: np.ndarray, factor: int = 2) -> np.ndarray:
    """Sum of each ``factor x factor`` block (odd edges dropped); integers summed as uint32/int64, floats as float64."""

    if factor == 1:
        return frames
    if factor != 2:
        raise ValueError("Only 2x2 binning is supported")
    f = np.asarray(frames)
    y, x = f.shape[-2:]
    f = f[..., : y // 2 * 2, : x // 2 * 2]
    if f.dtype.kind == "u":
        f = f.astype(np.uint32)
    elif f.dtype.kind in "ib":
        f = f.astype(np.int64)
    else:
        f = f.astype(np.float64)
    return f[..., 0::2, 0::2] + f[..., 1::2, 0::2] + f[..., 0::2, 1::2] + f[..., 1::2, 1::2]


def bin_mask(mask: np.ndarray, factor: int = 2) -> np.ndarray:
    """A pixel of the binned image belongs to the mask when at least 2 of its 4 pixels do."""

    if factor == 1:
        return np.asarray(mask, bool)
    if factor != 2:
        raise ValueError("Only 2x2 binning is supported")
    y, x = mask.shape
    m = mask[: y // 2 * 2, : x // 2 * 2].astype(np.uint8)
    return (m[0::2, 0::2] + m[1::2, 0::2] + m[0::2, 1::2] + m[1::2, 1::2]) >= 2


# --- persistence -------------------------------------------------------------------------

class RoiMismatch(ValueError):
    """A saved ROI does not rebuild to the same mask (or the image shape changed)."""


def build_from_spec(spec: Mapping[str, object], image_shape: tuple[int, int], reference_image: np.ndarray | None = None,
                    um_per_px: float | None = None) -> Roi:
    """Rebuild a ROI from its specification (as written by ``save_roi``)."""

    kind = spec.get("type")
    params = dict(spec.get("params") or {})
    shape = tuple(int(v) for v in image_shape)
    if kind == "full_frame":
        return full_frame(shape)
    if kind == "polygon":
        return polygon(shape, params["vertices_xy"])
    if kind == "electrodes":
        return electrodes(shape, params["lines_xyxy"], params.get("margin_px", ELECTRODE_MARGIN_PX))
    if kind == "object":
        if reference_image is None:
            raise ValueError("An object ROI is rebuilt from its reference image")
        reference = params.pop("reference_channel", None)
        stored_um = params.pop("um_per_px", None)
        return object_roi(reference_image, um_per_px if um_per_px is not None else stored_um,
                          reference_channel=reference, **{k: v for k, v in params.items() if k in OBJECT_DEFAULTS})
    raise ValueError(f"Unknown ROI type: {kind!r}")


def save_roi(path: Path, roi: Roi, extra: Mapping[str, object] | None = None) -> Path:
    from . import __version__

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**roi.spec(), "transientkit_version": __version__,
               "saved": _dt.datetime.now().isoformat(timespec="seconds"), **(extra or {})}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def read_roi_spec(path: Path) -> dict[str, object]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("type") not in ROI_TYPES:
        raise ValueError(f"{path}: not a ROI file")
    return spec


def load_roi(path: Path, image_shape: tuple[int, int], reference_image: np.ndarray | None = None,
             um_per_px: float | None = None) -> Roi:
    """Rebuild a saved ROI and check it gives the saved image shape and geometry hash."""

    spec = read_roi_spec(path)
    if tuple(spec.get("image_shape", ())) != tuple(int(v) for v in image_shape):
        raise RoiMismatch(f"{Path(path).name}: saved for image {spec.get('image_shape')}, video is {list(image_shape)}")
    roi = build_from_spec(spec, image_shape, reference_image, um_per_px)
    if roi.hash != spec.get("geometry_hash"):
        raise RoiMismatch(f"{Path(path).name}: the rebuilt mask differs from the saved one (hash)")
    return roi
