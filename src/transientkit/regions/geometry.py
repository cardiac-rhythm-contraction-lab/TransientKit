"""Layers of a ROI: concentric layers and parallel bands (pure functions on a boolean mask).

Both functions return a ``Layers``: an ``int16`` label image of the mask's shape (0 = no layer, k = layer Lk)
and one metadata entry per layer. They work on the image they are given; a caller that measures on 2x2-binned
frames passes the binned mask and the binned pixel size (see ``regions.layers.layer_labels``).

* ``concentric_layers``: the organoid method (``rings`` of the organoid analysis). Depth from the mask edge by the
  Euclidean distance transform (pixels outside the mask are the edge; the border of the image is not), the outer
  ``edge_exclusion_um`` removed, the remaining depth divided by its maximum, and ``n`` equal bins of that relative
  depth: L1 = outermost, Ln = centre. A pixel at exactly a bin edge goes to the outer layer.
* ``parallel_layers``: ``n`` bands of equal width perpendicular to a direction. The direction is the long axis of
  the mask (principal axis of its pixel coordinates) or a manual angle. Angles are in degrees in the image:
  0 = the direction points right (bands vertical, ordered left to right), 90 = it points down (bands horizontal,
  ordered top to bottom). L1 is the band at the negative end of the direction. The long-axis angle is reported in
  (-90, 90], so the bands of a long axis are ordered left to right (top to bottom when the axis is vertical).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

N_MIN, N_MAX = 2, 10
DIRECTIONS = ("long_axis", "manual")


@dataclass
class Layers:
    """``labels``: int16 image, 0 = no layer, k = Lk. ``regions``: one dict per layer (``label``, ``n_px``,
    ``depth_from``, ``depth_to``) in order L1..Ln. ``geometry``: what was used (``geometry``, ``n_layers``,
    ``edge_exclusion_um``, ``direction``, ``angle_deg``)."""

    labels: np.ndarray
    regions: list[dict[str, object]]
    geometry: dict[str, object] = field(default_factory=dict)


def _check(mask: np.ndarray, n: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2-D boolean image")
    if not mask.any():
        raise ValueError("mask is empty")
    if int(n) != n or not N_MIN <= int(n) <= N_MAX:
        raise ValueError(f"the number of layers must be an integer from {N_MIN} to {N_MAX}")
    return mask


def _regions(labels: np.ndarray, n: int) -> list[dict[str, object]]:
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    return [{"label": f"L{k}", "n_px": int(counts[k]), "depth_from": (k - 1) / n, "depth_to": k / n}
            for k in range(1, n + 1)]


def concentric_layers(mask: np.ndarray, um_per_px: float, n: int = 5, edge_exclusion_um: float = 10.0) -> Layers:
    """``n`` concentric layers of equal relative depth after excluding the outer ``edge_exclusion_um``."""

    mask = _check(mask, n)
    n = int(n)
    um_per_px = float(um_per_px)
    if not np.isfinite(um_per_px) or um_per_px <= 0:
        raise ValueError("um_per_px must be positive")
    edge_exclusion_um = float(edge_exclusion_um)
    if not np.isfinite(edge_exclusion_um) or edge_exclusion_um < 0:
        raise ValueError("edge_exclusion_um must be zero or positive")
    depth = ndi.distance_transform_edt(mask) * um_per_px
    inner = mask & (depth > edge_exclusion_um)
    if not inner.any():
        raise ValueError(f"no pixel of the mask is deeper than the edge exclusion ({edge_exclusion_um} um)")
    d = depth - edge_exclusion_um
    rel = d / d[inner].max()
    edges = np.linspace(0, 1, n + 1)
    labels = np.zeros(mask.shape, dtype=np.int16)
    for i in range(n):
        labels[inner & (rel > edges[i]) & (rel <= edges[i + 1])] = i + 1
    return Layers(labels, _regions(labels, n), {"geometry": "concentric", "n_layers": n,
                                                "edge_exclusion_um": edge_exclusion_um, "direction": None,
                                                "angle_deg": None})


def long_axis_angle(mask: np.ndarray) -> float:
    """Angle in degrees, in (-90, 90], of the principal axis of the mask pixel coordinates (see module doc)."""

    y, x = np.nonzero(np.asarray(mask, dtype=bool))
    if len(x) < 2:
        return 0.0
    coords = np.stack([x - x.mean(), y - y.mean()]).astype(float)
    values, vectors = np.linalg.eigh(np.cov(coords))
    vx, vy = vectors[:, int(np.argmax(values))]
    angle = float(np.degrees(np.arctan2(vy, vx)))
    # One axis, two directions: keep the one in (-90, 90].
    if angle <= -90.0:
        angle += 180.0
    elif angle > 90.0:
        angle -= 180.0
    return 0.0 if angle == -0.0 else angle


def parallel_layers(mask: np.ndarray, n: int = 5, direction: str = "long_axis",
                    angle_deg: float | None = None) -> Layers:
    """``n`` bands of equal width across the mask, perpendicular to ``direction`` (see module doc)."""

    mask = _check(mask, n)
    n = int(n)
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    if direction == "manual":
        if angle_deg is None or not np.isfinite(float(angle_deg)):
            raise ValueError("a manual direction needs angle_deg")
        angle = float(angle_deg)
    else:
        if angle_deg is not None:
            raise ValueError("angle_deg is only used with direction='manual'")
        angle = long_axis_angle(mask)
    theta = np.radians(angle)
    y, x = np.nonzero(mask)
    position = x * np.cos(theta) + y * np.sin(theta)
    low, high = float(position.min()), float(position.max())
    span = high - low
    if span <= 0:
        band = np.zeros(len(position), dtype=int)
    else:
        band = np.minimum(np.floor((position - low) / span * n).astype(int), n - 1)
    labels = np.zeros(mask.shape, dtype=np.int16)
    labels[y, x] = band + 1
    return Layers(labels, _regions(labels, n), {"geometry": "parallel", "n_layers": n, "edge_exclusion_um": None,
                                                "direction": direction, "angle_deg": angle})
