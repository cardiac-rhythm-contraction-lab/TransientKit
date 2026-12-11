"""Layers of a ROI: concentric layers (the organoid method) and parallel bands on synthetic masks."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from transientkit.regions import concentric_layers, long_axis_angle, parallel_layers


def ellipse(shape=(161, 201), centre=(80, 100), axes=(70, 30), angle_deg=0.0):
    """Ellipse with semi-axes ``axes`` (along, across) whose long axis points at ``angle_deg`` (image convention:
    0 = right, 90 = down)."""

    yy, xx = np.indices(shape, dtype=float)
    t = np.radians(angle_deg)
    dx, dy = xx - centre[1], yy - centre[0]
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    return (u / axes[0]) ** 2 + (v / axes[1]) ** 2 <= 1.0


def rectangle(shape=(120, 160), top_left=(20, 10), size=(40, 130)):
    mask = np.zeros(shape, bool)
    mask[top_left[0]:top_left[0] + size[0], top_left[1]:top_left[1] + size[1]] = True
    return mask


def organoid_rings(mask_b, um_px, n_rings=5, edge_exclusion_um=10.0):
    """``rings`` of the organoid analysis (scripts/05_regions_rings.py), copied as written."""

    depth = ndi.distance_transform_edt(mask_b) * um_px
    inner = mask_b & (depth > edge_exclusion_um)
    d = depth - edge_exclusion_um
    rel = d / d[inner].max()
    edges = np.linspace(0, 1, n_rings + 1)
    return [inner & (rel > edges[i]) & (rel <= edges[i + 1]) for i in range(n_rings)]


def positions(mask, angle_deg):
    y, x = np.nonzero(mask)
    t = np.radians(angle_deg)
    return x * np.cos(t) + y * np.sin(t)


def assert_equal_width_bands(mask, labels, angle_deg, n):
    """Band k holds exactly the mask pixels whose position along the direction lies in the k-th of n equal slabs
    (so the widths are equal up to the pixel grid), the band extents differ by at most one pixel, and the bands
    are in order along the direction (L1 at the negative end)."""

    p_all = positions(mask, angle_deg)
    low, width = p_all.min(), (p_all.max() - p_all.min()) / n
    extents, means = [], []
    for k in range(1, n + 1):
        p = positions(labels == k, angle_deg)
        assert p.min() >= low + (k - 1) * width - 1e-9
        assert p.max() <= low + k * width + 1e-9
        extents.append(p.max() - p.min())
        means.append(p.mean())
    assert max(extents) - min(extents) <= 1.0 + 1e-9
    assert np.all(np.diff(means) > 0)


MASKS = {
    "ellipse": (ellipse(), 0.0),
    "rotated_ellipse": (ellipse(angle_deg=30.0), 30.0),
    "steep_ellipse": (ellipse(shape=(201, 201), centre=(100, 100), angle_deg=-65.0), -65.0),
    "vertical_ellipse": (ellipse(shape=(201, 161), centre=(100, 80), angle_deg=90.0), 90.0),
    "rectangle": (rectangle(), 0.0),
}


@pytest.mark.parametrize("name", MASKS)
@pytest.mark.parametrize("n", [2, 5, 10])
def test_parallel_bands_on_the_long_axis(name, n):
    mask, angle = MASKS[name]
    layers = parallel_layers(mask, n)
    labels = layers.labels
    assert labels.dtype == np.int16 and labels.shape == mask.shape
    # every pixel of the mask in exactly one band, nothing outside
    assert np.array_equal(labels > 0, mask)
    assert sorted(np.unique(labels[mask])) == list(range(1, n + 1))
    # the long axis within 1 degree of the generating angle (an axis: modulo 180)
    used = layers.geometry["angle_deg"]
    assert abs((used - angle + 90.0) % 180.0 - 90.0) <= 1.0
    assert -90.0 < used <= 90.0
    # equal width within one pixel, in order along the direction (L1 at the negative end)
    assert_equal_width_bands(mask, labels, used, n)
    assert [r["label"] for r in layers.regions] == [f"L{k}" for k in range(1, n + 1)]
    assert sum(r["n_px"] for r in layers.regions) == int(mask.sum())
    assert layers.geometry["direction"] == "long_axis"


def test_long_axis_bands_run_left_to_right_and_top_to_bottom():
    horizontal = parallel_layers(ellipse(), 4).labels
    assert horizontal[80, 40] == 1 and horizontal[80, 160] == 4
    vertical = parallel_layers(MASKS["vertical_ellipse"][0], 4)
    assert vertical.geometry["angle_deg"] == pytest.approx(90.0, abs=0.1)
    assert vertical.labels[30, 80] == 1 and vertical.labels[170, 80] == 4


@pytest.mark.parametrize("angle", [0.0, 90.0, 45.0, -30.0, 150.0])
def test_manual_angle_is_honoured(angle):
    mask = ellipse(angle_deg=30.0)  # long axis at 30 degrees, ignored by a manual angle
    layers = parallel_layers(mask, 5, direction="manual", angle_deg=angle)
    assert layers.geometry == {"geometry": "parallel", "n_layers": 5, "edge_exclusion_um": None,
                               "direction": "manual", "angle_deg": angle}
    labels = layers.labels
    assert np.array_equal(labels > 0, mask)
    assert_equal_width_bands(mask, labels, angle, 5)


def test_manual_zero_is_vertical_bands_left_to_right_and_ninety_horizontal_top_to_bottom():
    mask = rectangle()
    zero = parallel_layers(mask, 5, direction="manual", angle_deg=0).labels
    for k in range(1, 6):  # each band spans every row of the rectangle: vertical bands
        rows = np.unique(np.nonzero(zero == k)[0])
        assert len(rows) == 40
    assert zero[30, 10] == 1 and zero[30, 139] == 5
    ninety = parallel_layers(mask, 5, direction="manual", angle_deg=90).labels
    for k in range(1, 6):  # each band spans every column: horizontal bands
        assert len(np.unique(np.nonzero(ninety == k)[1])) == 130
        assert len(np.unique(np.nonzero(ninety == k)[0])) == 8
    assert ninety[20, 50] == 1 and ninety[59, 50] == 5


def test_long_axis_angle():
    assert long_axis_angle(ellipse(angle_deg=30.0)) == pytest.approx(30.0, abs=0.5)
    assert long_axis_angle(ellipse(angle_deg=-120.0)) == pytest.approx(60.0, abs=0.5)
    assert long_axis_angle(rectangle()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("name", MASKS)
@pytest.mark.parametrize("um", [1.78 * 2, 1.0])
def test_concentric_layers_reproduce_the_organoid_rings(name, um):
    mask = MASKS[name][0]
    layers = concentric_layers(mask, um, 5, 10.0)
    rings = organoid_rings(mask, um)
    for k, ring in enumerate(rings, 1):
        assert np.array_equal(layers.labels == k, ring)
        assert layers.regions[k - 1]["n_px"] == int(ring.sum())
    # every pixel deeper than the edge exclusion is in exactly one layer; nothing else is
    depth = ndi.distance_transform_edt(mask) * um
    assert np.array_equal(layers.labels > 0, mask & (depth > 10.0))
    # L1 outermost: the mean depth grows from L1 to L5
    means = [depth[layers.labels == k].mean() for k in range(1, 6)]
    assert np.all(np.diff(means) > 0)
    assert [(r["depth_from"], r["depth_to"]) for r in layers.regions] == [(i / 5, (i + 1) / 5) for i in range(5)]
    assert layers.geometry == {"geometry": "concentric", "n_layers": 5, "edge_exclusion_um": 10.0,
                               "direction": None, "angle_deg": None}


def test_concentric_layers_on_an_irregular_mask_touching_the_border():
    rng = np.random.default_rng(3)
    mask = ndi.gaussian_filter(rng.random((90, 110)), 6) > 0.5
    mask[:, :3] = True  # touches the image border: the border is not an edge
    for n in (2, 3, 7, 10):
        labels = concentric_layers(mask, 1.0, n, 2.0).labels
        for k, ring in enumerate(organoid_rings(mask, 1.0, n, 2.0), 1):
            assert np.array_equal(labels == k, ring)


def test_errors():
    mask = ellipse()
    for bad in (1, 11, 2.5):
        with pytest.raises(ValueError):
            concentric_layers(mask, 1.0, bad)
        with pytest.raises(ValueError):
            parallel_layers(mask, bad)
    with pytest.raises(ValueError):
        concentric_layers(np.zeros((5, 5), bool), 1.0)
    with pytest.raises(ValueError):
        concentric_layers(mask, 1.0, 5, edge_exclusion_um=1000.0)
    with pytest.raises(ValueError):
        parallel_layers(mask, 5, direction="manual")
    with pytest.raises(ValueError):
        parallel_layers(mask, 5, direction="long_axis", angle_deg=10.0)
    with pytest.raises(ValueError):
        parallel_layers(mask, 5, direction="propagation")
