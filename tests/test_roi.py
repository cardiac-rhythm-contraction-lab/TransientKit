"""ROI types, persistence, binning and the ROI editor logic."""

import hashlib

import numpy as np
import pytest
from scipy import ndimage as ndi

from transientkit import roi as R
from transientkit.roi_window import RoiEditor
from synthetic import disk


def test_geometry_hash_is_sha256_of_shape_and_packed_bits():
    mask = np.zeros((5, 7), bool)
    mask[1:3, 2:6] = True
    digest = hashlib.sha256(np.asarray((5, 7), np.int64).tobytes() + np.packbits(mask, bitorder="little").tobytes())
    assert R.geometry_hash(mask) == digest.hexdigest()


def test_full_frame_and_polygon():
    assert R.full_frame((4, 5)).mask.all()
    roi = R.polygon((10, 12), [(2, 2), (9, 2), (9, 6), (2, 6)])
    assert roi.mask[4, 5] and not roi.mask[8, 5] and not roi.mask[4, 11]
    with pytest.raises(ValueError):
        R.polygon((10, 12), [(1, 1), (2, 2)])


def _transmission(shape=(80, 90), center=(40, 45), radius=22):
    image = np.full(shape, 200.0)
    image[disk(shape, center, radius)] = 60.0
    return image + np.random.default_rng(0).normal(0, 3, shape)


def test_object_mask_dark_object_with_background_ring():
    image = _transmission()
    roi = R.object_roi(image, um_per_px=2.0, reference_channel="T")
    assert roi.type == "object" and roi.method == "transmission_otsu"
    truth = disk(image.shape, (40, 45), 22)
    assert np.mean(roi.mask == truth) > 0.98
    gap = int(round(30.0 / 2.0))
    np.testing.assert_array_equal(roi.background, ~ndi.binary_dilation(roi.mask, iterations=gap))
    assert not (roi.background & roi.mask).any()


def test_object_mask_bright_and_uncalibrated():
    image = 260.0 - _transmission()
    roi = R.object_roi(image, None, object_is="bright")
    assert roi.method == "fluorescence_otsu" and roi.notes
    np.testing.assert_array_equal(roi.background, ~ndi.binary_dilation(roi.mask, iterations=17))


def test_object_mask_whole_field_cases():
    almost_all = np.full((200, 200), 200.0)
    almost_all[1:-1, 1:-1] = 60.0  # the object fills more than 90 % of the field
    assert R.object_mask(almost_all, 2.0)[1] == "whole_field"
    mask, method = R.object_mask(_transmission(), 0.3)
    assert method == "whole_field_inside_tissue" and mask.all()
    roi = R.object_roi(_transmission(), 0.3)
    assert roi.background is None
    with pytest.raises(KeyError):
        R.object_mask(_transmission(), 2.0, unknown=1)


def test_electrode_strip_margin_and_sides():
    shape = (60, 80)
    roi = R.electrodes(shape, [(0, 10), (79, 10), (0, 50), (79, 50)], margin_px=5)
    rows = np.where(roi.mask.any(axis=1))[0]
    assert rows.min() == 15 and rows.max() == 45 and roi.mask[30].all()
    assert roi.params["margin_px"] == 5.0
    np.testing.assert_array_equal(R.electrode_lines([(0, 10), (79, 10), (0, 50), (79, 50)]),
                                  [[0, 10, 79, 10], [0, 50, 79, 50]])
    with pytest.raises(ValueError):
        R.electrodes(shape, [(0, 10), (2, 10), (0, 50), (79, 50)])  # electrode shorter than 5 px
    with pytest.raises(ValueError):
        R.electrodes(shape, [(0, 10), (79, 10), (0, 12), (79, 12)], margin_px=5)  # strip too small


def test_sector_grid_covers_the_strip_with_square_cells():
    roi = R.electrodes((60, 120), [(0, 10), (119, 10), (0, 50), (119, 50)], margin_px=0)
    sectors = R.sector_grid(roi)
    union = np.logical_or.reduce(sectors)
    np.testing.assert_array_equal(union, roi.mask)
    assert sum(int(s.sum()) for s in sectors) == roi.pixel_count  # no overlap
    assert len(sectors) >= 36
    with pytest.raises(ValueError):
        R.sector_grid(R.full_frame((5, 5)))


def test_suggest_electrodes_finds_two_parallel_lines():
    image = np.full((100, 140), 100.0)
    image[18:21, :] = 255.0
    image[78:81, :] = 255.0
    image += np.random.default_rng(1).normal(0, 2, image.shape)
    points = R.suggest_electrodes(image)
    assert points is not None and points.shape == (4, 2)
    ys = sorted([points[:2, 1].mean(), points[2:, 1].mean()])
    assert abs(ys[0] - 19.5) < 4 and abs(ys[1] - 79.5) < 4
    assert R.suggest_electrodes(np.zeros((40, 40))) is None


def test_binning_sums_blocks_and_mask_needs_two_of_four():
    frames = np.arange(2 * 4 * 6, dtype=np.uint16).reshape(2, 4, 6) * 5000
    binned = R.bin_frames(frames)
    assert binned.dtype == np.uint32 and binned.shape == (2, 2, 3)
    assert binned[1, 1, 2] == int(frames[1, 2:4, 4:6].astype(np.int64).sum())
    mask = np.zeros((5, 5), bool)
    mask[0, 0] = True
    mask[0, 2:4] = True
    np.testing.assert_array_equal(R.bin_mask(mask), [[False, True], [False, False]])


def test_save_load_roundtrip_and_mismatch(tmp_path):
    image = _transmission()
    for roi in (R.full_frame((80, 90)), R.polygon((80, 90), [(5, 5), (60, 8), (40, 70)]),
                R.electrodes((80, 90), [(0, 5), (89, 9), (0, 70), (89, 75)]),
                R.object_roi(image, 2.0, reference_channel="T")):
        path = R.save_roi(tmp_path / f"{roi.type}.json", roi)
        again = R.load_roi(path, (80, 90), image, 2.0)
        assert again.hash == roi.hash and again.type == roi.type
        with pytest.raises(R.RoiMismatch):
            R.load_roi(path, (80, 91), image, 2.0)
    with pytest.raises(R.RoiMismatch):  # a different reference image rebuilds a different object mask
        R.load_roi(tmp_path / "object.json", (80, 90), _transmission(center=(30, 30)), 2.0)


def test_editor_accepts_proposal_full_frame_polygon_and_electrodes():
    image = _transmission()
    proposal = R.object_roi(image, 2.0)
    editor = RoiEditor(image, proposal)
    assert editor.candidate is proposal
    editor.key("enter")
    assert editor.finished and editor.result is proposal

    editor = RoiEditor(image, proposal)
    editor.key("f")
    editor.key("enter")
    assert editor.result.type == "full_frame"

    editor = RoiEditor(image, proposal)
    editor.key("p")
    editor.click(5, 5)
    editor.click(60, 8)
    editor.key("enter")
    assert not editor.finished and "3 vertices" in editor.message
    editor.click(40, 70)
    editor.key("enter")
    assert editor.result.type == "polygon" and editor.result.params["vertices_xy"][2] == [40.0, 70.0]

    editor = RoiEditor(image, proposal)
    editor.key("e")
    for point in [(0, 5), (89, 9), (0, 70)]:
        editor.click(*point)
    editor.key("enter")
    assert not editor.finished
    editor.click(89, 75)
    assert editor.click(10, 10) and len(editor.points) == 4  # a fifth click is refused
    editor.key("backspace")
    editor.click(89, 75)
    editor.key("enter")
    assert editor.result.type == "electrodes"


def test_editor_cancel_reset_and_automatic_electrodes():
    image = np.full((100, 140), 100.0)
    image[18:21, :] = 255.0
    image[78:81, :] = 255.0
    editor = RoiEditor(image)
    assert editor.candidate.type == "full_frame"
    editor.key("e")
    editor.key("a")
    assert len(editor.points) == 4 and editor.candidate.type == "electrodes"
    editor.key("r")
    assert editor.points == [] and editor.candidate is None
    assert not editor.key("z")
    editor.key("escape")
    assert editor.finished and editor.result is None


def test_object_mask_steps_match_scikit_image():
    """The SciPy steps of the object mask give scikit-image's results (its old calls, where it still has them)."""

    import warnings

    from skimage import morphology

    rng = np.random.default_rng(3)
    for i in range(40):
        image = ndi.gaussian_filter(rng.normal(size=(40, 50)), 1.5) > 0.05 * (i % 5)
        footprint = morphology.disk(1 + i % 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opened = morphology.binary_opening(image, footprint) if hasattr(morphology, "binary_opening") else None
            try:
                kept = morphology.remove_small_objects(image, max_size=i % 9)  # removes sizes <= value
            except TypeError:
                kept = morphology.remove_small_objects(image, min_size=i % 9 + 1)
        if opened is not None:
            assert np.array_equal(R._binary_opening(image, footprint), opened)
        assert np.array_equal(R._remove_smaller_than(image, i % 9 + 1), kept)
