"""Chunked ROI means, binning and background subtraction."""

import numpy as np
import pytest

from transientkit import roi as R
from transientkit.extraction import extract_trace, roi_means
from transientkit.readers.base import Channel


def _channel(video):
    return Channel("c", video.shape, video.dtype, lambda a, b: video[a:b])


def test_roi_mean_equals_numpy_for_any_chunk_size():
    video = np.random.default_rng(0).integers(0, 4000, (13, 9, 11)).astype(np.uint16)
    mask = np.zeros((9, 11), bool)
    mask[2:7, 3:9] = True
    expected = video[:, mask].mean(axis=1, dtype=np.float64)
    for chunk in (1, 4, 64):
        np.testing.assert_array_equal(roi_means(_channel(video), [mask], chunk_frames=chunk)[0], expected)


def test_binned_mean_is_mean_of_binned_sums_over_four():
    video = np.random.default_rng(1).integers(0, 60000, (5, 8, 10)).astype(np.uint16)
    mask = np.zeros((8, 10), bool)
    mask[1:7, 2:9] = True
    binned = R.bin_frames(video)
    expected = binned[:, R.bin_mask(mask)].mean(axis=1, dtype=np.float64) / 4.0
    np.testing.assert_array_equal(roi_means(_channel(video), [mask], binning=2)[0], expected)


def test_background_subtraction_and_small_background_rule():
    video = np.full((6, 40, 40), 100, np.uint16)
    video[:, 10:30, 10:30] += np.arange(6, dtype=np.uint16)[:, None, None] * 10
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    background = np.zeros((40, 40), bool)
    background[:4] = True
    roi = R.Roi("object", {}, mask, background=background)
    trace = extract_trace(_channel(video), roi)
    np.testing.assert_array_equal(trace.signal, np.arange(6) * 10.0)
    assert trace.background_pixel_count == 160 and not trace.notes
    raw_only = extract_trace(_channel(video), roi, subtract_background=False)
    assert raw_only.background is None
    np.testing.assert_array_equal(raw_only.signal, raw_only.raw)
    small = R.Roi("object", {}, mask, background=background & (np.arange(40) < 10)[None, :])
    trace = extract_trace(_channel(video), small, binning=2)  # 10 binned pixels < 100
    assert trace.background is None and "not subtracted" in trace.notes[0]


def test_bad_masks_are_rejected():
    video = np.zeros((3, 4, 4), np.uint16)
    with pytest.raises(ValueError):
        roi_means(_channel(video), [np.zeros((4, 5), bool)])
    with pytest.raises(ValueError):
        roi_means(_channel(video), [np.zeros((4, 4), bool)])
    with pytest.raises(ValueError):
        extract_trace(_channel(video), R.full_frame((4, 4)), binning=3)
