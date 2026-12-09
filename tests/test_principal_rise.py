"""Principal-rise start on a synthetic upstroke."""

import numpy as np
import pytest

from transientkit.analysis import _principal_rise_start


@pytest.mark.parametrize("polarity", [1., -1.])
def test_continuous_extension_stops_at_noise_and_honours_previous_peak(polarity):
    signal = polarity * np.array([0, .01, 0, .01, .02, .04, .10, .25, .6, 1.])
    fixed = _principal_rise_start(signal, 2, 9, 1, polarity, 1, .005, .15, 1, False, 1)
    continuous = _principal_rise_start(signal, 2, 9, 1, polarity, 1, .005, .15, 1, True, 1)
    assert continuous < fixed
    assert continuous >= 2
    constrained = _principal_rise_start(signal, 2, 9, 5, polarity, 1, .005, .15, 1, True, 1)
    assert constrained >= 6
