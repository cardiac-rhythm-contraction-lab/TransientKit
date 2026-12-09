import numpy as np
import pytest

from transientkit.trace_processing import derive_duration_trace


def test_duration_normalisation_is_separate_and_reports_constant_trace():
    values = np.linspace(100, 200, 101)
    result = derive_duration_trace(values)
    assert np.median(result.values) == pytest.approx(0)
    assert np.array_equal(values, np.linspace(100, 200, 101))  # input untouched
    constant = derive_duration_trace(np.ones(20))
    assert np.array_equal(constant.values, np.zeros(20))
    assert constant.audit["normalization_status"] == "constant_or_unresolved"
