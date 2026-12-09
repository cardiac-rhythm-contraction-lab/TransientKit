import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transientkit.signal_qc import compute_signal_quality  # noqa: E402


def test_signal_qc_reports_snr_dff_drift_and_saturation() -> None:
    rng = np.random.default_rng(2)
    signal = 100 + rng.normal(0, 0.2, 1000)
    quality = compute_signal_quality(
        signal, event_amplitudes=[10, 11, 9], trough_values=[100, 101, 102],
        adc_min=0, adc_max=4095,
    )
    assert quality.finite_fraction == 1.0
    assert quality.median_amplitude == 10.0
    assert quality.snr > 10
    assert 8 < quality.dff_percent < 12
    assert quality.drift_percent == pytest.approx(20.0)
    assert quality.saturation_fraction == 0.0
    assert quality.suspected_terminal_artifact is False


def test_signal_qc_flags_large_terminal_discontinuity_for_review() -> None:
    rng = np.random.default_rng(8)
    signal = 1000 + rng.normal(0, 1, 1000)
    signal[-1] = 0
    quality = compute_signal_quality(signal, event_amplitudes=[20], trough_values=[1000, 1000], adc_min=0, adc_max=65535)
    assert quality.suspected_terminal_artifact is True
    assert quality.terminal_jump_noise_units > 10
