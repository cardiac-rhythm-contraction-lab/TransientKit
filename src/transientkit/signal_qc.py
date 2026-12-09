"""Signal-quality descriptors that never delete or mutate observations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

import numpy as np

from .qc import QCAssertion, QCRule, evaluate_qc


@dataclass(frozen=True)
class SignalQuality:
    n_samples: int
    finite_fraction: float
    signal_level: float
    median_amplitude: float
    high_frequency_noise: float
    snr: float
    dff_percent: float
    drift_percent: float
    saturation_fraction: float
    dynamic_range: float
    terminal_jump: float
    terminal_jump_noise_units: float
    suspected_terminal_artifact: bool

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def high_frequency_noise(signal: np.ndarray) -> float:
    """Robust high-frequency noise: 1.4826*MAD(second difference)/sqrt(6)."""

    values = np.asarray(signal, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return float("nan")
    second = np.diff(values, n=2)
    centre = np.median(second)
    return float(1.4826 * np.median(np.abs(second - centre)) / np.sqrt(6.0))


def compute_signal_quality(
    signal: np.ndarray,
    *,
    event_amplitudes: Iterable[float] = (),
    trough_values: Iterable[float] = (),
    adc_min: float | None = None,
    adc_max: float | None = None,
) -> SignalQuality:
    """Compute trace-level QC using raw units and explicit event summaries."""

    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("signal must be a non-empty 1-D trace")
    finite = values[np.isfinite(values)]
    finite_fraction = float(len(finite) / len(values))
    level = float(np.median(finite)) if len(finite) else float("nan")
    amplitudes = np.asarray(tuple(event_amplitudes), dtype=float)
    amplitudes = np.abs(amplitudes[np.isfinite(amplitudes)])
    amplitude = float(np.median(amplitudes)) if len(amplitudes) else float("nan")
    noise = high_frequency_noise(values)
    snr = amplitude / noise if np.isfinite(amplitude) and np.isfinite(noise) and noise > 0 else float("nan")
    dff = amplitude / abs(level) * 100.0 if np.isfinite(amplitude) and np.isfinite(level) and level != 0 else float("nan")
    troughs = np.asarray(tuple(trough_values), dtype=float)
    troughs = troughs[np.isfinite(troughs)]
    if len(troughs) >= 2 and np.isfinite(amplitude) and amplitude > 0:
        x = np.arange(len(troughs), dtype=float)
        drift = float(np.polyfit(x, troughs, 1)[0] * (len(troughs) - 1) / amplitude * 100.0)
    else:
        drift = float("nan")
    if len(finite):
        lower = float(np.min(finite)) if adc_min is None else float(adc_min)
        upper = float(np.max(finite)) if adc_max is None else float(adc_max)
        saturated = np.count_nonzero((finite <= lower) | (finite >= upper))
        saturation = float(saturated / len(finite))
        dynamic_range = float(np.max(finite) - np.min(finite))
    else:
        saturation = dynamic_range = float("nan")
    if len(finite) >= 4:
        differences = np.abs(np.diff(finite))
        reference = differences[:-1]
        reference_centre = float(np.median(reference))
        reference_mad = float(1.4826 * np.median(np.abs(reference - reference_centre)))
        terminal_jump = float(differences[-1])
        jump_units = ((terminal_jump - reference_centre) / reference_mad
                      if np.isfinite(reference_mad) and reference_mad > 0 else float("inf") if terminal_jump > reference_centre else 0.0)
        suspected_terminal = bool(jump_units > 10.0 and terminal_jump > abs(level) * 0.02)
    else:
        terminal_jump = jump_units = float("nan")
        suspected_terminal = False
    return SignalQuality(
        len(values), finite_fraction, level, amplitude, noise, snr, dff, drift,
        saturation, dynamic_range, terminal_jump, float(jump_units), suspected_terminal,
    )


def rules_from_profile(profile: Mapping[str, object]) -> tuple[QCRule, ...]:
    return tuple(QCRule(**dict(item)) for item in profile.get("rules", []))  # type: ignore[arg-type]


def evaluate_signal_qc(
    entity_id: str,
    quality: SignalQuality | Mapping[str, object],
    profile: Mapping[str, object],
) -> list[QCAssertion]:
    observation = quality.as_dict() if isinstance(quality, SignalQuality) else quality
    return evaluate_qc(
        "trace_variant", entity_id, observation, rules_from_profile(profile),
        rule_set_version=str(profile["rule_set_version"]),
    )
