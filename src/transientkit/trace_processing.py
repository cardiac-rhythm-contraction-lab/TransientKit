"""Pure, immutable transformations for one-dimensional optical traces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


TRACE_PROCESSING_VERSION = "trace_processing_v1"


@dataclass(frozen=True)
class TraceDerivation:
    values: np.ndarray
    audit: dict[str, object]


def _parent_values(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not len(array):
        raise ValueError("The parent trace must be a non-empty 1-D vector.")
    if not np.isfinite(array).any():
        raise ValueError("The parent trace has no finite values.")
    return array


def derive_duration_trace(
    values: np.ndarray,
    *,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> TraceDerivation:
    """Return a globally normalised copy of a raw trace for landmarks and APD/CTD.

    The whole trace is centred on its median and scaled by its
    ``upper_percentile - lower_percentile`` range; the input is not modified.
    """

    source = _parent_values(values)
    if not 0 <= lower_percentile < upper_percentile <= 100:
        raise ValueError("The normalisation percentiles are invalid.")
    finite = source[np.isfinite(source)]
    baseline = float(np.median(finite))
    lower, upper = np.percentile(finite, [lower_percentile, upper_percentile])
    scale = float(upper - lower)
    resolvable = bool(np.isfinite(scale) and scale > np.finfo(float).eps)
    derived = (source - baseline) / scale if resolvable else np.zeros_like(source)
    parameters = {
        "baseline": "whole_trace_median",
        "scale": "whole_trace_percentile_range",
        "lower_percentile": float(lower_percentile),
        "upper_percentile": float(upper_percentile),
        "allowed_consumers": "landmarks;APD;CTD",
    }
    return TraceDerivation(np.asarray(derived), {
        **parameters,
        "transform_version": TRACE_PROCESSING_VERSION,
        "baseline_value": baseline,
        "scale_value": scale,
        "normalization_status": "resolved" if resolvable else "constant_or_unresolved",
        "parent_unchanged": True,
    })
