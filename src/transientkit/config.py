"""Packaged per-kind default parameters and user overrides.

The defaults live in ``defaults/defaults.json``. Top-level sections apply to
every signal kind; ``kinds.<kind>`` holds what differs per kind and is merged
on top. User overrides (a mapping or a JSON file path) have the same shape and
are merged last, top-level sections first and then ``kinds.<kind>``. A key that
does not exist in the defaults is an error, so a typo cannot pass silently.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Mapping

from .measurements import KINDS, TraceMeasurementConfig
from .transient_detectability import TransientDetectabilityConfig

_SECTIONS_WITHOUT_KEY_CHECK = {"signal_qc"}


def default_parameters() -> dict[str, object]:
    """A fresh copy of the packaged defaults (all kinds)."""

    text = resources.files("transientkit").joinpath("defaults/defaults.json").read_text(encoding="utf-8")
    return json.loads(text)


def _merge(base: dict, override: Mapping, path: str) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        where = f"{path}.{key}" if path else str(key)
        if key not in out:
            raise KeyError(f"Unknown parameter: {where}")
        if isinstance(out[key], dict) and path.split(".")[-1] not in _SECTIONS_WITHOUT_KEY_CHECK and key not in _SECTIONS_WITHOUT_KEY_CHECK:
            if not isinstance(value, Mapping):
                raise TypeError(f"Parameter section {where} must be a mapping")
            out[key] = _merge(out[key], value, where)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _as_mapping(overrides: Mapping | str | Path | None) -> dict:
    if overrides is None:
        return {}
    if isinstance(overrides, (str, Path)):
        return json.loads(Path(overrides).read_text(encoding="utf-8"))
    return dict(overrides)


def resolve_parameters(kind: str, overrides: Mapping | str | Path | None = None) -> dict[str, object]:
    """Resolved parameter tree of one signal kind: defaults, kind defaults, overrides."""

    kind = str(kind).lower()
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    defaults = default_parameters()
    user = _as_mapping(overrides)
    common = {key: value for key, value in defaults.items() if key not in ("kinds", "schema_version")}
    kind_defaults = defaults["kinds"][kind]
    common.setdefault("duration_prefix", kind_defaults["duration_prefix"])
    resolved = _merge(common, {k: v for k, v in kind_defaults.items()}, "")
    user_kinds = user.pop("kinds", {}) or {}
    user.pop("schema_version", None)
    unknown_kinds = set(user_kinds) - set(KINDS)
    if unknown_kinds:
        raise KeyError(f"Unknown kinds in overrides: {sorted(unknown_kinds)}")
    resolved = _merge(resolved, user, "")
    resolved = _merge(resolved, user_kinds.get(kind, {}), f"kinds.{kind}")
    return {"kind": kind, **resolved}


def parameters_hash(parameters: Mapping[str, object]) -> str:
    payload = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EngineConfig:
    """Typed view of a resolved parameter tree."""

    kind: str
    parameters: dict[str, object]
    measurement: TraceMeasurementConfig
    duration_prefix: str
    lower_percentile: float
    upper_percentile: float
    paced_recovery: dict[str, object] | None
    adc_min: float | None
    adc_max: float | None
    signal_qc: dict[str, object]
    transient_detectability: TransientDetectabilityConfig | None

    @property
    def config_hash(self) -> str:
        return parameters_hash(self.parameters)


def load_config(kind: str, overrides: Mapping | str | Path | None = None) -> EngineConfig:
    """Resolve the parameters of ``kind`` and build the typed configuration."""

    parameters = resolve_parameters(kind, overrides)
    recovery = dict(parameters["paced_event_recovery"])  # type: ignore[arg-type]
    recovery_enabled = bool(recovery.pop("enabled"))
    detectability = dict(parameters["transient_detectability"])  # type: ignore[arg-type]
    detectability_enabled = bool(detectability.pop("enabled"))
    normalization = parameters["normalization"]  # type: ignore[assignment]
    quality = parameters["signal_quality"]  # type: ignore[assignment]
    return EngineConfig(
        kind=str(parameters["kind"]),
        parameters=parameters,
        measurement=TraceMeasurementConfig.from_mapping(parameters),
        duration_prefix=str(parameters["duration_prefix"]),
        lower_percentile=float(normalization["lower_percentile"]),  # type: ignore[index]
        upper_percentile=float(normalization["upper_percentile"]),  # type: ignore[index]
        paced_recovery=recovery if recovery_enabled else None,
        adc_min=None if quality["adc_min"] is None else float(quality["adc_min"]),  # type: ignore[index]
        adc_max=None if quality["adc_max"] is None else float(quality["adc_max"]),  # type: ignore[index]
        signal_qc=dict(parameters["signal_qc"]),  # type: ignore[arg-type]
        transient_detectability=TransientDetectabilityConfig(**detectability) if detectability_enabled else None,
    )
