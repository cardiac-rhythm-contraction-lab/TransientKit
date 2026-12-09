"""Stimulus pulse times: from an analog pulse-output recording or from a CSV.

The analog file of BV Workbench / MiCAM acquisitions (``... Pulse output 1.dat``)
is a float64 dump of the stimulator output, sometimes after a 512-byte header.
Pulse onsets are its rising edges (``signals.detect_stimulus_pulses``); their
sample period comes from the acquisition log (``Input sampling rate``) and
defaults to 0.01 ms when no log states it (the device default; the source
says so in ``pulse_source``).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..signals import detect_stimulus_pulses

DEFAULT_ANALOG_SAMPLE_PERIOD_MS = 0.01
MAX_PULSE_FILE_BYTES = 256 * 1024 * 1024


def _analog_score(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return float("inf")
    return math.log10(float(np.max(np.abs(finite))) + 1.0) + float(np.mean(finite == 0))


def load_analog(path: Path) -> np.ndarray:
    """Read a float64 analog recording, detecting a 0- or 512-byte header."""

    path = Path(path)
    candidates = []
    for offset in (0, 512):
        preview = np.fromfile(path, dtype=np.float64, offset=offset, count=2048)
        candidates.append((_analog_score(preview), offset))
    offset = min(candidates)[1]
    return np.fromfile(path, dtype=np.float64, offset=offset)


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "."))
    except (TypeError, ValueError):
        return None


def _log_value(log: str, label: str) -> str | None:
    match = re.search(rf"(?im)^\s*{re.escape(label)}\s*:\s*(?:±\s*)?([^\r\n]+?)\s*$", log)
    return match.group(1).strip() if match else None


def _first_number(text: str | None) -> float | None:
    match = re.search(r"[-+]?\d+(?:[.,]\d+)?", text or "")
    return _number(match.group(0)) if match else None


def parse_acquisition_log(log: str) -> dict[str, object]:
    """Extract the explicitly written stimulator settings of a BV Workbench log."""

    enabled_text = _log_value(log, "Pulse output 1 Enabled")
    enabled = None
    if enabled_text is not None:
        folded = enabled_text.casefold()
        enabled = True if folded == "true" else False if folded == "false" else None
    result: dict[str, object] = {
        "stimulator_enabled": enabled,
        "analog_sample_period_ms": _first_number(_log_value(log, "Input sampling rate")),
    }
    for key, label in (
        ("count_1", "Pulse output 1 Count 1"),
        ("count_2", "Pulse output 1 Count 2"),
        ("delay_1_ms", "Pulse output 1 Delay 1"),
        ("delay_2_ms", "Pulse output 1 Delay 2"),
        ("period_1_ms", "Pulse output 1 Period 1"),
        ("period_2_ms", "Pulse output 1 Period 2"),
        ("pulse_width_ms", "Pulse output 1 Pulse width"),
    ):
        result[key] = _first_number(_log_value(log, label))
    return result


def read_log(paths: Iterable[Path]) -> tuple[dict[str, object], str]:
    """Parsed log settings and the file they came from.

    Precedence: ``index.json`` (its ``Log`` entries), then ``*_summary.txt``,
    then ``*.log``. Only a text that mentions ``Pulse output 1`` counts.
    """

    def rank(path: Path) -> tuple[int, str]:
        name = path.name.casefold()
        priority = 0 if name == "index.json" else 1 if name.endswith("_summary.txt") else 2 if path.suffix.casefold() == ".log" else 3
        return priority, name

    for path in sorted((Path(p) for p in paths), key=rank):
        try:
            if path.suffix.casefold() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
                entries = payload.get("Log", []) if isinstance(payload, dict) else []
                log = "\n".join(str(item) for item in entries) if isinstance(entries, list) else str(entries)
            else:
                log = path.read_text(encoding="utf-8-sig", errors="replace")
            if "Pulse output 1" in log:
                return parse_acquisition_log(log), str(path)
        except (OSError, ValueError):
            continue
    return {}, ""


def pulses_from_analog(path: Path, log_paths: Iterable[Path] = ()) -> tuple[np.ndarray, dict[str, object]]:
    """Pulse onsets (ms from the first analog sample) and where every value came from."""

    path = Path(path)
    log, log_path = read_log(log_paths)
    period = log.get("analog_sample_period_ms")
    info: dict[str, object] = {"pulse_file": str(path), "log_file": log_path,
                               "stimulator_enabled": log.get("stimulator_enabled"),
                               "log_period_1_ms": log.get("period_1_ms")}
    if period:
        info["sample_period_ms"], info["sample_period_source"] = float(period), "acquisition_log"
    else:
        info["sample_period_ms"], info["sample_period_source"] = DEFAULT_ANALOG_SAMPLE_PERIOD_MS, "device_default_unconfirmed"
    if path.stat().st_size > MAX_PULSE_FILE_BYTES:
        info["status"] = "skipped_too_large"
        return np.array([], dtype=float), info
    signal = load_analog(path)
    indices = detect_stimulus_pulses(signal, sample_period_ms=float(info["sample_period_ms"]))
    info["status"] = "read" if len(indices) else "read_no_valid_pulses"
    return indices.astype(float) * float(info["sample_period_ms"]), info


def pulses_from_csv(path: Path) -> np.ndarray:
    """Pulse times in ms from a CSV: a ``pulse_time_ms`` column, or the first numeric column (with or without header)."""

    path = Path(path)
    raw = pd.read_csv(path, header=None, sep=r"[,;\t]", engine="python", dtype=str, skip_blank_lines=True)
    names = [str(value).strip().casefold() for value in raw.iloc[0]] if len(raw) else []
    for index, name in enumerate(names):
        if name in {"pulse_time_ms", "time_ms", "pulse_ms", "pulses_ms"}:
            values = pd.to_numeric(raw.iloc[1:, index], errors="coerce").dropna().to_numpy(float)
            return np.sort(values)
    for column in raw.columns:
        values = pd.to_numeric(raw[column], errors="coerce")
        if values.notna().sum():
            return np.sort(values.dropna().to_numpy(float))
    raise ValueError(f"No numeric pulse times in {path}")
