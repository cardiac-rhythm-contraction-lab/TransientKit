"""The study folder: ``samples.csv``, ``experiment.yaml`` and ``decisions/``.

A study folder holds

* ``samples.csv``: one row per recording x channel (see ``SAMPLE_COLUMNS``);
* ``experiment.yaml``: the design (groups, conditions, doses, frequencies,
  protocols, metrics, multiplicity, lock and report options; see
  ``DEFAULT_EXPERIMENT``);
* ``decisions/`` (optional): the human decisions, one file per kind (see
  ``transientkit.study.decisions``).

``load_study(folder)`` reads and validates the three parts and returns a
``Study``. Paths inside ``samples.csv`` are relative to the study folder.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from . import decisions as D

KINDS = ("voltage", "calcium")
FILE_STATUSES = ("", "missing", "truncated")

# samples.csv: column -> (required, meaning)
SAMPLE_COLUMNS: dict[str, tuple[bool, str]] = {
    "recording": (True, "Recording label; the channels of one recording share it."),
    "channel": (True, "Channel label (unique within a recording), e.g. the camera channel name."),
    "kind": (True, "Signal kind: voltage or calcium."),
    "file": (False, "Trace (.npy or .csv, one value per frame) or video file/folder; blank when there is no trace."),
    "file_status": (False, "Why a row has no trace: missing (channel not recorded) or truncated (unusable file)."),
    "dt_ms": (False, "Frame period in ms; required for trace files (videos state their own)."),
    "roi": (False, "Video samples only: ROI file (.json, as the package saves them) to average inside; "
                   "blank = automatic ROI."),
    "group": (True, "Between-group factor (e.g. genotype or line)."),
    "condition": (True, "Within-preparation condition (e.g. baseline or drug)."),
    "dose": (False, "Dose of the treatment condition (numbers only); blank = experiment default."),
    "dose_unit": (False, "Unit of the dose (default from experiment.yaml)."),
    "preparation": (True, "Biological unit (one dish, slice, organoid ...); the statistical unit."),
    "session": (False, "Acquisition session (default: the preparation)."),
    "date": (False, "Acquisition date (used by leave-one-date-out and design checks)."),
    "protocol": (False, "Analysis set the recording belongs to (default 'main'); analysed separately."),
    "frequency_hz": (True, "Nominal pacing frequency in Hz."),
    "pacing_frequency_hz": (False, "Frequency confirmed from the pulse train (reported only; default frequency_hz)."),
    "pulses": (False, "File of stimulus pulse times in ms (.npy or .csv) on the pulse clock."),
    "start_frame": (False, "First analysed frame (default 0)."),
    "end_frame": (False, "Last analysed frame, inclusive (default the last frame)."),
    "start_time_ms": (False, "Pulse-clock time of start_frame (default start_frame x dt_ms)."),
}

DEFAULT_EXPERIMENT: dict[str, object] = {
    "name": "study",
    "groups": {"reference": None, "test": None},
    "conditions": {"reference": None, "treatment": None},
    "frequencies_hz": None,  # None = every frequency found in samples.csv
    "protocols": None,  # None = every protocol found, in order of appearance
    "doses": {
        "default": None, "unit": "",
        "schemes": [{"name": "all_doses", "doses": "all", "role": "main"}],
    },
    "metrics": {
        "voltage": {"primary": "APD75", "sensitivity": ["APD50", "APD90"]},
        "calcium": {"primary": "CTD75", "sensitivity": ["CTD50", "CTD90"]},
    },
    "multiplicity": {
        "method": "benjamini_hochberg",
        "family": "table x dose scheme x metric; the primary metrics of a table form one family",
        "primary_family_label": "primary",
        "family_rule_version": "METRIC_v1",
        "minimum_n": 3,
        "qc_only_metrics": ["tau_n_points", "tau_r2"],
    },
    "statistics": {
        "p_method": "exact_permutation_midrank",
        "bootstrap_iterations": 5000,
        "bootstrap_percentiles": [2.5, 97.5],
        "leave_one_out_q": 0.10,
        "leave_one_out_report_q": 0.05,
    },
    "lock": {"auto_approve_kinds": [], "require_rhythm": "uniform"},
    "rhythm": {"caution_codes": [], "caution_codes_broad": []},
    "report": {"preparation_table_frequencies_hz": None, "preparation_table_kind": "voltage"},
}

ROLES = ("main", "sensitivity", "descriptive")
# Optional samples.csv column read for the region analyses only (study.regions); not part of the samples table.
REFERENCE_COLUMN = "reference"


class StudyError(ValueError):
    """A problem with the study folder, explained for the user."""


@dataclass
class Study:
    folder: Path
    samples: pd.DataFrame
    experiment: dict
    decisions: D.Decisions
    warnings: list[str] = field(default_factory=list)
    regions: object = None                       # video.RegionOptions from experiment.yaml 'regions', or None
    reference_marks: dict = field(default_factory=dict)   # recording -> marked in the 'reference' column

    # Convenient views of the design -----------------------------------------------------------
    @property
    def groups(self) -> tuple[str, str]:
        g = self.experiment["groups"]
        return str(g["reference"]), str(g["test"])

    @property
    def conditions(self) -> tuple[str, str]:
        c = self.experiment["conditions"]
        return str(c["reference"]), str(c["treatment"])

    @property
    def frequencies(self) -> tuple[float, ...]:
        return tuple(float(f) for f in self.experiment["frequencies_hz"])

    @property
    def protocols(self) -> tuple[str, ...]:
        return tuple(str(p) for p in self.experiment["protocols"])

    @property
    def dose_schemes(self) -> list[dict]:
        return list(self.experiment["doses"]["schemes"])

    @property
    def main_scheme(self) -> str:
        return next(s["name"] for s in self.dose_schemes if s["role"] == "main")

    @property
    def descriptive_schemes(self) -> list[str]:
        return [s["name"] for s in self.dose_schemes if s["role"] == "descriptive"]

    @property
    def channel_kinds(self) -> dict[str, str]:
        """Channel label -> kind (one kind per label across the study)."""

        pairs = self.samples[["channel", "kind"]].drop_duplicates()
        return dict(zip(pairs.channel, pairs.kind))

    @property
    def channels(self) -> list[str]:
        """Channel labels, voltage first, in order of appearance."""

        kinds = self.channel_kinds
        order = list(dict.fromkeys(self.samples.channel))
        return sorted(order, key=lambda c: KINDS.index(kinds[c]))

    @property
    def cohorts(self) -> list[tuple[str, str, str]]:
        """(channel, protocol, cohort name): every channel x protocol, channel-major."""

        return [(c, p, cohort_name(c, p)) for c in self.channels for p in self.protocols]

    def primary_metric(self, kind: str) -> str:
        return str(self.experiment["metrics"][kind]["primary"])

    def sensitivity_metrics(self, kind: str) -> tuple[str, ...]:
        return tuple(self.experiment["metrics"][kind]["sensitivity"])


def cohort_name(channel: str, protocol: str) -> str:
    return f"{channel}_{protocol}"


def _merge(base: dict, override: Mapping) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if key not in out:
            raise StudyError(f"experiment.yaml: unknown key '{key}' (known: {', '.join(out)})")
        if isinstance(out[key], dict) and isinstance(value, Mapping) and key not in ("groups", "conditions"):
            if key == "metrics":
                merged = copy.deepcopy(out[key])
                for kind, spec in value.items():
                    merged[kind] = {**merged.get(kind, {}), **dict(spec)}
                out[key] = merged
            else:
                unknown = set(value) - set(out[key])
                if unknown:
                    raise StudyError(f"experiment.yaml: unknown keys in '{key}': {sorted(unknown)}")
                out[key] = {**out[key], **dict(value)}
        else:
            out[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
    return out


def _read_yaml(path: Path) -> dict:
    import yaml

    if not path.is_file():
        raise StudyError(f"{path.name} is missing: the study folder needs samples.csv and experiment.yaml")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise StudyError(f"experiment.yaml is not valid YAML: {error}") from None
    if not isinstance(raw, Mapping):
        raise StudyError("experiment.yaml must be a mapping of keys to values")
    return dict(raw)


def read_experiment(path: Path) -> dict:
    """The design of ``experiment.yaml`` (its optional ``regions`` section is read by ``read_region_section``)."""

    raw = _read_yaml(path)
    raw.pop("regions", None)
    return _merge(DEFAULT_EXPERIMENT, raw)


def read_region_section(path: Path) -> object:
    """The ``regions`` section of ``experiment.yaml`` (``None`` when absent)."""

    return _read_yaml(path).get("regions")


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def read_samples(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise StudyError(f"{path.name} is missing: the study folder needs samples.csv and experiment.yaml")
    samples = pd.read_csv(path, dtype=str, keep_default_na=False)
    samples.columns = [c.strip() for c in samples.columns]
    unknown = [c for c in samples.columns if c not in SAMPLE_COLUMNS and c != REFERENCE_COLUMN]
    if unknown:
        raise StudyError(f"samples.csv: unknown columns {unknown}; known: {list(SAMPLE_COLUMNS)}")
    missing = [c for c, (required, _) in SAMPLE_COLUMNS.items() if required and c not in samples.columns]
    if missing:
        raise StudyError(f"samples.csv: required columns missing: {missing}")
    for column in SAMPLE_COLUMNS:
        if column not in samples.columns:
            samples[column] = ""
        samples[column] = samples[column].map(_text)
    return samples[list(SAMPLE_COLUMNS)]


def _number(value: str, what: str, row: int) -> float | None:
    if value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        raise StudyError(f"samples.csv row {row}: {what} '{value}' is not a number") from None
    if not math.isfinite(number):
        raise StudyError(f"samples.csv row {row}: {what} must be finite")
    return number


def validate(samples: pd.DataFrame, experiment: dict, folder: Path) -> list[str]:
    """Check samples.csv against the design; return warnings (raises ``StudyError`` on errors)."""

    warnings: list[str] = []
    if samples.empty:
        raise StudyError("samples.csv has no rows")
    for i, row in enumerate(samples.to_dict("records"), start=2):
        for column, (required, _) in SAMPLE_COLUMNS.items():
            if required and not row[column]:
                raise StudyError(f"samples.csv row {i}: '{column}' is empty")
        if row["kind"] not in KINDS:
            raise StudyError(f"samples.csv row {i}: kind '{row['kind']}' must be voltage or calcium")
        if row["file_status"] not in FILE_STATUSES:
            raise StudyError(f"samples.csv row {i}: file_status '{row['file_status']}' must be blank, missing or truncated")
        if row["file"] and row["file_status"]:
            raise StudyError(f"samples.csv row {i}: a row with a file cannot have file_status '{row['file_status']}'")
        if row["file"] and not (folder / row["file"]).exists():
            raise StudyError(f"samples.csv row {i}: file {row['file']} does not exist")
        if row["roi"] and not (folder / row["roi"]).is_file():
            raise StudyError(f"samples.csv row {i}: ROI file {row['roi']} does not exist")
        if row["roi"] and not row["file"]:
            raise StudyError(f"samples.csv row {i}: an ROI needs a video file")
        if row["pulses"] and not (folder / row["pulses"]).exists():
            raise StudyError(f"samples.csv row {i}: pulses file {row['pulses']} does not exist")
        for column in ("dt_ms", "dose", "frequency_hz", "pacing_frequency_hz", "start_frame", "end_frame", "start_time_ms"):
            _number(row[column], column, i)
        suffix = Path(row["file"]).suffix.casefold()
        if row["file"] and suffix in (".csv", ".txt") and not row["dt_ms"]:
            raise StudyError(f"samples.csv row {i}: dt_ms is required for a trace file")
    duplicated = samples.duplicated(["recording", "channel"], keep=False)
    if duplicated.any():
        rows = samples[duplicated][["recording", "channel"]].drop_duplicates().to_dict("records")
        raise StudyError(f"samples.csv: recording x channel listed more than once: {rows[:5]}")
    kinds = samples.groupby("channel").kind.nunique()
    if (kinds > 1).any():
        raise StudyError(f"samples.csv: a channel label has two kinds: {list(kinds[kinds > 1].index)}")
    shared = ["group", "condition", "dose", "preparation", "session", "date", "protocol", "frequency_hz"]
    conflicts = samples.groupby("recording")[shared].nunique()
    bad = conflicts[(conflicts > 1).any(axis=1)]
    if len(bad):
        raise StudyError(f"samples.csv: the channels of a recording disagree on its design ({list(bad.index[:5])})")
    for key in ("groups", "conditions"):
        spec = experiment[key]
        names = ("reference", "test") if key == "groups" else ("reference", "treatment")
        if not isinstance(spec, Mapping) or any(not _text(spec.get(n)) for n in names):
            raise StudyError(f"experiment.yaml: '{key}' needs {names[0]} and {names[1]}")
        if _text(spec[names[0]]) == _text(spec[names[1]]):
            raise StudyError(f"experiment.yaml: the two {key} must differ")
    groups = {_text(v) for v in experiment["groups"].values()}
    conditions = {_text(v) for v in experiment["conditions"].values()}
    other = sorted(set(samples.group) - groups)
    if other:
        warnings.append(f"Groups not in the design are listed but not analysed: {other}")
    other = sorted(set(samples.condition) - conditions)
    if other:
        warnings.append(f"Conditions not in the design are listed but not analysed: {other}")
    schemes = experiment["doses"]["schemes"]
    if not schemes or [s.get("role") for s in schemes].count("main") != 1:
        raise StudyError("experiment.yaml: doses.schemes needs exactly one scheme with role main")
    for scheme in schemes:
        if scheme.get("role") not in ROLES:
            raise StudyError(f"experiment.yaml: dose scheme role '{scheme.get('role')}' must be one of {ROLES}")
        doses = scheme.get("doses", "all")
        if doses != "all" and not isinstance(doses, list):
            raise StudyError("experiment.yaml: a dose scheme's doses are 'all' or a list of numbers")
    for kind in KINDS:
        spec = experiment["metrics"].get(kind, {})
        if not spec.get("primary"):
            raise StudyError(f"experiment.yaml: metrics.{kind}.primary is missing")
    return warnings


def complete_experiment(samples: pd.DataFrame, experiment: dict) -> dict:
    """Fill design values left to the data (frequencies, protocols, report frequencies)."""

    experiment = copy.deepcopy(experiment)
    if experiment["frequencies_hz"] is None:
        experiment["frequencies_hz"] = sorted({float(f) for f in samples.frequency_hz})
    experiment["frequencies_hz"] = [float(f) for f in experiment["frequencies_hz"]]
    found = list(dict.fromkeys(samples.protocol))
    if experiment["protocols"] is None:
        experiment["protocols"] = found
    experiment["protocols"] = [str(p) for p in experiment["protocols"]]
    schemes = []
    for scheme in experiment["doses"]["schemes"]:
        scheme = dict(scheme)
        doses = scheme.get("doses", "all")
        scheme["doses"] = [] if doses in (None, "all", "") else [float(d) for d in doses]
        scheme.setdefault("label", "main" if scheme["role"] == "main" else f"{scheme['role']}_{scheme['name']}")
        schemes.append(scheme)
    experiment["doses"]["schemes"] = schemes
    report = experiment["report"]
    if report.get("preparation_table_frequencies_hz") is None:
        report["preparation_table_frequencies_hz"] = list(experiment["frequencies_hz"])
    return experiment


def load_study(folder: Path | str) -> Study:
    folder = Path(folder)
    if not folder.is_dir():
        raise StudyError(f"{folder} is not a folder")
    samples = read_samples(folder / "samples.csv")
    samples["protocol"] = samples.protocol.replace("", "main")
    samples["session"] = np.where(samples.session.eq(""), samples.preparation, samples.session)
    experiment = read_experiment(folder / "experiment.yaml")
    warnings = validate(samples, experiment, folder)
    experiment = complete_experiment(samples, experiment)
    if experiment["doses"]["unit"] in (None, ""):
        experiment["doses"]["unit"] = ""
    samples["dose_unit"] = np.where(samples.dose_unit.eq("") & samples.dose.ne(""), experiment["doses"]["unit"],
                                    samples.dose_unit)
    decisions = D.load_decisions(folder / "decisions", samples)
    study = Study(folder=folder, samples=samples, experiment=experiment, decisions=decisions, warnings=warnings)
    set_regions(study, read_region_section(folder / "experiment.yaml"))
    return study


def set_regions(study: Study, given) -> None:
    """``study.regions`` from a ``regions`` mapping (``None``: no region analysis) and the ``reference`` column."""

    from .regions import reference_marks, region_settings

    study.regions = region_settings(given)
    study.reference_marks = {}
    if study.regions is None or not study.regions.hotspots:
        return
    raw = pd.read_csv(study.folder / "samples.csv", dtype=str, keep_default_na=False)
    raw.columns = [c.strip() for c in raw.columns]
    if REFERENCE_COLUMN in raw.columns:
        values: dict[str, list[str]] = {}
        for recording, mark in zip(raw["recording"].map(_text), raw[REFERENCE_COLUMN].map(_text)):
            values.setdefault(recording, []).append(mark)
        study.reference_marks = reference_marks(values)


def is_study_folder(path: Path | str) -> bool:
    path = Path(path)
    return path.is_dir() and (path / "samples.csv").is_file()
