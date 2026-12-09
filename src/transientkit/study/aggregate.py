"""Recording -> preparation aggregation, condition pairing within a preparation, and design checks.

Aggregation never crosses comparison strata: one preparation value is the
median of the recordings of one preparation x condition x channel x protocol
x frequency x rhythm group x beat stratum x metric. Pairing is exact on those
keys (one reference-condition and one treatment value of the same
preparation); technical repeats must be aggregated first. The design check
flags duplicated preparation cells, missing sessions and a group completely
confounded with session (or date).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

import numpy as np

from ..rhythm import rhythm_group

AGGREGATION_KEYS = ("analysis_id", "preparation_id", "condition", "channel", "protocol", "confirmed_frequency_hz",
                    "rhythm_group", "beat_stratum", "metric_name")
PAIR_KEYS = ("preparation_id", "channel", "protocol", "confirmed_frequency_hz", "rhythm_group", "beat_stratum",
             "metric_name")
AGGREGATION_METHOD = "median"
AGGREGATION_RULE_VERSION = "1.0.0"


def aggregation_rule_hash(method: str = AGGREGATION_METHOD, version: str = AGGREGATION_RULE_VERSION) -> str:
    payload = json.dumps({"method": method, "version": version}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationMetric:
    analysis_id: str
    observation_id: str
    preparation_id: str
    group: str
    condition: str
    channel: str
    protocol: str
    confirmed_frequency_hz: float
    rhythm_group: str
    beat_stratum: str
    metric_name: str
    metric_value: float
    aggregation_rule: str
    aggregation_rule_hash: str
    n_recordings: int
    dispersion_iqr: float
    recording_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    acquisition_dates: tuple[str, ...]
    dose_values: tuple[float, ...] = ()
    dose_unit: str | None = None
    pooled_across_doses: bool = False

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _observation_id(key: tuple, metric: str) -> str:
    payload = json.dumps([*key, metric], ensure_ascii=False, separators=(",", ":"), default=str)
    return "prepobs_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def aggregate_preparations(rows: Iterable[Mapping[str, object]]) -> list[PreparationMetric]:
    """Median of the included recordings per preparation cell (recordings with missing keys are left out)."""

    groups: dict[tuple, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        if row.get("included") is not True:
            continue
        if any(row.get(key) in {None, ""} for key in AGGREGATION_KEYS):
            continue
        try:
            value = float(row.get("metric_value"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        groups[tuple(row.get(key) for key in AGGREGATION_KEYS)].append(row)
    rule_hash = aggregation_rule_hash()
    metrics = []
    for key, group in groups.items():
        labels = {str(row.get("group") or "") for row in group}
        if len(labels) != 1 or "" in labels:
            continue  # a preparation in two groups is never aggregated
        values = np.asarray([float(row["metric_value"]) for row in group], dtype=float)
        q25, q75 = np.percentile(values, [25, 75])
        mapping = dict(zip(AGGREGATION_KEYS, key))
        dose_pairs = {(float(row["dose_value"]), str(row.get("dose_unit") or "")) for row in group
                      if row.get("dose_value") not in {None, ""}}
        units = {unit for _, unit in dose_pairs if unit}
        if len(units) > 1:
            continue  # dose unit conflict
        doses = tuple(sorted({value for value, _ in dose_pairs}))
        metrics.append(PreparationMetric(
            analysis_id=str(mapping["analysis_id"]), observation_id=_observation_id(key, str(mapping["metric_name"])),
            preparation_id=str(mapping["preparation_id"]), group=next(iter(labels)),
            condition=str(mapping["condition"]), channel=str(mapping["channel"]), protocol=str(mapping["protocol"]),
            confirmed_frequency_hz=float(mapping["confirmed_frequency_hz"]), rhythm_group=str(mapping["rhythm_group"]),
            beat_stratum=str(mapping["beat_stratum"]), metric_name=str(mapping["metric_name"]),
            metric_value=float(np.median(values)), aggregation_rule=AGGREGATION_METHOD, aggregation_rule_hash=rule_hash,
            n_recordings=len({str(row["recording_id"]) for row in group}), dispersion_iqr=float(q75 - q25),
            recording_ids=tuple(sorted({str(row["recording_id"]) for row in group})),
            session_ids=tuple(sorted({str(row.get("session_id")) for row in group if row.get("session_id")})),
            acquisition_dates=tuple(sorted({str(row.get("acquisition_date")) for row in group if row.get("acquisition_date")})),
            dose_values=doses, dose_unit=next(iter(units), None), pooled_across_doses=len(doses) > 1,
        ))
    return metrics


@dataclass(frozen=True)
class ConditionPair:
    pair_id: str
    preparation_id: str
    group: str
    channel: str
    protocol: str
    confirmed_frequency_hz: float
    rhythm_group: str
    beat_stratum: str
    metric_name: str
    reference_observation_id: str
    treatment_observation_id: str
    reference_recording_ids: tuple[str, ...]
    treatment_recording_ids: tuple[str, ...]
    reference_value: float
    treatment_value: float
    delta: float
    treatment_dose_value: float | None
    treatment_dose_unit: str | None
    treatment_dose_values: tuple[float, ...] = ()
    pooled_across_doses: bool = False
    session_ids: tuple[str, ...] = ()
    acquisition_dates: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _text(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    return "" if value is None else str(value).strip()


def _frequency(row: Mapping[str, object]) -> float | None:
    try:
        value = float(row.get("confirmed_frequency_hz"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def comparability_issues(left: Mapping[str, object], right: Mapping[str, object], conditions: tuple[str, str]) -> list[str]:
    """Reasons why two preparation values must not form a pair (empty when they may)."""

    issues: list[str] = []
    for field in ("channel", "protocol"):
        first, second = _text(left, field).casefold(), _text(right, field).casefold()
        if not first or not second:
            issues.append(f"missing_{field}")
        elif first != second:
            issues.append(f"different_{field}")
    f1, f2 = _frequency(left), _frequency(right)
    if f1 is None or f2 is None:
        issues.append("missing_confirmed_frequency")
    elif f1 != f2:
        issues.append("different_frequency")
    r1 = _text(left, "rhythm_group").casefold() or rhythm_group(left.get("rhythm_class"))
    r2 = _text(right, "rhythm_group").casefold() or rhythm_group(right.get("rhythm_class"))
    r1 = r1 if r1 in {"uniform", "alternant"} else "unresolved"
    r2 = r2 if r2 in {"uniform", "alternant"} else "unresolved"
    if "unresolved" in {r1, r2}:
        issues.append("unresolved_rhythm")
    elif r1 != r2:
        issues.append("rhythm_transition")
    elif r1 == "alternant":
        b1, b2 = _text(left, "beat_stratum").casefold(), _text(right, "beat_stratum").casefold()
        if not b1 or not b2:
            issues.append("missing_beat_stratum")
        elif b1 != b2:
            issues.append("different_beat_stratum")
    p1, p2 = _text(left, "preparation_id").casefold(), _text(right, "preparation_id").casefold()
    if not p1 or not p2:
        issues.append("missing_preparation_id")
    elif p1 != p2:
        issues.append("different_preparation")
    if {_text(left, "condition"), _text(right, "condition")} != set(conditions):
        issues.append("not_reference_treatment_pair")
    if _text(left, "group") and _text(right, "group") and _text(left, "group") != _text(right, "group"):
        issues.append("group_conflict")
    return issues


def _pair_id(reference_id: str, treatment_id: str, metric: str) -> str:
    payload = json.dumps([reference_id, treatment_id, metric], separators=(",", ":"))
    return "pair_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def build_pairs(rows: Iterable[Mapping[str, object]], conditions: tuple[str, str]) -> list[ConditionPair]:
    """Pair unique preparation-level observations of the two conditions without crossing strata."""

    base, treatment = conditions
    valid = []
    for source in rows:
        row = dict(source)
        row["rhythm_group"] = _text(row, "rhythm_group") or rhythm_group(row.get("rhythm_class"))
        row["beat_stratum"] = _text(row, "beat_stratum") or ("all" if row["rhythm_group"] == "uniform" else "")
        row["confirmed_frequency_hz"] = _frequency(row)
        if (not _text(row, "observation_id") or _text(row, "condition") not in {base, treatment}
                or any(row.get(key) in {None, ""} for key in PAIR_KEYS)):
            continue
        if row["rhythm_group"] not in {"uniform", "alternant"}:
            continue
        valid.append(row)
    strict: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for row in valid:
        strict[tuple(row.get(key) for key in PAIR_KEYS)][_text(row, "condition")].append(row)
    pairs = []
    for key, by_condition in strict.items():
        left_rows, right_rows = by_condition.get(base, []), by_condition.get(treatment, [])
        if len(left_rows) != 1 or len(right_rows) != 1:
            continue  # missing counterpart, or technical repeats not aggregated
        left, right = left_rows[0], right_rows[0]
        if comparability_issues(left, right, conditions):
            continue
        doses = tuple(sorted({float(v) for v in (right.get("dose_values") or ()) if v not in {None, ""}}))
        left_id, right_id = _text(left, "observation_id"), _text(right, "observation_id")
        sessions = sorted({str(s) for row in (left, right) for s in (row.get("session_ids") or ()) if s})
        dates = sorted({str(d) for row in (left, right) for d in (row.get("acquisition_dates") or ()) if d})
        pairs.append(ConditionPair(
            pair_id=_pair_id(left_id, right_id, str(left["metric_name"])), preparation_id=str(left["preparation_id"]),
            group=_text(left, "group"), channel=str(left["channel"]), protocol=str(left["protocol"]),
            confirmed_frequency_hz=float(left["confirmed_frequency_hz"]), rhythm_group=str(left["rhythm_group"]),
            beat_stratum=str(left["beat_stratum"]), metric_name=str(left["metric_name"]),
            reference_observation_id=left_id, treatment_observation_id=right_id,
            reference_recording_ids=tuple(left.get("recording_ids") or ()),
            treatment_recording_ids=tuple(right.get("recording_ids") or ()),
            reference_value=float(left["metric_value"]), treatment_value=float(right["metric_value"]),
            delta=float(right["metric_value"]) - float(left["metric_value"]),
            treatment_dose_value=doses[0] if len(doses) == 1 else None,
            treatment_dose_unit=_text(right, "dose_unit") or None, treatment_dose_values=doses,
            pooled_across_doses=len(doses) > 1, session_ids=tuple(sessions), acquisition_dates=tuple(dates),
        ))
    return pairs


OBSERVATION_KEY = ("preparation_id", "condition", "channel", "protocol", "confirmed_frequency_hz", "rhythm_group",
                   "beat_stratum", "metric_name")


@dataclass(frozen=True)
class DesignIssue:
    severity: str
    code: str
    message: str
    affected_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def audit_design(rows: Iterable[Mapping[str, object]]) -> list[DesignIssue]:
    """Pre-flight checks of the inferential design; no test is run."""

    observations = list(rows)
    issues: list[DesignIssue] = []
    keys = [tuple(row.get(field) for field in OBSERVATION_KEY) for row in observations]
    for key, count in Counter(keys).items():
        if count > 1:
            affected = tuple(str(row.get("observation_id") or "") for row, k in zip(observations, keys) if k == key)
            issues.append(DesignIssue("error", "duplicate_preparation_cell",
                                      f"{count} observations for the same preparation/cell; possible pseudoreplication.",
                                      affected))

    def values(row, plural, singular):
        v = row.get(plural)
        if isinstance(v, (list, tuple)):
            return tuple(str(x) for x in v if x)
        return (str(row[singular]),) if row.get(singular) else ()

    missing = tuple(str(row.get("observation_id") or "") for row in observations if not values(row, "session_ids", "session_id"))
    if missing:
        issues.append(DesignIssue("error", "missing_session_id",
                                  "Session confounding cannot be audited without session_id.", missing))
    by_session: dict[str, set[str]] = defaultdict(set)
    for row in observations:
        label = str(row.get("group") or "")
        for session in values(row, "session_ids", "session_id"):
            if label:
                by_session[session].add(label)
    labels = set().union(*by_session.values()) if by_session else set()
    if len(labels) > 1 and by_session and all(len(v) == 1 for v in by_session.values()):
        issues.append(DesignIssue("error", "group_session_complete_confounding",
                                  "Every session contains a single group; the group effect cannot be separated from "
                                  "the session effect.", tuple(sorted(by_session))))
    by_date: dict[str, set[str]] = defaultdict(set)
    for row in observations:
        label = str(row.get("group") or "")
        for date in values(row, "acquisition_dates", "acquisition_date"):
            if label:
                by_date[date].add(label)
    if by_date and len(set().union(*by_date.values())) > 1 and all(len(v) == 1 for v in by_date.values()):
        issues.append(DesignIssue("warning", "group_date_complete_confounding",
                                  "Every date holds a single group; report it and do not read it as a resolved control.",
                                  tuple(sorted(by_date))))
    return issues
