"""Generic, non-destructive quality-control assertions."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping


QC_DIMENSIONS = {"integrity", "measurement", "eligibility"}
OPERATORS = {"not_null", "eq", "in", "min", "max", "between"}


@dataclass(frozen=True)
class QCRule:
    rule_id: str
    dimension: str
    field: str
    operator: str
    expected: object
    severity: str = "exclude_from_confirmatory"

    def __post_init__(self) -> None:
        if self.dimension not in QC_DIMENSIONS:
            raise ValueError(f"Invalid QC dimension: {self.dimension}")
        if self.operator not in OPERATORS:
            raise ValueError(f"Invalid QC operator: {self.operator}")


@dataclass(frozen=True)
class QCAssertion:
    qc_id: str
    entity_type: str
    entity_id: str
    qc_dimension: str
    rule_id: str
    field: str
    status: str
    observed_value: object
    expected_value: object
    severity: str
    rule_set_version: str
    review_status: str = "not_reviewed"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _missing(value: object) -> bool:
    return value is None or value == "" or (isinstance(value, float) and math.isnan(value))


def _evaluate(value: object, rule: QCRule) -> str:
    if rule.operator == "not_null":
        return "fail" if _missing(value) else "pass"
    if _missing(value):
        return "not_evaluable"
    if rule.operator == "eq":
        passed = value == rule.expected
    elif rule.operator == "in":
        passed = value in rule.expected  # type: ignore[operator]
    else:
        try:
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "not_evaluable"
        if rule.operator == "min":
            passed = numeric >= float(rule.expected)  # type: ignore[arg-type]
        elif rule.operator == "max":
            passed = numeric <= float(rule.expected)  # type: ignore[arg-type]
        else:
            lower, upper = rule.expected  # type: ignore[misc]
            passed = float(lower) <= numeric <= float(upper)
    return "pass" if passed else "fail"


def evaluate_qc(
    entity_type: str,
    entity_id: str,
    observation: Mapping[str, object],
    rules: Iterable[QCRule],
    *,
    rule_set_version: str,
) -> list[QCAssertion]:
    """Evaluate every rule and return every assertion, including failures."""

    assertions: list[QCAssertion] = []
    for rule in rules:
        value = observation.get(rule.field)
        assertions.append(QCAssertion(
            qc_id=f"qc:{rule_set_version}:{rule.rule_id}:{entity_type}:{entity_id}",
            entity_type=entity_type,
            entity_id=entity_id,
            qc_dimension=rule.dimension,
            rule_id=rule.rule_id,
            field=rule.field,
            status=_evaluate(value, rule),
            observed_value=value,
            expected_value=rule.expected,
            severity=rule.severity,
            rule_set_version=rule_set_version,
        ))
    return assertions


def confirmatory_eligibility(assertions: Iterable[QCAssertion]) -> tuple[bool, tuple[str, ...]]:
    """Summarise assertions without mutating or dropping their entities."""

    blocking = tuple(
        assertion.rule_id
        for assertion in assertions
        if assertion.severity == "exclude_from_confirmatory" and assertion.status != "pass"
    )
    return not blocking, blocking
