import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transientkit.qc import QCRule, confirmatory_eligibility, evaluate_qc  # noqa: E402


RULES = [
    QCRule("frame_count", "integrity", "frame_count", "min", 100),
    QCRule("resolved_beats", "measurement", "n_resolved", "min", 5),
    QCRule("roi_approved", "eligibility", "roi_status", "eq", "approved"),
]


def test_qc_returns_pass_and_fail_rows_without_dropping_entity() -> None:
    assertions = evaluate_qc(
        "channel", "trace_1/voltage",
        {"frame_count": 200, "n_resolved": 3, "roi_status": "approved"},
        RULES, rule_set_version="test_v1",
    )
    assert len(assertions) == 3
    assert [item.status for item in assertions] == ["pass", "fail", "pass"]
    eligible, reasons = confirmatory_eligibility(assertions)
    assert eligible is False
    assert reasons == ("resolved_beats",)


def test_missing_value_is_not_evaluable_and_never_silently_passes() -> None:
    assertions = evaluate_qc(
        "channel", "trace_1/voltage", {}, RULES,
        rule_set_version="test_v1",
    )
    assert [item.status for item in assertions] == ["not_evaluable"] * 3
    assert confirmatory_eligibility(assertions)[0] is False


def test_nonblocking_warning_does_not_exclude_confirmatory_observation() -> None:
    rules = [QCRule("optional_tau", "measurement", "tau_r2", "min", 0.8, severity="report_only")]
    assertions = evaluate_qc("beat", "b1", {"tau_r2": 0.2}, rules, rule_set_version="v1")
    assert assertions[0].status == "fail"
    assert confirmatory_eligibility(assertions) == (True, ())


def test_qc_ids_include_rule_set_version() -> None:
    first = evaluate_qc("beat", "b1", {"x": 1}, [QCRule("x", "measurement", "x", "eq", 1)], rule_set_version="v1")[0]
    second = evaluate_qc("beat", "b1", {"x": 1}, [QCRule("x", "measurement", "x", "eq", 1)], rule_set_version="v2")[0]
    assert first.qc_id != second.qc_id
