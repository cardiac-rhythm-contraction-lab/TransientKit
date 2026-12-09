"""Preparation-level inference: exact rank tests, bootstrap intervals and Benjamini–Hochberg.

The preparation is the unit: beats are aggregated to recordings and
recordings to preparations before any test, and no test treats beats or
recordings as n.

Three contrasts per stratum (channel x protocol x frequency x rhythm group x
beat stratum x metric):

* between groups within a condition: ``median(test) - median(reference)``,
  exact two-sided permutation p of the rank-sum statistic;
* the treatment within a preparation, per group: median paired delta
  (``treatment - reference``), exact signed-rank p;
* the treatment effect between groups: ``median(delta test) - median(delta
  reference)``, exact rank-sum p.

Confidence intervals are percentile bootstraps over preparations (or pairs)
with a deterministic seed per stratum: the first 8 bytes, little-endian, of
SHA-256 of ``repr(seed_key(stratum key))``.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

import numpy as np
from scipy import stats

STRATUM_KEYS = ("channel", "protocol", "confirmed_frequency_hz", "rhythm_group", "beat_stratum", "metric_name")


def seed_key(key: tuple) -> tuple:
    """The tuple whose ``repr`` seeds the bootstrap and names the contrast (identity by default)."""

    return key


def stable_hash(key: tuple, length: int = 16) -> str:
    return hashlib.sha256(repr(seed_key(key)).encode()).hexdigest()[:length]


@dataclass(frozen=True)
class Policy:
    minimum_n: int = 3
    p_method: str = "exact_permutation_midrank"
    bootstrap_iterations: int = 5000
    bootstrap_percentiles: tuple[float, float] = (2.5, 97.5)
    qc_only_metrics: tuple[str, ...] = ("tau_n_points", "tau_r2")
    primary_family_label: str = "primary"
    family_rule_version: str = "METRIC_v1"
    main_scheme: str = "all_doses"
    descriptive_schemes: tuple[str, ...] = ()
    leave_one_out_q: float = 0.10

    @classmethod
    def from_experiment(cls, experiment: Mapping, main_scheme: str, descriptive: Iterable[str]) -> "Policy":
        m, s = experiment["multiplicity"], experiment["statistics"]
        return cls(minimum_n=int(m["minimum_n"]), p_method=str(s["p_method"]),
                   bootstrap_iterations=int(s["bootstrap_iterations"]),
                   bootstrap_percentiles=tuple(float(v) for v in s["bootstrap_percentiles"]),
                   qc_only_metrics=tuple(m["qc_only_metrics"]), primary_family_label=str(m["primary_family_label"]),
                   family_rule_version=str(m["family_rule_version"]), main_scheme=main_scheme,
                   descriptive_schemes=tuple(descriptive), leave_one_out_q=float(s["leave_one_out_q"]))


def _seed(parts: tuple) -> int:
    digest = hashlib.sha256(repr(seed_key(parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def bootstrap_ci(left: np.ndarray, right: np.ndarray | None, *, paired: bool, seed_parts: tuple, policy: Policy,
                 iterations: int | None = None) -> tuple[float, float]:
    iterations = policy.bootstrap_iterations if iterations is None else iterations
    rng = np.random.default_rng(_seed(seed_parts))
    if paired:
        if len(left) < 2:
            return float("nan"), float("nan")
        estimates = np.median(rng.choice(left, size=(iterations, len(left)), replace=True), axis=1)
    else:
        if right is None or len(left) < 2 or len(right) < 2:
            return float("nan"), float("nan")
        left_samples = np.median(rng.choice(left, size=(iterations, len(left)), replace=True), axis=1)
        right_samples = np.median(rng.choice(right, size=(iterations, len(right)), replace=True), axis=1)
        estimates = right_samples - left_samples
    low, high = np.percentile(estimates, list(policy.bootstrap_percentiles))
    return float(low), float(high)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg q-values; non-finite p-values stay NaN and are not counted."""

    values = np.asarray(p_values, dtype=float)
    q = np.full(len(values), np.nan)
    finite = np.isfinite(values)
    n = int(finite.sum())
    if n:
        v = values[finite]
        order = np.argsort(v)
        ranked = v[order] * n / np.arange(1, n + 1)
        adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(n)
        out[order] = np.minimum(adjusted, 1)
        q[finite] = out
    return q


def _doubled_midranks(values: np.ndarray) -> np.ndarray:
    return np.rint(2 * stats.rankdata(values)).astype(np.int64)


def exact_rank_sum_p(left: np.ndarray, right: np.ndarray) -> float:
    """Exact two-sided permutation p of the rank-sum statistic, mid-ranks for ties.

    The distribution over all relabellings is built by dynamic programming on
    integer doubled mid-ranks: exact for any n and with ties, no random numbers.
    p = P(|T - E[T]| >= |t - E[T]|).
    """

    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if not len(left) or not len(right):
        return float("nan")
    ranks = _doubled_midranks(np.concatenate([left, right]))
    n_right, total_n = len(right), len(ranks)
    observed = int(ranks[len(left):].sum())
    total = int(ranks.sum())
    counts = np.zeros((n_right + 1, total + 1))
    counts[0, 0] = 1.0
    for value in ranks:
        counts[1:, value:] = counts[1:, value:] + counts[:-1, :total + 1 - value]
    distribution = counts[n_right]
    mean = n_right * total / total_n
    sums = np.arange(total + 1)
    return float(distribution[np.abs(sums - mean) >= abs(observed - mean) - 1e-9].sum() / distribution.sum())


def exact_signed_rank_p(deltas: np.ndarray) -> float:
    """Exact two-sided permutation p of the signed-rank statistic (zeros dropped, mid-ranks)."""

    d = np.asarray(deltas, dtype=float)
    d = d[d != 0]
    if not len(d):
        return float("nan")
    ranks = _doubled_midranks(np.abs(d))
    total = int(ranks.sum())
    observed = int(ranks[d > 0].sum())
    distribution = np.zeros(total + 1)
    distribution[0] = 1.0
    for value in ranks:
        shifted = distribution.copy()
        shifted[value:] += distribution[:total + 1 - value]
        distribution = shifted
    sums = np.arange(total + 1)
    mean = total / 2
    return float(distribution[np.abs(sums - mean) >= abs(observed - mean) - 1e-9].sum() / distribution.sum())


@dataclass(frozen=True)
class Comparison:
    analysis_id: str
    contrast_id: str
    contrast_type: str
    outcome: str
    formula: str
    estimand: str
    unit_of_inference: str
    channel: str
    protocol: str
    confirmed_frequency_hz: float
    rhythm_group: str
    beat_stratum: str
    condition: str
    n_recordings: int
    n_preparations: int
    n_sessions: int
    n_reference: int
    n_test: int
    estimate: float
    confidence_interval_low: float
    confidence_interval_high: float
    p_value: float
    p_method: str
    multiplicity_family: str
    method: str
    analysis_status: str
    software_environment_hash: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _stratum(row: Mapping[str, object]) -> tuple:
    return tuple(row.get(key) for key in STRATUM_KEYS)


def _sessions(rows: Iterable[Mapping[str, object]]) -> set[str]:
    sessions: set[str] = set()
    for row in rows:
        values = row.get("session_ids")
        if isinstance(values, (list, tuple)):
            sessions.update(str(v) for v in values if v)
        elif row.get("session_id"):
            sessions.add(str(row["session_id"]))
    return sessions


def _recording_count(rows: Iterable[Mapping[str, object]]) -> int:
    identifiers: set[str] = set()
    fallback = 0
    for row in rows:
        values = row.get("recording_ids")
        if isinstance(values, (list, tuple)):
            identifiers.update(str(v) for v in values if v)
        else:
            fallback += int(row.get("n_recordings") or 0)
    return len(identifiers) or fallback


def contrast_names(groups: tuple[str, str], conditions: tuple[str, str]) -> dict[str, str]:
    reference, test = groups
    base, treatment = conditions
    return {
        "group": f"{reference}_vs_{test}",
        "paired": f"{base}_vs_{treatment}_paired",
        "delta": f"{treatment}_delta_{reference}_vs_{test}",
    }


def build_comparisons(preparation_metrics, pairs, *, analysis_id: str, environment_hash: str, groups: tuple[str, str],
                      conditions: tuple[str, str], policy: Policy) -> tuple[Comparison, ...]:
    """Same-frequency, same-stratum contrasts at the preparation level."""

    reference, test = groups
    base, treatment = conditions
    names = contrast_names(groups, conditions)
    prep, pairs = list(preparation_metrics), list(pairs)
    rows: list[Comparison] = []

    def status(n: int) -> str:
        return "inferential" if n >= policy.minimum_n else "descriptive_only_small_n"

    by_condition: dict[tuple, list] = {}
    for row in prep:
        by_condition.setdefault((*_stratum(row), str(row.get("condition") or "")), []).append(row)
    for key, group in sorted(by_condition.items(), key=lambda item: repr(item[0])):
        ref = [r for r in group if str(r.get("group")) == reference]
        tst = [r for r in group if str(r.get("group")) == test]
        if not ref or not tst:
            continue
        left = np.asarray([float(r["metric_value"]) for r in ref], dtype=float)
        right = np.asarray([float(r["metric_value"]) for r in tst], dtype=float)
        stratum = dict(zip(STRATUM_KEYS, key[:-1]))
        condition = str(key[-1])
        low, high = bootstrap_ci(left, right, paired=False, seed_parts=key, policy=policy)
        rows.append(Comparison(
            analysis_id, "group_" + stable_hash(key), names["group"], str(stratum["metric_name"]),
            "metric_value ~ group (within exact frequency/condition/rhythm stratum)",
            f"median({test})-median({reference})", "preparation_id", str(stratum["channel"]), str(stratum["protocol"]),
            float(stratum["confirmed_frequency_hz"]), str(stratum["rhythm_group"]), str(stratum["beat_stratum"]),
            condition, _recording_count(group), len(group), len(_sessions(group)), len(ref), len(tst),
            float(np.median(right) - np.median(left)), low, high, exact_rank_sum_p(left, right), policy.p_method,
            f"group:{condition}:{stratum['metric_name']}", "Mann-Whitney U + preparation bootstrap CI",
            status(min(len(ref), len(tst))), environment_hash,
        ))

    by_pair: dict[tuple, list] = {}
    for row in pairs:
        by_pair.setdefault((*_stratum(row), str(row.get("group") or "")), []).append(row)
    for key, group in sorted(by_pair.items(), key=lambda item: repr(item[0])):
        deltas = np.asarray([float(r["delta"]) for r in group], dtype=float)
        stratum = dict(zip(STRATUM_KEYS, key[:-1]))
        label = str(key[-1])
        low, high = bootstrap_ci(deltas, None, paired=True, seed_parts=key, policy=policy)
        recordings = {str(r) for row in group for f in ("reference_recording_ids", "treatment_recording_ids")
                      for r in (row.get(f) or ())}
        rows.append(Comparison(
            analysis_id, "condition_paired_" + stable_hash(key), names["paired"], str(stratum["metric_name"]),
            f"{treatment}_value - {base}_value within preparation", f"median paired delta ({treatment}-{base})",
            "preparation_id", str(stratum["channel"]), str(stratum["protocol"]), float(stratum["confirmed_frequency_hz"]),
            str(stratum["rhythm_group"]), str(stratum["beat_stratum"]), "paired", len(recordings), len(group),
            len(_sessions(group)), len(group) if label == reference else 0, len(group) if label == test else 0,
            float(np.median(deltas)), low, high, exact_signed_rank_p(deltas) if len(deltas) >= 2 else np.nan,
            policy.p_method, f"paired_{treatment}:{label}:{stratum['metric_name']}",
            "Wilcoxon signed-rank + paired preparation bootstrap CI", status(len(group)), environment_hash,
        ))

    by_delta: dict[tuple, list] = {}
    for row in pairs:
        by_delta.setdefault(_stratum(row), []).append(row)
    for key, group in sorted(by_delta.items(), key=lambda item: repr(item[0])):
        ref = [r for r in group if str(r.get("group") or "") == reference]
        tst = [r for r in group if str(r.get("group") or "") == test]
        if not ref or not tst:
            continue
        left = np.asarray([float(r["delta"]) for r in ref], dtype=float)
        right = np.asarray([float(r["delta"]) for r in tst], dtype=float)
        stratum = dict(zip(STRATUM_KEYS, key))
        low, high = bootstrap_ci(left, right, paired=False, seed_parts=(*key, "delta"), policy=policy)
        recordings = {str(r) for row in group for f in ("reference_recording_ids", "treatment_recording_ids")
                      for r in (row.get(f) or ())}
        rows.append(Comparison(
            analysis_id, "delta_group_" + stable_hash(key), names["delta"], str(stratum["metric_name"]),
            "paired_delta ~ group (within exact frequency/rhythm stratum)",
            f"median(delta {test})-median(delta {reference})", "preparation_id", str(stratum["channel"]),
            str(stratum["protocol"]), float(stratum["confirmed_frequency_hz"]), str(stratum["rhythm_group"]),
            str(stratum["beat_stratum"]), "paired_delta", len(recordings), len(group), len(_sessions(group)),
            len(ref), len(tst), float(np.median(right) - np.median(left)), low, high, exact_rank_sum_p(left, right),
            policy.p_method, f"delta_group:{stratum['metric_name']}", "Mann-Whitney U + preparation bootstrap CI",
            status(min(len(ref), len(tst))), environment_hash,
        ))
    return tuple(rows)
