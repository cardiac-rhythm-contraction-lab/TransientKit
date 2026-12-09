"""One multiplicity rule for every statistics table (rule METRIC).

One Benjamini–Hochberg family = one table x dose scheme x metric, pooled
across cohorts, contrast types, frequencies and conditions; the primary
metrics of a table form one family. A test enters BH only with a finite p,
n >= the minimum n per group or pair, a metric that is not QC-only, and a dose
scheme that is not descriptive. Rows left out keep their p (QC-only metrics get
none) and have ``q_family = NaN``.
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from .inference import Policy, benjamini_hochberg, exact_rank_sum_p, exact_signed_rank_p


def contrast_n(frame: pd.DataFrame, paired_type: str) -> pd.Series:
    """Smallest group (group contrasts) or number of pairs (paired contrasts)."""

    paired = frame.contrast_type.eq(paired_type)
    return pd.Series(np.where(paired, frame.n_preparations, np.minimum(frame.n_reference, frame.n_test)),
                     index=frame.index).astype(float)


def apply_family_rule(frame: pd.DataFrame, *, table: str, metric: pd.Series, p_col: str, scheme: pd.Series,
                      primary: pd.Series, policy: Policy, n: pd.Series | None = None,
                      q_col: str = "q_family") -> pd.DataFrame:
    out = frame.copy()
    qc_only = metric.isin(policy.qc_only_metrics)
    if qc_only.any():
        out.loc[qc_only, p_col] = np.nan
        if "p_method" in out:
            out.loc[qc_only, "p_method"] = np.nan
        if "analysis_status" in out:
            out.loc[qc_only, "analysis_status"] = "qc_only_no_inference"
    descriptive = scheme.isin(policy.descriptive_schemes)
    label = pd.Series(np.where(primary, policy.primary_family_label, "metric:" + metric.astype(str)), index=out.index)
    out["family"] = table + "|" + scheme.astype(str) + "|" + label
    in_bh = out[p_col].notna() & ~qc_only & ~descriptive
    if n is not None:
        in_bh &= n >= policy.minimum_n
    out[q_col] = np.nan
    for _, index in out[in_bh].groupby("family").groups.items():
        out.loc[index, q_col] = benjamini_hochberg(out.loc[index, p_col].to_numpy(dtype=float))
    out["n_family"] = in_bh.groupby(out["family"]).transform("sum").astype(int)
    out["family_rule_version"] = policy.family_rule_version
    if "p_method" in out:
        out.loc[out[p_col].isna(), "p_method"] = np.nan
    return out


def _dates(value: object) -> set[str]:
    """Dates of a row (a tuple, or its CSV text)."""

    if isinstance(value, str):
        value = ast.literal_eval(value) if value.strip() else ()
    return {str(v) for v in (value or ())}


def leave_one_out(contrasts: pd.DataFrame, preparation_metrics: pd.DataFrame, pairs: pd.DataFrame, *, policy: Policy,
                  groups: tuple[str, str], names: dict[str, str], table: str = "contrasts") -> pd.DataFrame:
    """Leave-one-preparation-out and leave-one-date-out for the main-scheme contrasts with q below the threshold.

    The contrast's exact p is recomputed on the remaining preparations (or
    pairs) and q recomputed inside its own family with the other p values
    fixed. Below the minimum n after a drop, p and q are NaN. The full-data p
    is recomputed and must equal the stored one.
    """

    reference, test = groups
    minimum = policy.minimum_n
    keys = ["cohort", "dose_scheme", "channel", "protocol", "confirmed_frequency_hz", "rhythm_group", "beat_stratum"]
    prep = preparation_metrics[preparation_metrics.dose_scheme.eq(policy.main_scheme)].copy()
    pair_rows = pairs[pairs.dose_scheme.eq(policy.main_scheme)] if len(pairs) else pairs
    columns = ["table", "family", "n_family", "family_rule_version", "cohort", "dose_scheme", "contrast_id",
               "contrast_type", "outcome", "confirmed_frequency_hz", "condition", "paired_group", "full_p_value",
               "full_q_family", "drop_kind", "dropped", "n_reference", "n_test", "estimate", "p_value", "q_family"]
    if contrasts.empty:
        return pd.DataFrame(columns=columns)
    targets = contrasts[contrasts.dose_scheme.eq(policy.main_scheme) & (contrasts.q_family < policy.leave_one_out_q)]
    in_bh = contrasts.q_family.notna()
    rows = []
    for index, t in targets.iterrows():
        between = t.contrast_type == names["group"]
        source = prep if between else pair_rows
        mask = pd.Series(True, index=source.index)
        for key in keys:
            mask &= source[key] == t[key]
        mask &= source.metric_name == t.outcome
        if between:
            mask &= source.condition == t.condition
            value_col = "metric_value"
        else:
            value_col = "delta"
            if t.contrast_type == names["paired"]:
                mask &= source.group.astype(str) == t.paired_group
        cell = source[mask].reset_index(drop=True)
        dates = cell.acquisition_dates.map(_dates)

        def evaluate(keep: pd.Series):
            k = cell[keep]
            if t.contrast_type == names["paired"]:
                d = k[value_col].to_numpy(float)
                p = exact_signed_rank_p(d) if len(d) >= minimum else np.nan
                return len(d), 0, float(np.median(d)) if len(d) else np.nan, p
            label = k.group.astype(str)
            ref, tst = k[label.eq(reference)][value_col].to_numpy(float), k[label.eq(test)][value_col].to_numpy(float)
            p = exact_rank_sum_p(ref, tst) if min(len(ref), len(tst)) >= minimum else np.nan
            return len(ref), len(tst), float(np.median(tst) - np.median(ref)) if len(ref) and len(tst) else np.nan, p

        _, _, _, full_p = evaluate(pd.Series(True, index=cell.index))
        if not np.isclose(full_p, t.p_value, rtol=0, atol=1e-9):
            raise ValueError(f"leave-one-out inputs do not reproduce p of {t.contrast_id}: {full_p} vs {t.p_value}")
        others = contrasts[(contrasts.family == t.family) & in_bh & (contrasts.index != index)].p_value.to_numpy(float)
        units = [("preparation", u, cell.preparation_id.eq(u)) for u in sorted(cell.preparation_id.unique())]
        units += [("acquisition_date", d, dates.map(lambda s, d=d: d in s)) for d in sorted(set().union(*dates))
                  if len(dates)]
        for kind, unit, drop in units:
            n_ref, n_tst, estimate, p = evaluate(~drop)
            q = float(benjamini_hochberg(np.r_[p, others])[0]) if np.isfinite(p) else np.nan
            rows.append(dict(table=table, family=t.family, n_family=t.n_family, family_rule_version=t.family_rule_version,
                             cohort=t.cohort, dose_scheme=t.dose_scheme, contrast_id=t.contrast_id,
                             contrast_type=t.contrast_type, outcome=t.outcome,
                             confirmed_frequency_hz=t.confirmed_frequency_hz, condition=t.condition,
                             paired_group=t.paired_group, full_p_value=t.p_value, full_q_family=t.q_family,
                             drop_kind=kind, dropped=unit, n_reference=n_ref, n_test=n_tst, estimate=estimate,
                             p_value=p, q_family=q))
    return pd.DataFrame(rows, columns=columns)
