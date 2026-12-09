"""The tables of a single-video results folder (one folder, no per-channel folders).

* ``trace.csv``: ``frame``, ``time_ms`` and, per measured channel, ``<channel>_raw`` (ROI mean),
  ``<channel>_background`` and ``<channel>_signal`` (background-subtracted, the measured trace) when the
  background is subtracted.
* ``beats.csv``: one row per beat and channel (wide): ``channel``, ``kind``, ``beat``, ``cycle``, ``accepted``,
  ``exclusion_reason``, ``interval_ms``, the event and landmark columns, then per metric ``<metric>`` (value),
  ``<metric>_status`` and ``<metric>_reason``. Units are in ``summary.json`` (``channels.<channel>.units``).
* ``summary.csv``: one row per channel: counts, medians, the rhythm row and the signal-quality row.

Nothing here measures: every value is copied from the measured tables, except three bookkeeping columns of
``beats.csv``: ``cycle`` (see ``assign_cycles``), ``accepted``/``exclusion_reason`` (a beat is accepted when its
primary duration, APD75 or CTD75, is measured: the rule of the report) and ``interval_ms`` (event time minus the
previous event time of the same channel).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

CYCLE_RULE = ("Beats of different channels belong to the same cycle when their event times are nearest to each "
              "other and closer than half the median beat interval of the first channel (voltage first); each beat "
              "is paired at most once, closest pairs first. A beat without a partner is a cycle of its own, with "
              "the other channels absent. Cycles are numbered from 1 in time order.")
MEDIAN_METRICS = ("{p}50", "{p}75", "{p}90", "rise_time", "tau")
EVENT_ONLY = ("event_index", "event_time_ms_clock")


def assign_cycles(times: Mapping[str, Sequence[float]]) -> tuple[dict[str, np.ndarray], float | None]:
    """Cycle number of every beat of every channel, and the pairing tolerance in ms.

    ``times``: per channel (first channel = reference), the event time of each beat in ms (any order, NaN
    allowed). See ``CYCLE_RULE``. Returns ``({channel: cycle numbers in the order given}, tolerance)``.
    """

    names = list(times)
    arrays = {name: np.asarray(times[name], float) for name in names}
    if not names:
        return {}, None
    tolerance = None
    for name in names:  # the first channel with two beats or more sets the tolerance
        finite = np.sort(arrays[name][np.isfinite(arrays[name])])
        if len(finite) >= 2:
            tolerance = 0.5 * float(np.median(np.diff(finite)))
            break
    reference = names[0]
    # anchors: (time, [(channel, row), ...])
    anchors: list[tuple[float, list[tuple[str, int]]]] = [(float(t), [(reference, i)])
                                                          for i, t in enumerate(arrays[reference])]
    for name in names[1:]:
        other = arrays[name]
        pairs = []
        if tolerance is not None:
            for a, (t_anchor, members) in enumerate(anchors):
                if not np.isfinite(t_anchor) or members[0][0] != reference:
                    continue
                for j, t in enumerate(other):
                    if np.isfinite(t) and abs(t - t_anchor) <= tolerance:
                        pairs.append((abs(t - t_anchor), a, j))
        used_a, used_j = set(), set()
        for _, a, j in sorted(pairs):
            if a in used_a or j in used_j:
                continue
            used_a.add(a)
            used_j.add(j)
            anchors[a][1].append((name, j))
        for j, t in enumerate(other):
            if j not in used_j:
                anchors.append((float(t), [(name, j)]))
    order = sorted(range(len(anchors)), key=lambda k: (not np.isfinite(anchors[k][0]),
                                                       anchors[k][0] if np.isfinite(anchors[k][0]) else 0.0, k))
    out = {name: np.zeros(len(arrays[name]), int) for name in names}
    for number, k in enumerate(order, 1):
        for name, row in anchors[k][1]:
            out[name][row] = number
    return out, tolerance


def _same(a: pd.Series, b: pd.Series) -> bool:
    x, y = a.reset_index(drop=True), b.reset_index(drop=True)
    both_missing = x.isna() & y.isna()
    xs, ys = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
    numeric = xs.notna() & ys.notna()
    equal = both_missing | (numeric & (xs == ys)) | (~numeric & (x.astype(str) == y.astype(str)))
    return bool(equal.all())


def channel_beats(name: str, kind: str, result, primary: str) -> pd.DataFrame:
    """The wide beat rows of one channel (without ``cycle``)."""

    beats = result.beats.copy()
    events = result.events.copy()
    if not len(beats) and not len(events):
        return pd.DataFrame()
    if len(events):
        key = "event_frame_trace"
        merged = beats.merge(events, on=key, how="outer", suffixes=("", "_event"), sort=False) if len(beats) else \
            events.copy()
        for column in [c for c in merged.columns if c.endswith("_event")]:
            base = column[: -len("_event")]
            if base in merged and _same(merged[base], merged[column]):
                merged = merged.drop(columns=column)
        beats = merged
    if "beat_index" not in beats:
        beats["beat_index"] = np.nan
    if "kind" in beats:
        beats = beats.drop(columns="kind")
    metrics = result.beat_metrics
    wide = pd.DataFrame({"beat_index": pd.Series(dtype=float)})
    if len(metrics):
        names = list(dict.fromkeys(metrics.metric_name))
        parts = []
        for metric in names:
            rows = metrics[metrics.metric_name.eq(metric)].drop_duplicates("beat_index").set_index("beat_index")
            parts.append(pd.DataFrame({metric: rows.metric_value, f"{metric}_status": rows.measurement_status,
                                       f"{metric}_reason": rows.measurement_reason}))
        wide = pd.concat(parts, axis=1).rename_axis("beat_index").reset_index()
    table = beats.merge(wide, on="beat_index", how="left", sort=False)
    status = table.get(f"{primary}_status")
    reason = table.get(f"{primary}_reason")
    accepted = status.eq("measured") if status is not None else pd.Series(False, index=table.index)
    why = []
    for i in table.index:
        if bool(accepted.loc[i]):
            why.append("")
            continue
        text = reason.loc[i] if reason is not None else None
        if not isinstance(text, str) or not text:
            q = table["quality"].loc[i] if "quality" in table else None
            text = str(q) if isinstance(q, str) and q and q != "ok" else "not measured"
        why.append(text)
    times = pd.to_numeric(table.get("event_time_ms"), errors="coerce") if "event_time_ms" in table else \
        pd.Series(np.nan, index=table.index)
    order = times.sort_values(kind="stable").index
    interval = pd.Series(np.nan, index=table.index)
    interval.loc[order] = times.loc[order].diff().to_numpy()
    front = pd.DataFrame({"channel": name, "kind": kind, "beat": table.beat_index, "accepted": accepted.astype(bool),
                          "exclusion_reason": why, "interval_ms": interval})
    rest = table.drop(columns="beat_index")
    out = pd.concat([front, rest], axis=1)
    lead = ["channel", "kind", "beat", "accepted", "exclusion_reason", "interval_ms"]
    event_cols = [c for c in EVENT_ONLY if c in out]
    middle = [c for c in rest.columns if c not in wide.columns and c not in event_cols]
    metric_cols = [c for c in wide.columns if c != "beat_index"]
    return out[lead + event_cols + middle + metric_cols]


def beats_table(channels: Sequence[tuple[str, str, object, str]]) -> tuple[pd.DataFrame, float | None]:
    """``beats.csv`` of the measured channels ``[(name, kind, TraceResult, primary metric)]`` in order."""

    parts = [channel_beats(name, kind, result, primary) for name, kind, result, primary in channels]
    times = {name: pd.to_numeric(part.get("event_time_ms", pd.Series(dtype=float)), errors="coerce").to_numpy()
             for (name, *_), part in zip(channels, parts)}
    cycles, tolerance = assign_cycles(times)
    frames = []
    for (name, *_), part in zip(channels, parts):
        if not len(part):
            continue
        part = part.copy()
        part.insert(3, "cycle", cycles[name])
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=["channel", "kind", "beat", "cycle"]), tolerance
    table = pd.concat(frames, ignore_index=True, sort=False)
    table = table.sort_values(["cycle", "channel"], kind="stable", key=lambda s: s if s.name == "cycle" else
                              s.map({n: i for i, (n, *_) in enumerate(channels)})).reset_index(drop=True)
    return table, tolerance


def trace_table(traces: Sequence[tuple[str, object]], dt_ms: float) -> pd.DataFrame:
    """``trace.csv``: ``[(channel, ExtractedTrace)]`` side by side (shorter channels padded with empty cells)."""

    n = max((len(trace.raw) for _, trace in traces), default=0)
    table: dict[str, object] = {"frame": np.arange(n), "time_ms": np.arange(n) * dt_ms}

    def padded(values):
        values = np.asarray(values, float)
        return values if len(values) == n else np.r_[values, np.full(n - len(values), np.nan)]

    for name, trace in traces:
        table[f"{name}_raw"] = padded(trace.raw)
        if trace.background is not None:
            table[f"{name}_background"] = padded(trace.background)
            table[f"{name}_signal"] = padded(trace.signal)
    return pd.DataFrame(table)


def summary_row(name: str, kind: str, result, prefix: str, medians: Mapping[str, Mapping]) -> dict[str, object]:
    """One ``summary.csv`` row: counts, medians (``<metric>_median``, ``<metric>_n``), rhythm and signal quality."""

    primary = f"{prefix}75"
    metrics = result.beat_metrics
    accepted = 0
    if len(metrics):
        accepted = int(metrics[metrics.metric_name.eq(primary) & metrics.measurement_status.eq("measured")]
                       .beat_index.nunique())
    row: dict[str, object] = {"channel": name, "kind": kind, "n_events": int(len(result.events)),
                              "n_beats": int(len(result.beats)), "n_beats_accepted": accepted,
                              "primary_metric": primary}
    for metric in MEDIAN_METRICS:
        metric = metric.format(p=prefix)
        value = medians.get(metric) or {}
        row[f"{metric}_median"] = value.get("median")
        row[f"{metric}_n"] = value.get("n")
    for table in (result.rhythm, result.signal_quality):
        if len(table):
            for column, value in table.iloc[0].items():
                if column != "kind":
                    row[column] = value
    return row
