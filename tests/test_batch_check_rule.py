"""Beats left out by the unpaced amplitude rule do not mark a batch recording "check"."""

from __future__ import annotations

from types import SimpleNamespace

from transientkit import measure_trace
from transientkit.batch import BatchItem
from transientkit.video import amplitude_rule_notes, attention_items

from test_unpaced_amplitude_rule import DT, SMALL, rule, small_beat_row, trace_with_small_beat


def fake_video_result(measured, n_beats):
    summary = {"counts": {"events": n_beats}, "pulses": {"in_window": 0}, "roi": {"obtained": "reference"}}
    channel = SimpleNamespace(name="r", kind="voltage", summary=summary, result=measured)
    return SimpleNamespace(channels={"r": channel})


def test_amplitude_rule_exclusion_is_done_with_an_information_note():
    trace, _ = trace_with_small_beat()
    measured = measure_trace(trace, DT, "voltage", config=rule(0.5))
    result = fake_video_result(measured, len(measured.beats))
    assert attention_items(result) == []
    assert len(amplitude_rule_notes(result)) == 1 and "amplitude rule" in amplitude_rule_notes(result)[0]
    item = BatchItem(label="x", path=None)
    item.notes = attention_items(result)
    item.status = "attention" if item.notes else "done"
    assert item.status == "done"


def test_another_exclusion_reason_still_needs_attention():
    trace, pulses = trace_with_small_beat()
    first = measure_trace(trace, DT, "voltage", config=rule(0.5))
    frame = int(small_beat_row(first, pulses).event_frame)
    measured = measure_trace(trace, DT, "voltage", config=rule(0.5), excluded_beats={frame: "reviewer_rejected"})
    result = fake_video_result(measured, len(measured.beats))
    items = attention_items(result)
    assert len(items) == 1 and "1 of" in items[0] and "left out" in items[0]
    assert amplitude_rule_notes(result) == []
