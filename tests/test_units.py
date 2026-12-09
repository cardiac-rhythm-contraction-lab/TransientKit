"""``amplitude`` is labelled ``normalized``; ``raw_amplitude`` stays in camera counts."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from transientkit import measure_trace
from synthetic import DT, paced_trace

ROOT = Path(__file__).resolve().parents[1]
LABEL_MAP = ROOT / "dev" / "validation" / "label_map.py"


def test_amplitude_units():
    trace, pulses = paced_trace(n_beats=8)
    result = measure_trace(1000 + 100 * trace, DT, "calcium", pulses_ms=pulses)
    units = result.beat_metrics.drop_duplicates("metric_name").set_index("metric_name").unit
    assert units["amplitude"] == "normalized"
    assert units["raw_amplitude"] == "camera_counts"
    assert units["amplitude_1"] == "camera_counts"


@pytest.mark.skipif(not LABEL_MAP.is_file(), reason="validation harness not in this copy")
def test_gate_label_map():
    spec = importlib.util.spec_from_file_location("label_map", LABEL_MAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = pd.DataFrame({"metric_name": ["amplitude", "raw_amplitude", "APD50"],
                          "unit": ["normalized", "camera_counts", "ms"]})
    assert module.to_accepted(frame).unit.tolist() == ["camera_counts", "camera_counts", "ms"]
    assert frame.unit.tolist()[0] == "normalized"  # not modified in place
    records = module.records_to_accepted(frame.to_dict("records"))
    assert [r["unit"] for r in records] == ["camera_counts", "camera_counts", "ms"]
    assert module.to_accepted(pd.DataFrame({"x": [1]})).columns.tolist() == ["x"]
