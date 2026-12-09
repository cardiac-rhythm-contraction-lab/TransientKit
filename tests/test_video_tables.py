"""The one-folder tables of a single video: cycles, and nothing of the measured tables lost."""

import json

import numpy as np
import pandas as pd

from transientkit import analyze_video
from transientkit.video_tables import assign_cycles
from synthetic import DT, bv_folder


def test_cycles_pair_nearest_beats_within_half_the_interval():
    cycles, tolerance = assign_cycles({"V": [100.0, 600.0, 1100.0, 1600.0], "C": [130.0, 640.0, 1400.0, 1630.0]})
    assert tolerance == 250.0
    # 1400 is 300 ms from 1100 and 200 ms from 1600, but 1630 is nearer to 1600: 1400 has no partner
    assert cycles["V"].tolist() == [1, 2, 3, 5] and cycles["C"].tolist() == [1, 2, 4, 5]
    # a calcium beat without voltage beat, and one channel alone
    cycles, _ = assign_cycles({"V": [100.0, 1100.0], "C": [120.0, 600.0, 1120.0]})
    assert cycles["V"].tolist() == [1, 3] and cycles["C"].tolist() == [1, 2, 3]
    cycles, tolerance = assign_cycles({"V": [300.0, 100.0, np.nan]})
    assert cycles["V"].tolist() == [2, 1, 3] and tolerance == 100.0
    # each beat is paired at most once
    cycles, _ = assign_cycles({"V": [100.0, 1100.0], "C": [110.0, 120.0]})
    assert cycles["C"].tolist() == [1, 2] and cycles["V"].tolist() == [1, 3]


def _same(a, b) -> bool:
    """Equal as written to a CSV (an empty text and a missing value are the same empty cell)."""

    empty = lambda v: v is None or (isinstance(v, str) and v == "") or (not isinstance(v, str) and pd.isna(v))  # noqa: E731
    if empty(a) and empty(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def test_every_value_of_the_measured_tables_is_written(tmp_path):
    folder, _, _ = bv_folder(tmp_path / "acq")
    result = analyze_video(folder, channels={"CHV": "voltage", "CHC": "calcium"}, roi="full_frame",
                           out_dir=tmp_path / "out", window_ms=(0.0, 0.8 * 16 * 500))
    out = result.out_dir
    beats = pd.read_csv(out / "beats.csv", float_precision="round_trip")
    rows = pd.read_csv(out / "summary.csv", float_precision="round_trip").set_index("channel")
    written = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    compared = 0
    for name, output in result.channels.items():
        r = output.result
        mine = beats[beats.channel.eq(name)]
        by_event = mine.set_index("event_frame_trace")
        for event in r.events.to_dict("records"):
            for column, value in event.items():
                if column == "event_frame_trace":  # the key itself
                    continue
                key = column if column in by_event else f"{column}_event"
                assert _same(by_event.at[event["event_frame_trace"], key], value), (name, column)
                compared += 1
        by_beat = mine.set_index("beat")
        for beat in r.beats.to_dict("records"):
            for column, value in beat.items():
                if column == "beat_index":  # the key itself
                    continue
                assert _same(by_beat.at[beat["beat_index"], column], value), (name, column)
                compared += 1
        units = written["channels"][name]["units"]
        for m in r.beat_metrics.to_dict("records"):
            row = by_beat.loc[m["beat_index"]]
            assert _same(row[m["metric_name"]], m["metric_value"])
            assert _same(row[f"{m['metric_name']}_status"], m["measurement_status"])
            assert _same(row[f"{m['metric_name']}_reason"], m["measurement_reason"])
            assert units[m["metric_name"]] == m["unit"]
            compared += 4
        for table in (r.rhythm, r.signal_quality):
            for column, value in table.iloc[0].items():
                assert _same(rows.at[name, column], value), column
                compared += 1
    assert compared > 1000
