"""Single-video mode end to end on tiny generated recordings."""

import json

import numpy as np
import pandas as pd
import pytest

from transientkit import analyze_video, measure_trace
from transientkit import roi as R
from transientkit.video import NO_PULSES_NO_WINDOW, default_out_dir, pacing_frequency_hz, window_from_ms
from synthetic import DT, bv_folder, paced_trace, video_from_trace

FILES = ["average_beat.png", "beats.csv", "report.html", "roi.png", "summary.csv", "summary.json", "trace.csv",
         "trace.png"]


def summary_pulses(out):
    from transientkit.readers import open_recording
    with open_recording(out.parent / "acq") as rec:
        return rec.pulses_ms


def test_bv_folder_voltage_and_calcium(tmp_path):
    folder, pulses, videos = bv_folder(tmp_path / "data" / "acq")
    out = tmp_path / "data" / "out"
    result = analyze_video(folder, channels={"CHV": "voltage", "CHC": "calcium"}, roi="full_frame", out_dir=out)
    assert result.report == out / "report.html" and result.report.is_file()
    # one folder, no per-channel folders; static figures as 300 dpi PNG only
    assert sorted(p.name for p in out.iterdir()) == FILES
    from PIL import Image
    for name in ("trace.png", "roi.png", "average_beat.png"):
        with Image.open(out / name) as image:
            assert round(image.info["dpi"][0]) == 300, name
    v, c = result.channels["CHV"], result.channels["CHC"]
    assert len(v.result.events) == len(pulses) == len(c.result.events)
    written = json.loads((out / "summary.json").read_text())
    summary = {**written, **written["channels"]["CHC"]}
    assert summary["kind"] == "calcium" and summary["reference_events_from"] == "CHV"
    assert summary["pulses"]["count"] == len(pulses) and summary["pulses"]["source"].startswith("analog:")
    assert summary["pulses"]["pacing_frequency_hz"] == pytest.approx(2.0, abs=1e-3)
    assert summary["roi"]["type"] == "full_frame" and summary["config_hash"] == c.result.config_hash
    assert not any(NO_PULSES_NO_WINDOW in w for w in summary["warnings"] + written["warnings"])
    # the extracted trace is the full-frame mean of the video, measured as given to measure_trace
    video, _ = videos["CHV"]
    np.testing.assert_array_equal(v.trace.raw, video.reshape(len(video), -1).mean(axis=1, dtype=np.float64))
    beats = pd.read_csv(out / "beats.csv", float_precision="round_trip")
    long_ = beats[beats.channel.eq("CHV")].melt(id_vars="beat", value_vars=list(v.result.beat_metrics.metric_name.unique()))
    merged = v.result.beat_metrics.merge(long_, left_on=["beat_index", "metric_name"], right_on=["beat", "variable"])
    assert len(merged) == len(v.result.beat_metrics)
    np.testing.assert_array_equal(merged.metric_value.to_numpy(float), merged.value.to_numpy(float))
    # voltage and calcium beats of the same pulse share a cycle; trace.csv has both channels side by side
    assert all(sorted(group) == ["CHC", "CHV"] for _, group in beats.groupby("cycle").channel)
    trace = pd.read_csv(out / "trace.csv", float_precision="round_trip")
    np.testing.assert_array_equal(trace.CHV_raw.to_numpy(), v.trace.raw)  # full frame: no background columns
    rows = pd.read_csv(out / "summary.csv")
    assert rows.channel.tolist() == ["CHV", "CHC"] and rows.rhythm_class.notna().all() and "snr" in rows
    # the same trace measured directly gives the same metrics (the mode adds nothing to the engine)
    direct = measure_trace(v.trace.signal, DT, "voltage", pulses_ms=summary_pulses(out),
                           confirmed_frequency_hz=summary["pulses"]["pacing_frequency_hz"],
                           nominal_frequency_hz=summary["pulses"]["pacing_frequency_hz"])
    pd.testing.assert_frame_equal(direct.beat_metrics, v.result.beat_metrics)
    # two shapes -> two ROI files next to the output folder
    assert sorted(p.name for p in (tmp_path / "data" / "rois").iterdir()) == ["acq__CHC.json", "acq__CHV.json"]
    with pytest.raises(FileExistsError):
        analyze_video(folder, channels={"CHV": "voltage"}, roi="full_frame", out_dir=out)


def test_npy_object_roi_with_reference_csv_pulses_and_window(tmp_path):
    trace, pulses = paced_trace(n_beats=12)
    video, mask = video_from_trace(trace, (30, 30))
    np.save(tmp_path / "rec.npy", video)
    csv = tmp_path / "pulses.csv"
    pd.DataFrame({"pulse_time_ms": pulses}).to_csv(csv, index=False)
    result = analyze_video(tmp_path / "rec.npy", channels={"rec": "voltage"}, dt_ms=DT, roi="object", pulses=csv,
                           window_ms=(1000.0, None), out_dir=tmp_path / "o1")
    summary = result.channels["rec"].summary
    assert summary["roi"]["method"] == "fluorescence_otsu"
    assert summary["window"]["start_frame"] == 200 and summary["pulses"]["source"] == "csv:pulses.csv"
    assert summary["pulses"]["in_window"] == int(np.sum(pulses >= 1000.0))
    events = result.channels["rec"].result.events
    assert (events.event_frame_trace >= 200).all() and len(events) == summary["pulses"]["in_window"]
    # the saved ROI is reused by the next run (same hash), and a given ROI spec is honoured
    again = analyze_video(tmp_path / "rec.npy", channels={"rec": "voltage"}, dt_ms=DT, pulses=csv,
                          out_dir=tmp_path / "o2")
    assert again.channels["rec"].summary["roi"]["obtained"].startswith("reused")
    assert again.channels["rec"].summary["roi"]["geometry_hash"] == summary["roi"]["geometry_hash"]
    polygon = {"type": "polygon", "params": {"vertices_xy": [[5, 5], [25, 5], [25, 25], [5, 25]]}}
    third = analyze_video(tmp_path / "rec.npy", channels={"rec": "voltage"}, dt_ms=DT, roi=polygon, pulses=None,
                          window_ms=(0, None), out_dir=tmp_path / "o3")
    assert third.channels["rec"].summary["roi"]["type"] == "polygon"


def test_reference_channel_object_mask_and_background(tmp_path):
    trace, pulses = paced_trace(n_beats=10)
    shape = (40, 40)
    voltage, mask = video_from_trace(trace, shape)
    transmission = np.where(mask, 60, 200)[None].repeat(len(trace), 0).astype(np.uint16)
    stack = np.stack([voltage, transmission])
    import tifffile
    folder = tmp_path / "acq"
    folder.mkdir()
    for name, data in (("V", stack[0]), ("T", stack[1])):
        tifffile.imwrite(folder / f"{name}.tif", data)
        (folder / f"{name}.json").write_text(json.dumps(
            {"Acquisition": {"FrameCount": len(trace)}, "Image": {"Height": 40, "Width": 40, "SamplingTime": DT / 1000}}))
    chosen = {}

    def chooser(image, proposal, label, um_per_px):
        chosen["proposal"] = proposal
        return proposal

    result = analyze_video(folder, channels={"V": "voltage", "T": "reference"}, pulses=pulses, roi_chooser=chooser,
                           out_dir=tmp_path / "out")
    assert chosen["proposal"].method == "transmission_otsu"
    summary = result.channels["V"].summary
    assert summary["extraction"]["background_subtracted"] is True
    assert summary["roi"]["params"]["reference_channel"] == "T"
    assert len(result.channels["V"].result.events) == len(pulses)


def test_no_pulses_no_window_warns_everywhere(tmp_path):
    trace, _ = paced_trace(n_beats=8)
    video, _ = video_from_trace(trace)
    np.save(tmp_path / "x.npy", video)
    result = analyze_video(tmp_path / "x.npy", channels={"x": "calcium"}, dt_ms=DT, roi="full_frame", pulses=None,
                           out_dir=tmp_path / "o")
    assert NO_PULSES_NO_WINDOW in result.warnings
    assert NO_PULSES_NO_WINDOW in result.channels["x"].summary["warnings"]
    assert "No stimulus pulses and no analysis window" in result.report.read_text(encoding="utf-8")


def test_argument_errors(tmp_path):
    np.save(tmp_path / "x.npy", np.zeros((10, 4, 4), np.uint16))
    with pytest.raises(ValueError, match="No channel to measure"):
        analyze_video(tmp_path / "x.npy", dt_ms=1.0, out_dir=tmp_path / "o")
    with pytest.raises(KeyError):
        analyze_video(tmp_path / "x.npy", channels={"nope": "voltage"}, dt_ms=1.0, out_dir=tmp_path / "o")
    with pytest.raises(ValueError, match="roles"):
        analyze_video(tmp_path / "x.npy", channels={"x": "membrane"}, dt_ms=1.0, out_dir=tmp_path / "o")


def test_helpers(tmp_path):
    assert window_from_ms(None, 2.0, 100) is None
    assert window_from_ms((3.0, 41.0), 2.0, 100) == (2, 20)
    assert window_from_ms((None, None), 2.0, 100) == (0, 99)
    with pytest.raises(ValueError):
        window_from_ms((10.0, 12.0), 2.0, 100)
    assert pacing_frequency_hz(np.array([0.0, 250.0, 500.0, 750.0]), None, 1.0, 1000) == pytest.approx(4.0)
    assert pacing_frequency_hz(None, None, 1.0, 10) is None
    first = default_out_dir(tmp_path / "a.raw", "a")
    first.mkdir()
    assert default_out_dir(tmp_path / "a.raw", "a") != first
    assert first.name.startswith("a_results_")


def test_saved_roi_with_other_shape_is_not_reused(tmp_path):
    trace, pulses = paced_trace(n_beats=6)
    np.save(tmp_path / "r.npy", video_from_trace(trace, (30, 30))[0])
    R.save_roi(tmp_path / "rois" / "r__r.json", R.full_frame((10, 10)))
    result = analyze_video(tmp_path / "r.npy", channels={"r": "voltage"}, dt_ms=DT, pulses=pulses,
                           out_dir=tmp_path / "o")
    assert any("no longer matches" in w for w in result.warnings)


def test_saved_roi_beside_the_recording_is_reused_read_only(tmp_path):
    folder, _, _ = bv_folder(tmp_path / "data" / "acq")
    poly = R.polygon((24, 28), [(2, 2), (15, 2), (15, 12), (2, 12)])  # frames of the synthetic CHV: 24 x 28
    beside = tmp_path / "data" / "rois" / "acq__CHV.json"
    R.save_roi(beside, poly)
    saved_bytes = beside.read_bytes()
    before = sorted(p.name for p in (tmp_path / "data").iterdir())
    result = analyze_video(folder, channels={"CHV": "voltage"}, results_in=tmp_path / "elsewhere")
    roi = result.channels["CHV"].summary["roi"]
    assert roi["obtained"].startswith("reused acq__CHV.json (saved beside the recording")
    assert roi["reused_file"] == str(beside) and roi["geometry_hash"] == poly.hash
    # the saved copy goes beside the results; nothing new beside the recording
    assert (tmp_path / "elsewhere" / "rois" / "acq__CHV.json").is_file()
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == before and beside.read_bytes() == saved_bytes
    assert str(beside) in result.report.read_text(encoding="utf-8")
