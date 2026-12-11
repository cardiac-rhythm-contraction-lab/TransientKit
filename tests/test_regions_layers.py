"""The layers/ folder: region traces built as the ROI trace, measured on the whole-ROI beats, written as the contract
(dev/regions_contract.md) says, and nothing of the main results changed."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from transientkit import analyze_video
from transientkit import roi as R
from transientkit.readers import open_recording
from transientkit.regions import analyze_layers, concentric_layers, parallel_layers
from transientkit.regions.layers import FILES
from transientkit.regions.measure import (beat_f0, expand_labels, layer_labels, match_whole_beats, measure_region,
                                          metric_medians, reference_times_ms)
from synthetic import DT, paced_trace

SHAPE = (64, 72)
CENTRE = (32, 36)
RADIUS = 26
UM = 2.0


def layered_video(trace, *, weak_core=False, seed=1):
    """A disk whose baseline and gain change with depth (so each layer has its own dF/F0) on a flat background of
    200 counts; with ``weak_core`` the centre barely beats and carries its own noise."""

    yy, xx = np.indices(SHAPE)
    r = np.hypot(yy - CENTRE[0], xx - CENTRE[1])
    mask = r <= RADIUS
    depth = (RADIUS - r) / RADIUS
    baseline = 600.0 + 800.0 * depth
    gain = 120.0 - 60.0 * depth
    video = np.full((len(trace), *SHAPE), 200.0)
    video[:, mask] = baseline[mask][None] + gain[mask][None] * np.asarray(trace)[:, None]
    if weak_core:
        core = mask & (depth > 0.75)
        rng = np.random.default_rng(seed)
        video[:, core] = baseline[core][None] + 0.3 * np.asarray(trace)[:, None] + rng.normal(0, 3.0, (len(trace), 1))
    return np.round(video).astype(np.uint16), mask


def run(tmp_path, *, binning=1, weak_core=False, n_beats=12, paced=True, **options):
    trace, pulses = paced_trace(n_beats=n_beats)
    pulses = pulses if paced else None
    video, mask = layered_video(trace, weak_core=weak_core)
    path = tmp_path / "rec.npy"
    np.save(path, video)
    roi = R.Roi("given", {}, mask, background=R.background_mask(mask, gap_px=3), method="test disk")
    out = tmp_path / "out"
    result = analyze_video(path, channels={"rec": "voltage"}, dt_ms=DT, um_per_px=UM, roi=roi, pulses=pulses,
                           binning=binning, out_dir=out)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    recording = open_recording(path, dt_ms=DT, um_per_px=UM)
    try:
        layers = analyze_layers(out, recording, result.channels, roi, pulses_ms=pulses, **options)
    finally:
        recording.close()
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    assert after == before  # the main results are untouched
    return result, layers, video, mask, roi, pulses


def manual_region_trace(video, region, background, binning):
    if binning == 1:
        return video[:, region].mean(axis=1) - video[:, background].mean(axis=1)
    binned = R.bin_frames(video, 2) / 4.0
    return binned[:, R.bin_mask(region, 2)].mean(axis=1) - binned[:, R.bin_mask(background, 2)].mean(axis=1)


@pytest.mark.parametrize("binning", [1, 2])
def test_layers_folder_follows_the_contract(tmp_path, binning):
    result, layers, video, mask, roi, _ = run(tmp_path, binning=binning, n_layers=4, edge_exclusion_um=4.0)
    folder = result.out_dir / "layers"
    assert sorted(p.name for p in folder.iterdir()) == sorted(FILES)
    # labels: the concentric layers of the (binned) mask, expanded to the frame shape
    labels = np.load(folder / "labels.npy")
    assert labels.dtype == np.int16 and labels.shape == SHAPE
    grid = concentric_layers(R.bin_mask(mask, binning), UM * binning, 4, 4.0).labels
    assert np.array_equal(labels, expand_labels(grid, SHAPE, binning))
    for k in range(1, 5):
        assert np.array_equal(R.bin_mask(labels == k, binning), grid == k)
    # trace.csv: the measured traces, whole = the main signal column, each layer = its mean minus the background
    traces = pd.read_csv(folder / "trace.csv")
    assert list(traces.columns) == ["frame", "time_ms", "rec__whole", "rec__L1", "rec__L2", "rec__L3", "rec__L4"]
    main = pd.read_csv(result.out_dir / "trace.csv")
    np.testing.assert_array_equal(traces["rec__whole"].to_numpy(), main["rec_signal"].to_numpy())
    for k in range(1, 5):
        expected = manual_region_trace(video.astype(float), labels == k, roi.background, binning)
        np.testing.assert_allclose(traces[f"rec__L{k}"].to_numpy(), expected, rtol=0, atol=1e-9)
    # beats.csv: region first, the main columns, then F0 and dF_F0_pct; whole rows are the main rows
    beats = pd.read_csv(folder / "beats.csv")
    main_beats = pd.read_csv(result.out_dir / "beats.csv")
    assert list(beats.columns) == ["region"] + list(main_beats.columns) + ["F0", "amplitude_counts", "dF_F0_pct"]
    whole = beats[beats.region.eq("whole")].drop(columns=["region", "F0", "amplitude_counts", "dF_F0_pct"])
    whole = whole.reset_index(drop=True)
    pd.testing.assert_frame_equal(whole, main_beats)
    assert list(dict.fromkeys(beats.region)) == ["whole", "L1", "L2", "L3", "L4"]
    # every layer shares the beat numbers and cycles of the whole ROI
    for label in ("L1", "L2", "L3", "L4"):
        rows = beats[beats.region.eq(label)]
        assert list(rows.beat) == list(main_beats.beat) and list(rows.cycle) == list(main_beats.cycle)
    # dF/F0 grows towards the edge (gain/baseline falls with depth) and agrees with the trace itself
    medians = beats[beats.accepted].groupby("region").dF_F0_pct.median()
    assert medians["L1"] > medians["L2"] > medians["L3"] > medians["L4"]
    for label in ("whole", "L1", "L4"):
        rows = beats[beats.region.eq(label) & beats.accepted]
        signal = traces[f"rec__{label}"].to_numpy()
        peak = (rows.window_start_frame + np.round(rows.peak_time_ms / DT)).astype(int).to_numpy()
        trough = (rows.window_start_frame + np.round(rows.trough_time_ms / DT)).astype(int).to_numpy()
        f0 = np.array([signal[t - 1:t + 2].mean() for t in trough])
        np.testing.assert_allclose(rows.F0.to_numpy(), f0, rtol=1e-12)
        np.testing.assert_allclose(rows.dF_F0_pct.to_numpy(), (signal[peak] - f0) / f0 * 100, rtol=0.05)
        np.testing.assert_allclose(rows.dF_F0_pct.to_numpy(), rows.amplitude_counts / rows.F0 * 100, rtol=1e-12)
        # counts, not the normalised scale: the amplitude of the trace itself
        np.testing.assert_allclose(rows.amplitude_counts.to_numpy(), signal[peak] - f0, rtol=0.05)
    # summary.csv: region, area, pixels, the main columns, then the dF/F0 median; whole rows are the main rows
    summary = pd.read_csv(folder / "summary.csv")
    main_summary = pd.read_csv(result.out_dir / "summary.csv")
    assert list(summary.columns[:3]) == ["region", "area_um2", "n_px"]
    assert list(summary.columns[3:3 + len(main_summary.columns)]) == list(main_summary.columns)
    assert list(summary.columns[-2:]) == ["dF_F0_pct_median", "dF_F0_pct_n"]
    pd.testing.assert_frame_equal(summary.iloc[[0], 3:3 + len(main_summary.columns)].reset_index(drop=True),
                                  main_summary)
    assert list(summary.region) == ["whole", "L1", "L2", "L3", "L4"]
    pixel_area = (UM * binning) ** 2
    assert summary.n_px.iloc[0] == R.bin_mask(mask, binning).sum()
    for k in range(1, 5):
        assert summary.n_px.iloc[k] == (grid == k).sum()
        assert summary.area_um2.iloc[k] == pytest.approx((grid == k).sum() * pixel_area)
    # regions.json
    info = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
    assert info["analysis"] == "layers" and info["geometry"] == "concentric" and info["n_layers"] == 4
    assert info["edge_exclusion_um"] == 4.0 and info["direction"] is None and info["angle_deg"] is None
    assert [r["label"] for r in info["regions"]] == ["L1", "L2", "L3", "L4"]
    assert set(info["regions"][0]) == {"label", "n_px", "area_um2", "depth_from", "depth_to"}
    assert info["um_per_px"] == UM and info["binning"] == binning and info["transientkit_version"]


def test_parallel_bands_folder(tmp_path):
    result, layers, video, mask, roi, _ = run(tmp_path, geometry="parallel", n_layers=3, direction="manual",
                                              angle_deg=90.0)
    folder = result.out_dir / "layers"
    info = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
    assert info["geometry"] == "parallel" and info["direction"] == "manual" and info["angle_deg"] == 90.0
    assert info["edge_exclusion_um"] is None
    labels = np.load(folder / "labels.npy")
    assert np.array_equal(labels, parallel_layers(mask, 3, direction="manual", angle_deg=90.0).labels)
    assert labels[CENTRE[0] - 20, CENTRE[1]] == 1 and labels[CENTRE[0] + 20, CENTRE[1]] == 3
    summary = pd.read_csv(folder / "summary.csv")
    assert list(summary.region) == ["whole", "L1", "L2", "L3"]
    assert (summary.n_beats == summary.n_beats.iloc[0]).all()


def test_a_weak_layer_is_measured_on_the_whole_roi_beats(tmp_path):
    # unpaced: the weak core finds few events of its own, so the whole-ROI events, refined on its peaks, are used
    result, layers, *_ = run(tmp_path, weak_core=True, paced=False, n_layers=5, edge_exclusion_um=4.0)
    whole = result.channels["rec"].result
    core = layers.measured[("L5", "rec")].result
    assert core.rhythm.event_source.iloc[0] == "reference_peak_refinement"
    assert len(core.events) == len(whole.events)
    beats = layers.beats
    assert list(beats[beats.region.eq("L5")].beat) == list(beats[beats.region.eq("whole")].beat)


def test_layers_folder_is_never_overwritten(tmp_path):
    result, *_rest, roi, pulses = run(tmp_path, n_layers=2)
    recording = open_recording(tmp_path / "rec.npy", dt_ms=DT, um_per_px=UM)
    try:
        with pytest.raises(FileExistsError):
            analyze_layers(result.out_dir, recording, result.channels, roi, pulses_ms=pulses, n_layers=2)
    finally:
        recording.close()


def test_a_region_identical_to_the_roi_measures_as_the_roi():
    trace, pulses = paced_trace(n_beats=10)
    signal = 1000.0 + 100.0 * trace
    from transientkit import measure_trace
    whole = measure_trace(signal, DT, "voltage", pulses_ms=pulses)
    same = measure_region(signal, DT, "voltage", reference_times_ms(whole), pulses_ms=pulses)
    pd.testing.assert_frame_equal(same.beat_metrics, whole.beat_metrics)
    unpaced = measure_trace(signal, DT, "voltage")
    again = measure_region(signal, DT, "voltage", reference_times_ms(unpaced))
    assert again.rhythm.event_source.iloc[0] == "reference_peak_refinement"
    pd.testing.assert_frame_equal(again.beat_metrics, unpaced.beat_metrics)
    assert again.parameters["event_detection"]["prominence_factor"] == 1e12
    assert metric_medians(same, "APD") == metric_medians(whole, "APD")
    extras = beat_f0(whole, signal, DT)
    assert extras.F0.notna().all() and (extras.dF_F0_pct > 0).all()
    # in counts: 100 x the normalised amplitude of a trace scaled by 100
    scaled = beat_f0(measure_trace(signal * 100.0, DT, "voltage", pulses_ms=pulses), signal * 100.0, DT)
    np.testing.assert_allclose(scaled.amplitude_counts, 100.0 * extras.amplitude_counts, rtol=1e-9)
    np.testing.assert_allclose(scaled.dF_F0_pct, extras.dF_F0_pct, rtol=1e-9)


def test_match_whole_beats():
    whole = [100.0, 600.0, 1100.0, 1600.0]
    assert list(match_whole_beats([110.0, 590.0, 1620.0], whole)) == [0, 1, 3]
    assert list(match_whole_beats([100.0, 340.0, 1100.0], whole)) == [0, -1, 2]  # 340: 600 is 260 away
    assert list(match_whole_beats([], whole)) == []


def test_layer_labels_without_pixel_size():
    mask = np.zeros((20, 30), bool)
    mask[4:16, 3:27] = True
    with pytest.raises(ValueError):
        layer_labels(mask, None, geometry="concentric")
    bands = layer_labels(mask, None, geometry="parallel", n_layers=3)
    assert all(r["area_um2"] is None for r in bands.regions)
    assert np.array_equal(bands.labels > 0, mask)
    binned = layer_labels(mask, 1.5, binning=2, geometry="concentric", n_layers=2, edge_exclusion_um=0.0)
    depth = ndi.distance_transform_edt(R.bin_mask(mask, 2))
    assert np.array_equal(R.bin_mask(binned.labels > 0, 2), depth > 0)
    assert binned.regions[0]["area_um2"] == pytest.approx(binned.regions[0]["n_px"] * 9.0)
