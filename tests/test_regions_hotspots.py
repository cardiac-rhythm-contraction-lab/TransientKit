"""The hotspots/ folder: H1/H2 found by the organoid method on synthetic disks, the reference shift recovered exactly,
fewer than two areas said under ``reason``, the folder as the contract (dev/regions_contract.md) says, the page's
Hotspots tab built from a real folder, and nothing of the main results changed."""

import hashlib
import json
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from transientkit import analyze_video
from transientkit import roi as R
from transientkit.readers import open_recording
from transientkit.regions import analyze_hotspots, find_hotspots, load_reference, reference_shift
from transientkit.regions.hotspots import FILES, binary_opening, shifted_labels
from synthetic import DT, paced_trace

SHAPE = (80, 90)
CENTRE = (40, 45)
RADIUS = 34
UM = 10.0  # opening radius 2 px, smoothing sigma 2 px, 0.01 mm2 = 100 px
SPOTS = (((30, 34), 9.0, 3.0), ((52, 58), 7.0, 2.6))  # (centre, radius, gain factor): H1, H2


def disk(centre, radius, shape=SHAPE):
    yy, xx = np.indices(shape)
    return np.hypot(yy - centre[0], xx - centre[1]) <= radius


def spotted_video(trace, spots=SPOTS, shift=(0, 0), seed=3):
    """A disk object on a flat background of 200 counts, transients of gain 40 counts and, in each spot, ``factor``
    times that; a little pixel noise. ``shift`` moves the whole scene (whole pixels)."""

    rng = np.random.default_rng(seed)
    mask = disk((CENTRE[0] + shift[0], CENTRE[1] + shift[1]), RADIUS)
    gain = np.where(mask, 40.0, 0.0)
    for centre, radius, factor in spots:
        gain[disk((centre[0] + shift[0], centre[1] + shift[1]), radius)] = 40.0 * factor
    baseline = np.where(mask, 1000.0, 200.0)
    video = baseline[None] + gain[None] * np.asarray(trace)[:, None, None]
    video = video + rng.normal(0.0, 4.0, video.shape)
    return np.round(video).astype(np.uint16), mask


def run(tmp_path, *, spots=SPOTS, shift=(0, 0), binning=1, name="out", **options):
    trace, pulses = paced_trace(n_beats=12)
    video, mask = spotted_video(trace, spots, shift)
    (tmp_path / f"{name}_video").mkdir()
    path = tmp_path / f"{name}_video" / "rec.npy"
    np.save(path, video)
    roi = R.Roi("given", {}, mask, background=R.background_mask(mask, gap_px=2), method="test disk")
    out = tmp_path / name
    result = analyze_video(path, channels={"rec": "voltage"}, dt_ms=DT, um_per_px=UM, roi=roi, pulses=pulses,
                           binning=binning, out_dir=out)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    recording = open_recording(path, dt_ms=DT, um_per_px=UM)
    try:
        hot = analyze_hotspots(out, recording, result.channels, roi, pulses_ms=pulses, **options)
    finally:
        recording.close()
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    assert after == before  # the main results are untouched
    return result, hot, video, mask


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return 2.0 * (a & b).sum() / (a.sum() + b.sum())


def test_opening_is_skimage_binary_opening():
    from skimage import morphology

    rng = np.random.default_rng(0)
    image = rng.random((40, 50)) > 0.45
    image[:6] = True  # touching the border
    for radius in (1, 2, 3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            expected = morphology.binary_opening(image, morphology.disk(radius))
        assert np.array_equal(binary_opening(image, radius), expected)


def test_find_hotspots_on_known_disks():
    """On a map of two plateaus (the higher one smaller) the two disks are found, ranked by mean value, not size."""

    mask = disk(CENTRE, RADIUS)
    amap = np.where(mask, 1.0, 0.0)
    amap[disk((30, 34), 7)] = 8.0  # smaller, higher: H1
    amap[disk((52, 58), 10)] = 5.0
    found = find_hotspots(amap, mask, UM)
    assert found.reason is None and len(found.areas) == 2
    assert dice(found.areas[0], disk((30, 34), 7)) > 0.9
    assert dice(found.areas[1], disk((52, 58), 10)) > 0.9
    assert 1.0 < found.threshold < 8.0


@pytest.mark.parametrize("binning", [1, 2])
def test_hotspots_folder_follows_the_contract(tmp_path, binning):
    result, hot, video, mask = run(tmp_path, binning=binning)
    folder = result.out_dir / "hotspots"
    assert sorted(p.name for p in folder.iterdir()) == sorted(FILES)
    labels = np.load(folder / "labels.npy")
    assert labels.dtype == np.int16 and labels.shape == SHAPE
    assert sorted(set(np.unique(labels)) - {0}) == [1, 2]
    for k, (centre, radius, _) in enumerate(SPOTS, start=1):
        assert dice(labels == k, disk(centre, radius)) > 0.85
    info = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
    assert info["analysis"] == "hotspots" and info["map"] == "dF_F0" and info["reference"] is None
    assert info["reason"] is None and np.isfinite(info["threshold"])
    assert {"opening_um", "min_area_mm2", "outline_smoothing_um", "map_smoothing_um"} <= set(info["parameters"])
    assert [r["label"] for r in info["regions"]] == ["H1", "H2"]
    h1, h2 = info["regions"]
    assert h1["mean_map_value"] > h2["mean_map_value"] > info["threshold"]
    for entry in info["regions"]:
        assert entry["n_px"] == int(R.bin_mask(labels == int(entry["label"][1:]), binning).sum())
        assert entry["area_um2"] == pytest.approx(entry["n_px"] * (UM * binning) ** 2)
    # tables: the layers' writers, regions whole, H1, H2; whole = the main rows
    main_beats = pd.read_csv(result.out_dir / "beats.csv")
    main_summary = pd.read_csv(result.out_dir / "summary.csv")
    beats = pd.read_csv(folder / "beats.csv")
    summary = pd.read_csv(folder / "summary.csv")
    assert list(beats.columns) == ["region", *main_beats.columns, "F0", "amplitude_counts", "dF_F0_pct"]
    assert list(summary.columns) == ["region", "area_um2", "n_px", *main_summary.columns, "dF_F0_pct_median",
                                     "dF_F0_pct_n"]
    assert list(dict.fromkeys(beats.region)) == ["whole", "H1", "H2"]
    whole = beats[beats.region.eq("whole")].drop(columns=["region", "F0", "amplitude_counts", "dF_F0_pct"])
    pd.testing.assert_frame_equal(whole.reset_index(drop=True), main_beats, check_dtype=False)
    for region in ("H1", "H2"):
        part = beats[beats.region.eq(region)]
        assert list(part.cycle) == list(main_beats.cycle)
    # dF/F0: H1 (gain 3x) above H2 (2.6x) above the whole ROI
    medians = summary.set_index("region").dF_F0_pct_median
    assert medians["H1"] > medians["H2"] > medians["whole"]
    trace = pd.read_csv(folder / "trace.csv")
    assert list(trace.columns) == ["frame", "time_ms", "rec__whole", "rec__H1", "rec__H2"]


def test_fewer_than_two_areas_reason(tmp_path):
    result, hot, _, _ = run(tmp_path, spots=SPOTS[:1])
    folder = result.out_dir / "hotspots"
    info = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
    assert [r["label"] for r in info["regions"]] == ["H1"]
    assert info["reason"] and "1 hotspot(s) missing" in info["reason"]
    labels = np.load(folder / "labels.npy")
    assert sorted(set(np.unique(labels)) - {0}) == [1]
    assert dice(labels == 1, disk(*SPOTS[0][:2])) > 0.85
    assert list(dict.fromkeys(pd.read_csv(folder / "beats.csv").region)) == ["whole", "H1"]
    assert list(pd.read_csv(folder / "summary.csv").region) == ["whole", "H1"]
    assert "rec__H2" not in pd.read_csv(folder / "trace.csv").columns


def test_reference_shift_is_exact():
    rng = np.random.default_rng(5)
    image = ndi_smooth(rng.random((96, 110)))
    for dy, dx in ((0, 0), (5, -3), (-7, 11), (1, 1)):
        moved = np.roll(image, (dy, dx), axis=(0, 1))
        (sy, sx), score = reference_shift(image, moved)
        assert (sy, sx) == (dy, dx)
        assert score > 0.99
    labels = np.zeros((20, 20), np.int16)
    labels[5:8, 6:9] = 1
    assert np.array_equal(shifted_labels(labels, (3, -2)), np.roll(labels, (3, -2), axis=(0, 1)))
    # with 2x2 binning the shift is halved on the measured image (organoid's shifted: shift / 2, nearest pixel)
    assert np.array_equal(shifted_labels(labels, (4, -2), binning=2), np.roll(labels, (2, -1), axis=(0, 1)))


def ndi_smooth(image):
    from scipy import ndimage as ndi

    return ndi.gaussian_filter(image, 3.0)


def test_reference_moves_onto_another_series(tmp_path):
    """Hotspots of a reference recording, moved onto a recording of the same scene shifted by (4, -5) px: the labels
    are the reference labels moved by exactly that shift."""

    reference_result, reference_hot, _, _ = run(tmp_path, name="ref")
    reference = load_reference(reference_result.out_dir / "hotspots", reference_hot.image)
    assert reference.series == "ref" and np.array_equal(reference.labels, reference_hot.hotspots.labels)
    result, hot, _, _ = run(tmp_path, shift=(4, -5), name="moved", reference=reference)
    info = json.loads((result.out_dir / "hotspots" / "regions.json").read_text(encoding="utf-8"))
    assert info["reference"]["series"] == "ref" and info["reference"]["shift_px"] == [4, -5]
    assert info["reference"]["score"] > 0.9 and info["threshold_source"] == "reference"
    labels = np.load(result.out_dir / "hotspots" / "labels.npy")
    assert np.array_equal(labels, np.roll(reference.labels, (4, -5), axis=(0, 1)))
    # the same through the in-memory result
    again = reference_hot.as_reference("ref")
    assert np.array_equal(again.labels, reference.labels) and np.array_equal(again.image, reference.image)


def test_page_has_the_hotspots_tab_from_a_real_folder(tmp_path):
    """The report's Hotspots tab accepts a hotspots/ folder written by analyze_hotspots (R1b fixture recording)."""

    import regions_fixture as F
    from test_pages import embedded

    folder, pulses, _ = F.recording(tmp_path / "acq")
    first = F.analyse(folder, tmp_path / "first")
    # 18 um pixels: the fixture's spots (radius ~3 px) are larger than 0.01 mm2
    recording = open_recording(folder, um_per_px=18.0)
    try:
        roi = R.Roi("full_frame", {}, np.ones(F.SHAPE, bool), method="full frame")
        hot = analyze_hotspots(first.out_dir, recording, first.channels, roi, pulses_ms=pulses)
    finally:
        recording.close()
    assert sorted(p.name for p in hot.directory.iterdir()) == sorted(FILES)
    found = [r["label"] for r in hot.info["regions"]]
    assert found[:1] == ["H1"] and (found == ["H1", "H2"] or hot.info["reason"])
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "hotspots").mkdir()
    for p in hot.directory.iterdir():
        (staged / "hotspots" / p.name).write_bytes(p.read_bytes())
    result = F.analyse(folder, tmp_path / "with", regions=staged)
    text = result.report.read_text(encoding="utf-8")
    assert re.findall(r'role="tab" id="t-(\w+)"', text) == ["rec", "ana", "hot"]
    data = embedded(result.report)
    names = ["whole", *[r["label"] for r in hot.info["regions"]]]
    assert [g["key"] for g in data["regions"]] == ["hot"] and data["regions"][0]["names"] == names
    for name in names:
        assert f'data-rsel="hot:{name}"' in text
    if hot.info["reason"]:  # the page says why a hotspot is missing
        assert hot.info["reason"].split(":")[0] in text


def _two_plateaus(high, low):
    """Two plateaus: the smaller disk at ``high``, the larger one at ``low``."""

    mask = disk(CENTRE, RADIUS)
    amap = np.where(mask, 1.0, 0.0)
    amap[disk((30, 34), 7)] = high
    amap[disk((52, 58), 10)] = low
    return amap, mask


def test_naming_clearly_different_activity_keeps_the_activity_order():
    amap, mask = _two_plateaus(100.0, 90.0)  # 10 % apart
    found = find_hotspots(amap, mask, UM)
    assert found.ranking["rule"] == "activity"
    assert dice(found.areas[0], disk((30, 34), 7)) > 0.9  # the smaller but more active one is H1
    assert found.ranking["mean_map_values"] == [100.0, 90.0]


def test_naming_within_five_percent_gives_h1_to_the_larger_area():
    amap, mask = _two_plateaus(100.0, 96.0)  # 4 % apart
    found = find_hotspots(amap, mask, UM)
    assert found.ranking["rule"] == "area (activity within 5 %)"
    assert dice(found.areas[0], disk((52, 58), 10)) > 0.9  # the larger one is H1
    assert dice(found.areas[1], disk((30, 34), 7)) > 0.9
    assert found.ranking["mean_map_values"] == [96.0, 100.0]


def test_naming_threshold_edge_is_strict():
    amap, mask = _two_plateaus(100.0, 95.0)  # exactly 5 %: not "less than 5 %"
    assert find_hotspots(amap, mask, UM).ranking["rule"] == "activity"
    amap, mask = _two_plateaus(100.0, 95.5)
    assert find_hotspots(amap, mask, UM).ranking["rule"].startswith("area")
    # the threshold is a setting
    assert find_hotspots(amap, mask, UM, near_equal_activity=0.01).ranking["rule"] == "activity"


def test_naming_near_equal_and_larger_area_already_most_active_keeps_order():
    amap, mask = _two_plateaus(96.0, 100.0)  # the larger disk is also the more active
    found = find_hotspots(amap, mask, UM)
    assert found.ranking["rule"].startswith("area")
    assert dice(found.areas[0], disk((52, 58), 10)) > 0.9


def test_about_sentence_notes_the_area_rule_only_when_used():
    from types import SimpleNamespace

    from transientkit.region_page import _about

    def about(rule):
        info = {"regions": [{"label": "H1"}, {"label": "H2"}],
                "ranking": {"rule": rule, "mean_map_values": [9.11, 9.17], "near_equal_activity": 0.05}}
        return _about(SimpleNamespace(key="hot", info=info, names=["whole", "H1", "H2"]))

    assert "larger of the two areas" in about("area (activity within 5 %)")
    assert "larger of the two areas" not in about("activity")
