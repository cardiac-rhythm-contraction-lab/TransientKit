"""Region analyses in batch mode (R3, D-053): the reference series of each preparation (a .lif file: its first video
series by default; references.csv; the settings window), the reference analysed first, its H1/H2 moved onto the other
series, a failed reference reported as a reason, the choice written in regions.json and batch.csv, the index linking
to the region tabs, and batch outputs unchanged with the options off."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import transientkit.batch as B
from transientkit import roi as R
from transientkit.batch import BatchItem, analyze_batch, read_references, reference_choices
from synthetic import DT, paced_trace
from test_regions_hotspots import SPOTS, UM, spotted_video

SHIFTS = {"S1": (0, 0), "S2": (4, -5), "S3": (-3, 2)}


@pytest.fixture
def fake_lif(tmp_path, monkeypatch):
    """A folder with one ``prep.lif`` of three video series S1-S3 (the same scene moved by ``SHIFTS``) and one
    non-video series S0. ``open_recording`` and ``analyze_video`` are redirected to one ``.npy`` per series."""

    folder = tmp_path / "in"
    folder.mkdir()
    lif = folder / "prep.lif"
    lif.write_bytes(b"")
    trace, pulses = paced_trace(n_beats=12)
    files, masks = {}, {}
    for series, shift in SHIFTS.items():
        video, mask = spotted_video(trace, SPOTS, shift)
        files[series] = tmp_path / "videos" / series / "rec.npy"
        files[series].parent.mkdir(parents=True)
        np.save(files[series], video)
        masks[series] = mask
    real_open, real_analyze = B.open_recording, B.analyze_video
    calls = []

    def open_recording(path, series=None, **kw):
        return real_open(files[series] if series in files else path, **kw)

    def analyze_video(path, series=None, roi=None, **kw):
        calls.append((series, kw.get("hotspot_reference"), kw.get("hotspot_choice")))
        if series == "S3" and getattr(analyze_video, "fail", None) == "S3":
            raise RuntimeError("cannot read S3")
        given = R.Roi("given", {}, masks[series], background=R.background_mask(masks[series], gap_px=2),
                      method="test disk")
        kw["um_per_px"] = getattr(analyze_video, "zoom", {}).get(series, UM)
        return real_analyze(files[series], roi=given, **kw)

    monkeypatch.setattr(B, "open_recording", open_recording)
    monkeypatch.setattr(B, "analyze_video", analyze_video)
    items = [BatchItem("prep_S0", lif, series="S0", status="skipped",
                       error="not a video (no time axis or 3 frames or fewer)")]
    items += [BatchItem(f"prep_{s}", lif, series=s) for s in SHIFTS]
    return folder, items, pulses, calls, analyze_video


def run(folder, items, pulses, out, **options):
    return analyze_batch(folder, recordings=[BatchItem(i.label, i.path, i.series, i.status, i.error) for i in items],
                         channels={"rec": "voltage"}, dt_ms=DT, pulses=pulses, out_dir=out, **options)


def regions_json(result, label):
    item = next(i for i in result.items if i.label == label)
    return json.loads((item.result.out_dir / "hotspots" / "regions.json").read_text(encoding="utf-8"))


def test_default_reference_is_the_first_video_series(fake_lif, tmp_path):
    folder, items, pulses, calls, _ = fake_lif
    result = run(folder, items, pulses, tmp_path / "out", hotspots=True)
    assert [c[0] for c in calls] == ["S1", "S2", "S3"]
    assert calls[0][1] is None  # the reference is searched on itself
    ref = regions_json(result, "prep_S1")
    assert ref["reference"] is None and [r["label"] for r in ref["regions"]] == ["H1", "H2"]
    assert ref["reference_choice"] == {"preparation": "prep.lif", "reference_series": "S1", "source": "default",
                                       "role": "reference"}
    labels = np.load(next(i for i in result.items if i.label == "prep_S1").result.out_dir / "hotspots" / "labels.npy")
    for series in ("S2", "S3"):
        info = regions_json(result, f"prep_{series}")
        dy, dx = SHIFTS[series]
        assert info["reference"]["series"] == "S1" and info["reference"]["shift_px"] == [dy, dx]
        assert info["reference_choice"]["role"] == "moved" and info["reference_choice"]["source"] == "default"
        moved = np.load(next(i for i in result.items if i.label == f"prep_{series}").result.out_dir / "hotspots"
                        / "labels.npy")
        assert np.array_equal(moved, np.roll(labels, (dy, dx), axis=(0, 1)))
    table = pd.read_csv(result.table, keep_default_na=False)
    assert list(table.hotspot_reference[1:]) == ["S1"] * 3 and list(table.reference_source[1:]) == ["default"] * 3
    assert list(table.hotspot_role[1:]) == ["reference", "moved", "moved"]
    assert table.hotspot_shift_px[2] == "4 -5"
    index = result.index.read_text(encoding="utf-8")
    assert "report.html#hot" in index and "reference of prep.lif" in index


def test_references_csv_and_window_choose_another_series(fake_lif, tmp_path):
    folder, items, pulses, calls, _ = fake_lif
    (folder / "references.csv").write_text("file,reference_series\nprep.lif,S2\n", encoding="utf-8")
    assert read_references(folder) == {"prep.lif": "S2"}
    result = run(folder, items, pulses, tmp_path / "file", hotspots=True)
    assert [c[0] for c in calls] == ["S2", "S1", "S3"]  # the reference first
    info = regions_json(result, "prep_S1")
    assert info["reference"]["series"] == "S2" and info["reference_choice"]["source"] == "file"
    assert info["reference"]["shift_px"] == [-4, 5]
    calls.clear()
    result = run(folder, items, pulses, tmp_path / "window", hotspots=True, references={"prep": "S3"})
    assert [c[0] for c in calls] == ["S3", "S1", "S2"]
    info = regions_json(result, "prep_S2")
    assert info["reference_choice"] == {"preparation": "prep.lif", "reference_series": "S3", "source": "window",
                                        "role": "moved"}
    assert info["reference"]["shift_px"] == [7, -7]
    for given, message in (({"other.lif": "S1"}, "not a .lif file"), ({"prep.lif": "S9"}, "no series S9"),
                           ({"prep.lif": "S0"}, "not a video")):
        with pytest.raises(ValueError, match=message):
            run(folder, items, pulses, tmp_path / "bad", hotspots=True, references=given)
    assert not (tmp_path / "bad").exists()  # nothing written


def test_failed_reference_gives_reasons_not_hotspots(fake_lif, tmp_path):
    folder, items, pulses, calls, analyze = fake_lif
    analyze.fail = "S3"
    result = run(folder, items, pulses, tmp_path / "out", hotspots=True, references={"prep.lif": "S3"})
    status = {i.label: i.status for i in result.items}
    assert status["prep_S3"] == "failed" and status["prep_S1"] in ("done", "attention")
    for series in ("S1", "S2"):
        info = regions_json(result, f"prep_{series}")
        assert info["regions"] == [] and info["reference"]["shift_px"] is None
        assert "could not be analysed" in info["reason"] and "cannot read S3" in info["reason"]
    table = pd.read_csv(result.table, keep_default_na=False)
    assert table.hotspots_found[1] == "" and "cannot read S3" in table.hotspot_reason[1]


def test_reference_without_hotspots_moves_nothing(fake_lif, tmp_path, monkeypatch):
    folder, items, pulses, calls, _ = fake_lif
    import transientkit.regions.hotspots as H

    real = H.find_hotspots

    def none_found(amap, mask, pixel, **kw):
        search = real(amap, mask, pixel, **kw)
        return H.HotspotSearch([], search.threshold, search.components, "no area above the threshold (test)")

    monkeypatch.setattr(H, "find_hotspots", none_found)
    result = run(folder, items, pulses, tmp_path / "out", hotspots=True)
    info = regions_json(result, "prep_S2")
    assert info["regions"] == [] and info["reference"] == {"series": "S1", "shift_px": None, "score": None,
                                                            "shift_measured_px": None}
    assert info["reason"] == "the reference has no hotspot (no area above the threshold (test))"


def test_single_recordings_are_their_own_reference(tmp_path):
    items = [BatchItem("a", tmp_path / "a.npy"), BatchItem("b", tmp_path / "b.tif")]
    assert reference_choices(items) == {}
    with pytest.raises(ValueError, match="its own reference"):
        reference_choices(items, file_choices={"a.npy": "a"})


def test_options_off_outputs_unchanged(fake_lif, tmp_path):
    folder, items, pulses, calls, _ = fake_lif
    (folder / "references.csv").write_text("file,reference_series\nnot_here.lif,S2\n", encoding="utf-8")
    result = run(folder, items, pulses, tmp_path / "out")  # references.csv is not read without hotspots
    table = pd.read_csv(result.table)
    assert list(table.columns) == ["recording", "file", "series", "status", "error", "attention", "info",
                                   "frequency_hz", "beats", "rhythm", "roi", "report"]
    assert all(c[1] is None and c[2] is None for c in calls)
    assert "Regions" not in result.index.read_text(encoding="utf-8")
    assert not any((i.result.out_dir / "hotspots").exists() for i in result.items if i.result is not None)


def test_a_region_that_raises_never_fails_the_recording(fake_lif, tmp_path, monkeypatch):
    """A region trace that raises (here on the reference S1, layers and hotspots): S1 keeps its results, the
    reason is in each region folder's regions.json and in the notes; the other series say why they have none."""

    folder, items, pulses, calls, _ = fake_lif
    import transientkit.regions.hotspots as H
    import transientkit.regions.layers as LY

    def raising(recording, *args, **kw):
        if "S1" in str(getattr(recording, "path", "")) or "S1" in str(getattr(recording, "stem", "")):
            raise KeyError("metric_name")
        return real(recording, *args, **kw)

    real = LY.measure_channels
    monkeypatch.setattr(LY, "measure_channels", raising)
    monkeypatch.setattr(H, "measure_channels", raising)
    result = run(folder, items, pulses, tmp_path / "out", hotspots=True, layers="concentric", n_layers=3)
    s1 = next(i for i in result.items if i.label == "prep_S1")
    assert s1.status == "attention" and s1.result is not None and (s1.result.out_dir / "beats.csv").is_file()
    for name in ("layers", "hotspots"):
        info = json.loads((s1.result.out_dir / name / "regions.json").read_text(encoding="utf-8"))
        assert info["status"] == "failed" and "KeyError" in info["reason"] and "metric_name" in info["reason"]
        assert [p.name for p in (s1.result.out_dir / name).iterdir()] == ["regions.json"]
        assert name not in s1.result.regions and any(f"The {name} analysis failed" in n for n in s1.notes)
    assert json.loads((s1.result.out_dir / "hotspots" / "regions.json").read_text(encoding="utf-8"))[
        "reference_choice"]["role"] == "reference"
    page = s1.result.report.read_text(encoding="utf-8")
    assert 'data-tab="hot"' not in page and 'data-tab="lay"' not in page and "The hotspots analysis failed" in page
    for series in ("S2", "S3"):
        info = regions_json(result, f"prep_{series}")
        assert info["regions"] == [] and "The hotspots analysis failed" in info["reason"]
    table = pd.read_csv(result.table, keep_default_na=False)
    assert table.status[1] == "attention"
    assert "KeyError" in table.hotspot_reason[1] and "KeyError" in table.attention[1]


def test_outline_shift_and_silhouette():
    """D-055: the outline of a shifted copy gives back the shift and an overlap of 1; without an object mask the
    silhouette of the image is the outline."""

    from transientkit.regions.hotspots import object_outline, outline_shift, silhouette

    yy, xx = np.mgrid[:80, :90]
    disk = (yy - 40) ** 2 + (xx - 42) ** 2 < 25 ** 2
    for dy, dx in ((0, 0), (5, -3), (-7, 11)):
        moved = np.roll(disk, (dy, dx), axis=(0, 1))
        shift, dice = outline_shift(disk, moved)
        assert shift == (dy, dx) and dice == pytest.approx(1.0)
    # a smooth bright organoid on a dark background: its silhouette moves with it
    noise = np.random.default_rng(0).normal(0, 2, (120, 130))
    yy, xx = np.mgrid[:120, :130]
    bump = lambda dy, dx: 100.0 + 400.0 * np.exp(-((yy - 60 - dy) ** 2 + (xx - 62 - dx) ** 2) / (2 * 25.0 ** 2))
    outline, how = object_outline(np.ones((120, 130), bool), lambda: bump(0, 0) + noise)
    assert how == "silhouette of the mean image" and np.array_equal(outline, silhouette(bump(0, 0) + noise))
    assert outline[60, 62] and not outline[0, 0] and 0.4 < outline.mean() < 0.6
    shift, dice = outline_shift(outline, silhouette(bump(6, -4) + noise))
    assert shift == (6, -4) and dice > 0.95
    assert object_outline(disk, lambda: image)[1] == "ROI mask"


def test_default_reference_is_the_widest_view():
    from transientkit.batch import default_reference

    lif = Path("x.lif")
    items = [BatchItem("x_A", lif, "A", um_per_px=0.28, frame_shape=(512, 512)),
             BatchItem("x_B", lif, "B", status="skipped", um_per_px=1.78, frame_shape=(512, 512)),
             BatchItem("x_C", lif, "C", um_per_px=0.12, frame_shape=(128, 512)),
             BatchItem("x_D", lif, "D", um_per_px=1.784, frame_shape=(128, 512)),
             BatchItem("x_E", lif, "E", um_per_px=1.78, frame_shape=(512, 512)),
             BatchItem("x_F", lif, "F", um_per_px=1.79, frame_shape=(512, 512))]
    assert default_reference(items).series == "E"  # widest (B skipped), then the common 512 x 512 shape
    assert reference_choices(items)["x.lif"].series == "E"
    assert default_reference([BatchItem("x_G", lif, "G"), BatchItem("x_H", lif, "H")]).series == "G"


def test_a_zoomed_series_gets_no_hotspots(fake_lif, tmp_path):
    folder, items, pulses, calls, analyze = fake_lif
    analyze.zoom = {"S3": UM * 2}
    result = run(folder, items, pulses, tmp_path / "out", hotspots=True)
    info = regions_json(result, "prep_S3")
    assert info["regions"] == [] and info["reason"] == "different zoom or frame from the reference S1"
    assert not (next(i for i in result.items if i.label == "prep_S3").result.out_dir / "hotspots"
                / "labels.npy").exists() or not np.load(
        next(i for i in result.items if i.label == "prep_S3").result.out_dir / "hotspots" / "labels.npy").any()
    moved = regions_json(result, "prep_S2")
    assert moved["reference"]["alignment"] == "outline" and moved["reference"]["outline"] == "ROI mask"
    assert moved["reference"]["shift_px"] == [4, -5] and moved["reference"]["outline_dice"] > 0.95
    table = pd.read_csv(result.table, keep_default_na=False)
    assert table.hotspot_reason[3] == "different zoom or frame from the reference S1"
