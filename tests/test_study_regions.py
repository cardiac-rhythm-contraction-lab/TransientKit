"""Region analyses in study mode (R3, D-053): the regions section of experiment.yaml, the reference recording of each
preparation (the first one read from a video, or the one marked in the reference column of samples.csv), its H1/H2
moved onto the other recordings, the choice in regions.json and audit.json, the region tabs linked from the index,
and nothing added when the regions are off."""

import json

import numpy as np
import pandas as pd
import pytest

import transientkit.readers as readers
from transientkit import analyze_study
from transientkit import roi as R
from transientkit.study import StudyError, load_study
from study_example import make_study
from synthetic import DT, paced_trace
from test_regions_hotspots import SPOTS, UM, spotted_video

SHIFTS = ((0, 0), (4, -5), (-3, 2))


@pytest.fixture
def study_folder(tmp_path, monkeypatch):
    """The synthetic study with the voltage of the first three recordings of one preparation read from videos of
    the same scene moved by ``SHIFTS`` (their calcium marked missing); the videos get a pixel size."""

    real = readers.open_recording

    def open_recording(path, *args, **kw):
        if str(path).endswith("_video.npy"):
            kw["um_per_px"] = UM
        return real(path, *args, **kw)

    monkeypatch.setattr(readers, "open_recording", open_recording)
    folder = make_study(tmp_path / "s", n_preparations=3, n_beats=12, missing_channel=False)
    samples = pd.read_csv(folder / "samples.csv", dtype=str, keep_default_na=False)
    preparation = samples.preparation.iloc[0]
    recordings = list(dict.fromkeys(samples.recording[samples.preparation.eq(preparation)]))[:3]
    trace, pulses = paced_trace(n_beats=12)
    (folder / "rois_given").mkdir()
    for recording, shift in zip(recordings, SHIFTS):
        video, mask = spotted_video(trace, SPOTS, shift)
        np.save(folder / "traces" / f"{recording}_video.npy", video)
        np.save(folder / "traces" / f"{recording}_video_pulses.npy", pulses)
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        vertices = [[45 + shift[1] + 33 * np.cos(a), 40 + shift[0] + 33 * np.sin(a)] for a in angles]
        R.save_roi(folder / "rois_given" / f"{recording}.json", R.polygon(mask.shape, vertices))
        v = samples.recording.eq(recording) & samples.channel.eq("V")
        c = samples.recording.eq(recording) & samples.channel.eq("Ca")
        samples.loc[v, ["file", "roi", "dt_ms", "pulses"]] = [f"traces/{recording}_video.npy",
                                                             f"rois_given/{recording}.json", f"{DT:g}",
                                                             f"traces/{recording}_video_pulses.npy"]
        samples.loc[c, ["file", "file_status", "pulses"]] = ["", "missing", f"traces/{recording}_video_pulses.npy"]
    samples.to_csv(folder / "samples.csv", index=False)
    return folder, recordings, samples


def info(out, recording, analysis="hotspots"):
    return json.loads((out / "series" / recording / analysis / "regions.json").read_text(encoding="utf-8"))


def test_default_reference_and_moved_hotspots(study_folder, tmp_path):
    folder, recordings, samples = study_folder
    result = analyze_study(folder, tmp_path / "out", regions={"layers": "parallel", "n_layers": 3, "hotspots": True})
    out = result.out_dir
    first = info(out, recordings[0])
    assert first["reference"] is None and [r["label"] for r in first["regions"]] == ["H1", "H2"]
    preparation = samples.preparation.iloc[0]
    assert first["reference_choice"] == {"preparation": preparation, "reference_series": recordings[0],
                                         "source": "default", "role": "reference"}
    labels = np.load(out / "series" / recordings[0] / "hotspots" / "labels.npy")
    for recording, shift in zip(recordings[1:], SHIFTS[1:]):
        moved = info(out, recording)
        assert moved["reference"]["series"] == recordings[0] and moved["reference"]["shift_px"] == list(shift)
        assert moved["reference_choice"]["role"] == "moved"
        assert np.array_equal(np.load(out / "series" / recording / "hotspots" / "labels.npy"),
                              np.roll(labels, shift, axis=(0, 1)))
    assert (out / "series" / recordings[0] / "layers" / "regions.json").is_file()
    other = samples.recording[~samples.recording.isin(recordings)].iloc[0]
    assert not (out / "series" / other / "hotspots").exists()  # trace files: no regions
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert audit["regions"]["references"][preparation] == {"reference_series": recordings[0], "source": "default"}
    assert audit["regions"]["series"][other]["notes"] == ["not read from a video: no regions"]
    page = (out / "series" / recordings[1] / "report.html").read_text(encoding="utf-8")
    assert 'data-tab="hot"' in page and 'data-tab="lay"' in page
    index = (out / "index.html").read_text(encoding="utf-8")
    assert f"series/{recordings[1]}/report.html#hot" in index
    # the main study tables are those of the same study without regions
    plain = analyze_study(folder, tmp_path / "plain")
    for name in ("statistics/statistics.csv", "statistics/values.csv", f"series/{recordings[1]}/beats.csv"):
        assert (out / name).read_bytes() == (plain.out_dir / name).read_bytes()
    assert "regions" not in json.loads((plain.out_dir / "audit.json").read_text(encoding="utf-8"))
    assert not (plain.out_dir / "series" / recordings[0] / "hotspots").exists()


def test_reference_column_and_experiment_yaml(study_folder, tmp_path):
    folder, recordings, samples = study_folder
    samples["reference"] = ""
    samples.loc[samples.recording.eq(recordings[1]), "reference"] = "yes"
    samples.to_csv(folder / "samples.csv", index=False)
    with open(folder / "experiment.yaml", "a", encoding="utf-8") as handle:
        handle.write("\nregions:\n  hotspots: true\n")
    study = load_study(folder)
    assert study.regions.hotspots and study.regions.layers == "off"
    assert study.reference_marks[recordings[1]] and not study.reference_marks[recordings[0]]
    out = analyze_study(folder, tmp_path / "out").out_dir
    first = info(out, recordings[0])
    assert first["reference_choice"]["source"] == "samples.csv"
    assert first["reference"]["series"] == recordings[1] and first["reference"]["shift_px"] == [-4, 5]
    assert info(out, recordings[1])["reference_choice"]["role"] == "reference"
    assert not (out / "series" / recordings[0] / "layers").exists()
    samples.loc[samples.recording.eq(recordings[2]), "reference"] = "true"
    samples.to_csv(folder / "samples.csv", index=False)
    with pytest.raises(StudyError, match="more than one reference"):
        analyze_study(folder, tmp_path / "bad")
    samples.loc[samples.recording.eq(recordings[2]), "reference"] = "maybe"
    samples.to_csv(folder / "samples.csv", index=False)
    with pytest.raises(StudyError, match="must be yes/true"):
        load_study(folder)


def test_reference_without_video_gives_reasons(study_folder, tmp_path):
    folder, recordings, samples = study_folder
    preparation = samples.preparation.iloc[0]
    trace_only = samples.recording[samples.preparation.eq(preparation) & ~samples.recording.isin(recordings)].iloc[0]
    samples["reference"] = ""
    samples.loc[samples.recording.eq(trace_only), "reference"] = "yes"
    samples.to_csv(folder / "samples.csv", index=False)
    out = analyze_study(folder, tmp_path / "out", regions={"hotspots": True}).out_dir
    moved = info(out, recordings[0])
    assert moved["regions"] == [] and moved["reference"]["shift_px"] is None
    assert "is not read from a video" in moved["reason"]


def test_region_section_errors(study_folder):
    folder, _, _ = study_folder
    with open(folder / "experiment.yaml", "a", encoding="utf-8") as handle:
        handle.write("\nregions:\n  layers: spiral\n")
    with pytest.raises(StudyError, match="regions"):
        load_study(folder)


def test_a_region_that_raises_never_fails_the_study(study_folder, tmp_path, monkeypatch):
    """A region trace that raises on the reference recording: the study and its tables stand, the reason is in
    regions.json and in the audit notes, the moved recordings say why they have no hotspots."""

    folder, recordings, samples = study_folder
    import transientkit.regions.hotspots as H
    import transientkit.regions.layers as LY

    real = LY.measure_channels

    def raising(recording, *args, **kw):
        if getattr(recording, "stem", None) == recordings[0]:
            raise KeyError("metric_name")
        return real(recording, *args, **kw)

    monkeypatch.setattr(LY, "measure_channels", raising)
    monkeypatch.setattr(H, "measure_channels", raising)
    out = analyze_study(folder, tmp_path / "out", regions={"layers": "parallel", "n_layers": 3,
                                                          "hotspots": True}).out_dir
    assert (out / "statistics" / "statistics.csv").is_file()
    series = json.loads((out / "audit.json").read_text(encoding="utf-8"))["regions"]["series"]
    for analysis in ("layers", "hotspots"):
        failed = info(out, recordings[0], analysis)
        assert failed["status"] == "failed" and "KeyError" in failed["reason"]
        assert any(f"The {analysis} analysis failed" in n for n in series[recordings[0]]["notes"])
    assert series[recordings[0]]["folders"] == []
    page = (out / "series" / recordings[0] / "report.html").read_text(encoding="utf-8")
    assert 'data-tab="hot"' not in page
    for recording in recordings[1:]:
        assert "The hotspots analysis failed" in info(out, recording)["reason"]
        assert (out / "series" / recording / "layers" / "beats.csv").is_file()


def test_a_zoomed_recording_gets_no_hotspots(study_folder, tmp_path, monkeypatch):
    """D-055 in a study: a recording of the preparation with another pixel size than its reference gets no
    hotspots and says why; the others are aligned on the organoid outline (the ROI)."""

    folder, recordings, samples = study_folder
    current = readers.open_recording

    def open_recording(path, *args, **kw):
        recording = current(path, *args, **kw)
        if str(path).endswith(f"{recordings[2]}_video.npy"):
            recording.um_per_px = UM * 2
        return recording

    monkeypatch.setattr(readers, "open_recording", open_recording)
    out = analyze_study(folder, tmp_path / "out", regions={"hotspots": True}).out_dir
    zoomed = info(out, recordings[2])
    assert zoomed["regions"] == [] and zoomed["reason"] == f"different zoom or frame from the reference {recordings[0]}"
    moved = info(out, recordings[1])
    assert moved["reference"]["alignment"] == "outline" and moved["reference"]["shift_px"] == list(SHIFTS[1])
