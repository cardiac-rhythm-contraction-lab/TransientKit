"""Study mode on the synthetic example study: format checks, stages, statistics, report and the launcher branch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transientkit import analyze_study
from transientkit.study import StudyError, load_study
from transientkit.study.inference import benjamini_hochberg, exact_rank_sum_p, exact_signed_rank_p
from study_example import make_study



@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    folder = make_study(tmp_path_factory.mktemp("study") / "example")
    return folder, analyze_study(folder, stage_folders=True)


def test_load_study_views(tmp_path):
    study = load_study(make_study(tmp_path / "s", n_beats=6))
    assert study.groups == ("control", "mutant") and study.conditions == ("baseline", "drug")
    assert study.channels == ["V", "Ca"] and study.cohorts == [("V", "main", "V_main"), ("Ca", "main", "Ca_main")]
    assert study.main_scheme == "all_doses" and study.dose_schemes[0]["doses"] == []
    assert study.frequencies == (1.0, 2.0)


def test_study_folder_errors_are_explained(tmp_path):
    folder = make_study(tmp_path / "s", n_beats=6)
    samples = pd.read_csv(folder / "samples.csv")
    samples.drop(columns="group").to_csv(folder / "samples.csv", index=False)
    with pytest.raises(StudyError, match="group"):
        load_study(folder)


def test_stages_and_lock(analysed):
    _, result = analysed
    for stage in ("01_traces", "02_measurements", "03_qc", "04_cohorts", "05_statistics"):
        assert (result.out_dir / stage).is_dir()
    traces = pd.read_csv(result.out_dir / "04_cohorts/traces.csv")
    assert traces.groupby("cohort").locked.sum().to_dict() == {"Ca_main": 31, "V_main": 32}
    status = pd.read_csv(result.out_dir / "04_cohorts/recording_channels.csv")
    assert status.status.value_counts().to_dict() == {"locked": 63, "channel_missing": 1}


def test_preparation_is_the_unit_and_contrasts(analysed):
    _, result = analysed
    stats = result.out_dir / "05_statistics"
    recording = pd.read_csv(stats / "recording_metrics.csv")
    preparation = pd.read_csv(stats / "preparation_metrics.csv")
    one = recording[recording.metric_name.eq("APD75") & recording.cohort.eq("V_main")]
    prep = preparation[preparation.metric_name.eq("APD75") & preparation.cohort.eq("V_main")]
    assert len(one) == 32 and len(prep) == 32  # one recording per preparation x condition x frequency
    contrasts = pd.read_csv(stats / "contrasts.csv")
    primary = contrasts[contrasts.metric_role.eq("primary")]
    assert set(primary.contrast_type) == {"control_vs_mutant", "baseline_vs_drug_paired",
                                          "drug_delta_control_vs_mutant"}
    group = primary[primary.contrast_type.eq("control_vs_mutant") & primary.cohort.eq("V_main")]
    assert (group.estimate > 0).all()  # the mutant has the longer decay
    paired = primary[primary.contrast_type.eq("baseline_vs_drug_paired") & primary.cohort.eq("V_main")]
    assert (paired.estimate > 0).all() and set(paired.paired_group) == {"control", "mutant"}
    # BH within the one primary family of the table
    family = primary[primary.q_family.notna()]
    assert family.family.nunique() == 1
    np.testing.assert_allclose(family.sort_values("p_value").q_family,
                               np.sort(benjamini_hochberg(family.p_value.to_numpy())), rtol=1e-12)  # CSV text


def test_exact_tests():
    assert exact_rank_sum_p(np.array([1., 2, 3, 4]), np.array([5., 6, 7, 8])) == pytest.approx(2 / 70)
    assert exact_signed_rank_p(np.array([1., 2, 3, 4])) == pytest.approx(2 / 16)


def test_report_wording(analysed):
    _, result = analysed
    assert result.report.name == "index.html"
    index = result.report.read_text(encoding="utf-8")
    assert "Main result" in index and "not detected" in index and "pairs" in index
    text = (result.out_dir / "statistics" / "statistics.html").read_text(encoding="utf-8")
    assert "“Not detected” is not “no difference”" in text
    assert "not detected" in text and "Primary contrasts" in text and "<img" in text


def test_default_layout_has_no_stage_folders(tmp_path):
    folder = make_study(tmp_path / "s", n_preparations=2, n_beats=6, missing_channel=False)
    result = analyze_study(folder, tmp_path / "out")
    assert sorted(p.name for p in result.out_dir.iterdir()) == ["audit.json", "index.html", "series", "statistics"]
    assert sorted(p.name for p in (result.out_dir / "statistics").iterdir()) == [
        "figures", "group_summary.csv", "statistics.csv", "statistics.html", "values.csv"]
    assert {p.suffix for p in (result.out_dir / "statistics" / "figures").iterdir()} == {".png"}
    series = sorted((result.out_dir / "series").iterdir())
    assert len(series) == pd.read_csv(folder / "samples.csv").recording.nunique()
    for path in series:
        assert sorted(p.name for p in path.iterdir()) == ["beats.csv", "report.html", "summary.csv", "summary.json",
                                                          "trace.csv", "trace.png"]
    text = (result.out_dir / "audit.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    audit = json.loads(text)
    assert set(audit) == {"study", "series", "statistics_detail", "failures"}
    assert {"recording_values", "leave_one_out", "rhythm_prevalence"} <= set(audit["statistics_detail"])
    assert "contrasts" not in audit["statistics_detail"] and "beat_values" not in audit["statistics_detail"]
    one = audit["series"][series[0].name]["V"]
    assert one["beats"]["included_in_statistics"]["primary"] and "03_qc/trace_eligibility" in one
    trace = pd.read_csv(series[0] / "trace.csv")
    assert list(trace.columns) == ["frame", "time_ms", "V_signal", "Ca_signal"]  # trace files: the signal only
    info = json.loads((series[0] / "summary.json").read_text(encoding="utf-8"))
    assert "trace supplied by the user" in info["channels"]["V"]["trace"]


def test_video_sample_uses_its_roi_file(tmp_path):
    from transientkit import roi as R
    from transientkit.study.traces import load_values

    folder = make_study(tmp_path / "s", n_preparations=3, n_beats=6, missing_channel=False)
    rng = np.random.default_rng(0)
    video = rng.integers(0, 4000, size=(50, 40, 60)).astype(np.uint16)
    np.save(folder / "traces" / "video.npy", video)
    roi = R.electrodes((40, 60), [[2, 5], [55, 8], [3, 30], [57, 34]], margin_px=2)
    R.save_roi(folder / "rois_given" / "video.json", roi)
    samples = pd.read_csv(folder / "samples.csv", dtype=str, keep_default_na=False)
    samples.loc[0, "file"] = "traces/video.npy"
    samples["roi"] = ""
    samples.loc[0, "roi"] = "rois_given/video.json"
    samples.to_csv(folder / "samples.csv", index=False)
    study = load_study(folder)
    sample = study.samples.iloc[0].to_dict()
    values, dt = load_values(study, sample, tmp_path / "out")
    assert dt == float(sample["dt_ms"])
    assert np.array_equal(values, np.mean(video[:, roi.mask], axis=1, dtype=np.float64))
    automatic, _ = load_values(study, {**sample, "roi": ""}, tmp_path / "out2")
    assert np.array_equal(automatic, np.mean(video.reshape(50, -1), axis=1, dtype=np.float64))  # full frame

    # the whole study: the series of the video sample has roi.png and the ROI mean next to the signal
    result = analyze_study(folder, tmp_path / "study_out")
    series = result.out_dir / "series" / samples.loc[0, "recording"]
    names = {p.name for p in series.iterdir()}
    assert {"roi.png", f"roi_{samples.loc[0, 'channel']}.json"} <= names
    channel = samples.loc[0, "channel"]
    trace = pd.read_csv(series / "trace.csv", float_precision="round_trip")
    assert {f"{channel}_raw", f"{channel}_signal"} <= set(trace.columns)
    signal = trace[f"{channel}_signal"].dropna().to_numpy()  # shorter channels are padded with empty cells
    assert np.array_equal(signal, np.mean(video[:, roi.mask], axis=1, dtype=np.float64))
    info = json.loads((series / "summary.json").read_text(encoding="utf-8"))
    assert info["channels"][channel]["source"] == "video" and info["channels"][channel]["roi"]["file"]

    with pytest.raises(ValueError, match="only to a video"):
        load_values(study, study.samples.iloc[1].to_dict() | {"roi": "rois_given/video.json"})
    samples.loc[0, "roi"] = "rois_given/absent.json"
    samples.to_csv(folder / "samples.csv", index=False)
    with pytest.raises(StudyError, match="ROI file"):
        load_study(folder)
