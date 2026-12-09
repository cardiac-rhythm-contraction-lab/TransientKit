"""The synthetic examples: deterministic, and every one runs through its mode with the known values recovered."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transientkit import analyze_batch, analyze_study, analyze_video, measure_trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import generate  # noqa: E402

# the video and trace examples are rounded to integers / 3 decimals, so their bytes do not depend on the library
ROUNDED_HASHES = {
    "traces": "36b68c18d4a7b84e9aecf29d1b8f2c5bbcbf9aa1e01bae1394a17045100eadaf",
    "videos": "6a8550c40a1a314c2535fc5eb6ef1ca1d5237c272404760f46f4427595749662",
}


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    folder = tmp_path_factory.mktemp("examples")
    generate.make_all(folder)
    return folder


def test_generation_is_deterministic(examples, tmp_path):
    generate.make_all(tmp_path)
    assert generate.folder_hash(tmp_path) == generate.folder_hash(examples)
    for name, expected in ROUNDED_HASHES.items():
        assert generate.folder_hash(examples / name) == expected, name


def test_command_line_writes_the_examples(tmp_path):
    assert generate.main([str(tmp_path)]) == 0
    assert (tmp_path / "study" / "samples.csv").is_file() and (tmp_path / "videos" / "brainvision_folder").is_dir()


@pytest.mark.parametrize("kind, prefix", [("voltage", "APD"), ("calcium", "CTD")])
def test_trace_examples_recover_the_known_values(examples, kind, prefix):
    known = json.loads((examples / "traces" / "known_values.json").read_text())
    pulses = pd.read_csv(examples / "traces" / "pulses_ms.csv").pulse_ms.to_numpy()
    result = measure_trace(np.load(examples / "traces" / f"{kind}.npy"), known["dt_ms"], kind, pulses_ms=pulses)
    assert len(result.beats) == known["n_beats"]
    medians = result.beat_metrics.groupby("metric_name").metric_value.median()
    for percent in (25, 50, 75, 90):
        truth = known[kind][f"{prefix}{percent}"]
        assert medians[f"{prefix}{percent}"] == pytest.approx(truth, rel=known["tolerance_percent"] / 100), percent


def test_raw_video_and_brainvision_folder_run_single_video(examples):
    videos = examples / "videos"
    raw = analyze_video(videos / "flat_export_V.raw", channels={"V": "voltage"}, roi="full_frame",
                        pulses=videos / "flat_export_pulses.csv", out_dir=examples / "out_raw")
    bv = analyze_video(videos / "brainvision_folder", channels={"CHV": "voltage", "CHC": "calcium"},
                       roi="full_frame", out_dir=examples / "out_bv")
    for result, channels in ((raw, ["V"]), (bv, ["CHV", "CHC"])):
        assert result.report.is_file()
        summary = pd.read_csv(result.report.parent / "summary.csv")
        assert summary.channel.tolist() == channels and (summary.n_beats == 16).all()
        assert (summary.rhythm_class == "uniform").all()
        assert (result.report.parent / "trace.csv").is_file() and (result.report.parent / "beats.csv").is_file()
        assert summary.confirmed_frequency_hz.iloc[0] == pytest.approx(2.0, abs=1e-2)
    assert pd.read_csv(raw.report.parent / "summary.csv").APD75_median.iloc[0] == pytest.approx(
        generate.true_duration_ms(90.0, 75), rel=0.05)


def test_videos_folder_runs_as_a_batch(examples):
    batch = analyze_batch(examples / "videos", channels={"V": "voltage", "CHV": "voltage", "CHC": "calcium"},
                          roi="full_frame", out_dir=examples / "out_batch")
    assert batch.count("failed") == 0 and batch.count("done") == 2
    assert (examples / "out_batch" / "index.html").is_file() and (examples / "out_batch" / "batch.csv").is_file()


def test_study_runs_and_the_designed_effects_are_in_the_table(examples):
    result = analyze_study(examples / "study", out_dir=examples / "out_study")
    out = result.report.parent
    assert result.report.name == "index.html" and (out / "audit.json").is_file() and (out / "series").is_dir()
    summary = pd.read_csv(out / "statistics" / "group_summary.csv")
    apd = summary[summary.metric_name.eq("APD75")].set_index(["group", "condition", "confirmed_frequency_hz"])["median"]
    for frequency in (1.0, 2.0):
        assert apd["mutant", "baseline", frequency] > apd["control", "baseline", frequency]  # the group prolongs
        assert apd["control", "drug", frequency] > apd["control", "baseline", frequency]  # the drug prolongs
    assert apd["control", "baseline", 2.0] < apd["control", "baseline", 1.0]  # a faster rate shortens


def test_tutorial_notebook_runs_and_is_committed_without_outputs(tmp_path, monkeypatch):
    import nbformat
    from nbclient import NotebookClient

    path = Path(__file__).resolve().parents[1] / "examples" / "tutorial.ipynb"
    notebook = nbformat.read(path, as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code and all(not cell.outputs and cell.execution_count is None for cell in code), "clear the outputs"
    monkeypatch.setenv("OM_EXAMPLES_DATA", str(tmp_path / "data"))
    NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
                   ).execute()  # every assert in the notebook must hold
    assert (tmp_path / "data" / "results" / "study" / "index.html").is_file()
