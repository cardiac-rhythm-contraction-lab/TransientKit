"""The launcher's non-GUI logic, and that Run.py imports without opening a window."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from transientkit import launcher as L
from synthetic import bv_folder

ROOT = Path(__file__).resolve().parents[1]


def test_classify(tmp_path):
    folder, _, _ = bv_folder(tmp_path / "acq")
    assert L.classify(folder) == "bv_folder"
    assert L.classify(folder / "CHV.raw") == "video"
    np.save(tmp_path / "v.npy", np.zeros((4, 3, 3)))
    assert L.classify(tmp_path / "v.npy") == "video"
    (tmp_path / "x.lif").write_bytes(b"")
    assert L.classify(tmp_path / "x.lif") == "lif"
    assert L.classify(tmp_path) == "batch_folder"
    (tmp_path / "empty").mkdir()
    assert L.classify(tmp_path / "empty") == "folder"
    (tmp_path / "samples.csv").write_text("recording\n")
    assert L.classify(tmp_path) == "study_folder"
    (tmp_path / "notes.txt").write_text("x")
    assert L.classify(tmp_path / "notes.txt") == "unsupported"
    assert L.classify(tmp_path / "missing.raw") == "unsupported"


def test_settings_roundtrip_and_remembered_roles(tmp_path, monkeypatch):
    monkeypatch.setenv(L.SETTINGS_ENV, str(tmp_path / "s" / "settings.json"))
    assert L.load_settings() == {}
    assert L.default_roles(["A", "B", "Transmission", "D"]) == {
        "A": "voltage", "B": "calcium", "Transmission": "reference", "D": "ignore"}
    settings = L.remember({}, roles={"A": "calcium", "B": "voltage"}, folder=tmp_path, roi="object", binning=2)
    L.save_settings(settings)
    loaded = L.load_settings()
    assert loaded["roi"] == "object" and loaded["binning"] == 2 and loaded["last_folder"] == str(tmp_path)
    assert L.default_roles(["A", "B", "C"], loaded) == {"A": "calcium", "B": "voltage", "C": "voltage"}
    (tmp_path / "s" / "settings.json").write_text("not json")
    assert L.load_settings() == {}


def test_parse_window_and_float():
    assert L.parse_window("", " ") is None
    assert L.parse_window("100", "") == (100.0, None)
    assert L.parse_window("", "2500,5") == (None, 2500.5)
    for start, end in (("-1", ""), ("300", "200"), ("abc", "")):
        with pytest.raises(ValueError):
            L.parse_window(start, end)
    with pytest.raises(ValueError):
        L.parse_float("0", "dt", positive=True)


def test_build_arguments_and_warnings(tmp_path):
    args = L.build_arguments(tmp_path / "v.npy", roles={"v": "voltage"}, dt_ms=2.0, pulses="none",
                             window_ms=(10.0, None), binning=2)
    assert args["pulses"] is None and args["dt_ms"] == 2.0 and args["binning"] == 2
    assert L.build_arguments(tmp_path, roles={"v": "calcium"}, pulses="csv", pulse_csv="p.csv")["pulses"] == "p.csv"
    with pytest.raises(ValueError):
        L.build_arguments(tmp_path, roles={"v": "reference"})
    with pytest.raises(ValueError):
        L.build_arguments(tmp_path, roles={"v": "voltage"}, pulses="csv")
    info = L.Inspection(kind="video", has_pulses=False)
    assert L.run_warnings(info, "auto", None) and not L.run_warnings(info, "auto", (0.0, 100.0))
    assert not L.run_warnings(L.Inspection(kind="video", has_pulses=True), "auto", None)


def test_inspect_bv_folder_and_npy(tmp_path):
    folder, pulses, _ = bv_folder(tmp_path / "acq")
    info = L.inspect(folder)
    assert info.channels == ["CHC", "CHV"] and info.has_pulses and not info.needs_dt
    assert info.frame_shapes["CHV"] == (24, 28)
    np.save(tmp_path / "v.npy", np.zeros((6, 3, 3)))
    info = L.inspect(tmp_path / "v.npy")
    assert info.needs_dt and info.dt_ms is None and info.channels == ["v"]


def test_run_py_imports_without_gui():
    spec = importlib.util.spec_from_file_location("run_launcher", ROOT / "Run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # defines functions only; main() is not called on import
    assert callable(module.main) and set(module.ROLE_LABELS) == {"voltage", "calcium", "reference", "ignore"}
