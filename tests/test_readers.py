"""Readers on tiny generated files: BV folder and flat export, pulses, TIFF, NPY and LIF (fake liffile)."""

import json
import sys
import types

import numpy as np
import pytest
import tifffile

from transientkit.readers import (ChannelMetadataError, list_lif_series, load_analog, open_recording,
                               parse_acquisition_log, probe_video_asset, pulses_from_csv, recording_kind)
from synthetic import DT, bv_folder, pulse_signal, sidecar, write_dat, write_raw


@pytest.mark.parametrize("prefix", [0, 256])
def test_bv_folder_channels_frames_pulses(tmp_path, prefix):
    folder, pulses, videos = bv_folder(tmp_path / "acq", prefix_bytes=prefix, header=True)
    assert recording_kind(folder) == "bv_folder"
    with open_recording(folder) as rec:
        assert rec.format == "bv_folder"
        assert set(rec.channels) == {"CHV", "CHC"}
        assert rec.dt_ms == pytest.approx(DT)
        assert rec.um_per_px is None
        for name, (video, _) in videos.items():
            channel = rec.channel(name)
            assert channel.shape == video.shape and channel.dtype == np.uint16
            np.testing.assert_array_equal(channel.frames(3, 9), video[3:9])
            chunks = np.concatenate([c for _, c in channel.iter_chunks(7)])
            np.testing.assert_array_equal(chunks, video)
        np.testing.assert_allclose(rec.pulses_ms, pulses, atol=0.011)
        assert "acquisition_log" in rec.pulse_source
        assert rec.metadata["probes"]["CHV"]["prefix_bytes"] == prefix


def test_bv_file_in_folder_opens_its_folder(tmp_path):
    folder, _, _ = bv_folder(tmp_path / "acq")
    assert recording_kind(folder / "CHV.raw") == "bv_video"
    with open_recording(folder / "CHV.raw") as rec:
        assert rec.format == "bv_folder" and set(rec.channels) == {"CHV", "CHC"}


def test_pulse_sample_period_default_is_flagged(tmp_path):
    folder, pulses, _ = bv_folder(tmp_path / "acq", log=False)
    with open_recording(folder) as rec:
        assert "device_default_unconfirmed" in rec.pulse_source
        assert any("0.01 ms assumed" in w for w in rec.warnings)
        np.testing.assert_allclose(rec.pulses_ms, pulses, atol=0.011)


def test_bv_flat_export_groups_by_stem_and_reads_tiff_channel(tmp_path):
    video = (np.arange(6 * 8 * 10) % 500).astype(np.uint16).reshape(6, 8, 10)
    write_raw(tmp_path / "run1_A.raw", video)
    tifffile.imwrite(tmp_path / "run1_B.tif", video + 1)
    (tmp_path / "run1_B.json").write_text(json.dumps(sidecar(6, 8, 10)))
    write_raw(tmp_path / "run1_after_A.raw", video)  # another recording sharing the prefix
    with open_recording(tmp_path / "run1_A.raw") as rec:
        assert rec.format == "bv_flat" and rec.metadata["stem"] == "run1"
        assert set(rec.channels) == {"A", "B"}
        np.testing.assert_array_equal(rec.channel("B").frames(), video + 1)
        assert rec.pulses_ms is None
    with open_recording(tmp_path / "run1_after_A.raw") as rec:
        assert set(rec.channels) == {"A"}


def test_probe_reports_truncated_raw(tmp_path):
    video = np.zeros((5, 4, 6), np.uint16)
    path = write_raw(tmp_path / "x_C.raw", video)
    path.write_bytes(path.read_bytes()[:-10])
    probe = probe_video_asset(path, path.with_suffix(".json"))
    assert probe.status == "incomplete" and probe.observed_frame_count == 4
    with pytest.raises(ChannelMetadataError):
        open_recording(path)


def test_load_analog_detects_header_and_log_parsing(tmp_path):
    signal = pulse_signal([10.0, 30.0], 50.0)
    for header in (False, True):
        path = write_dat(tmp_path / f"p{header}.dat", signal, header=header)
        np.testing.assert_array_equal(load_analog(path), signal)
    parsed = parse_acquisition_log("Input sampling rate: 0,02 ms\nPulse output 1 Enabled: False\n"
                                   "Pulse output 1 Period 1: 250 ms\n")
    assert parsed["analog_sample_period_ms"] == 0.02 and parsed["stimulator_enabled"] is False
    assert parsed["period_1_ms"] == 250.0


@pytest.mark.parametrize("text", ["pulse_time_ms\n300\n800\n1300\n", "300\n800\n1300\n",
                                  "index;time_ms\n0;300\n1;800\n2;1300\n"])
def test_pulses_from_csv(tmp_path, text):
    path = tmp_path / "p.csv"
    path.write_text(text)
    np.testing.assert_array_equal(pulses_from_csv(path), [300.0, 800.0, 1300.0])


def test_tiff_needs_frame_period_unless_imagej_metadata(tmp_path):
    video = np.random.default_rng(0).integers(0, 1000, (7, 5, 6)).astype(np.uint16)
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(plain, video)
    assert recording_kind(plain) == "tiff"
    with pytest.raises(ValueError, match="dt_ms"):
        open_recording(plain)
    with open_recording(plain, dt_ms=2.5) as rec:
        assert rec.dt_ms == 2.5 and rec.channel("plain").shape == (7, 5, 6)
        np.testing.assert_array_equal(rec.channel("plain").frames(), video)
    imagej = tmp_path / "ij.tif"
    tifffile.imwrite(imagej, video, imagej=True, metadata={"axes": "TYX", "finterval": 0.004})
    with open_recording(imagej) as rec:
        assert rec.dt_ms == pytest.approx(4.0)
        np.testing.assert_array_equal(rec.channel("ij").frames(2, 4), video[2:4])


def test_npy_reader(tmp_path):
    video = np.arange(4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2)
    np.save(tmp_path / "v.npy", video)
    with pytest.raises(ValueError, match="dt_ms"):
        open_recording(tmp_path / "v.npy")
    with open_recording(tmp_path / "v.npy", dt_ms=1.0, um_per_px=2.0) as rec:
        assert rec.um_per_px == 2.0 and rec.channel("v").dtype == np.float32
        np.testing.assert_array_equal(rec.channel("v").mean_image(), video.mean(axis=0))
        assert rec.channel("v").reference_image().shape == (3, 2)


class _FakeImage:
    def __init__(self, name, data, fps=20.0, um=1.5):
        self.name, self.path, self._data = name, f"Folder/{name}", data
        t, c, y, x = data.shape
        self.dims = ("T", "C", "Y", "X")
        self.sizes = {"T": t, "C": c, "Y": y, "X": x}
        self.dtype = data.dtype
        self.coords = {"T": np.arange(t) / fps, "C": np.array([f"Ch{i}" for i in range(c)]),
                       "X": np.arange(x) * um * 1e-6 - 3e-4, "Y": np.arange(y) * um * 1e-6}
        self.reads = []

    def frame(self, T=0, C=0):
        self.reads.append((T, C))
        return self._data[T, C]


@pytest.fixture
def fake_liffile(monkeypatch):
    data = np.random.default_rng(0).integers(0, 255, (9, 3, 6, 8)).astype(np.uint8)
    images = [_FakeImage("Series001", data[:2]), _FakeImage("Series002", data)]

    class LifFile:
        def __init__(self, path):
            self.filename, self.images, self.closed = str(path), images, False

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    module = types.ModuleType("liffile")
    module.LifFile = LifFile
    monkeypatch.setitem(sys.modules, "liffile", module)
    return data, images


def test_lif_series_listing_and_lazy_frames(tmp_path, fake_liffile):
    data, images = fake_liffile
    path = tmp_path / "x.lif"
    path.write_bytes(b"")
    rows = list_lif_series(path)
    assert [r["name"] for r in rows] == ["Series001", "Series002"]
    assert rows[1]["channels"] == ["Ch0", "Ch1", "Ch2"] and rows[1]["n_frames"] == 9
    assert rows[1]["frame_rate_hz"] == pytest.approx(20.0) and rows[1]["um_per_px"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="series"):
        open_recording(path)
    with open_recording(path, series="Series002") as rec:
        assert rec.format == "lif" and rec.metadata["series"] == "Series002"
        assert rec.dt_ms == pytest.approx(50.0) and rec.um_per_px == pytest.approx(1.5)
        assert rec.stem == "x_Series002"
        images[1].reads.clear()
        np.testing.assert_array_equal(rec.channel("Ch1").frames(2, 5), data[2:5, 1])
        assert images[1].reads == [(2, 1), (3, 1), (4, 1)]  # only the frames asked for
        np.testing.assert_array_equal(rec.channel("Ch2").mean_image(),
                                      (data[:, 2].astype(np.float64).sum(0) / 9).astype(np.float32))
    with pytest.raises(KeyError):
        open_recording(path, series="Series999")


def test_flat_export_ignores_files_of_a_longer_sibling_stem(tmp_path):
    video = (np.arange(6 * 8 * 10) % 500).astype(np.uint16).reshape(6, 8, 10)
    trains = (("run1", [100.0, 600.0, 1100.0, 1600.0]), ("run1_drug", [150.0, 650.0, 1150.0, 1650.0]))
    for stem, pulses in trains:
        write_raw(tmp_path / f"{stem}_A.raw", video)
        write_dat(tmp_path / f"{stem}_ESTM-9 Pulse output 1.dat", pulse_signal(pulses, 2000.0))
        (tmp_path / f"{stem}_summary.txt").write_text(
            "Pulse output 1 Enabled : True\nInput sampling rate : ± 0.01 ms\n", encoding="utf-8")
    for stem, pulses in trains:
        with open_recording(tmp_path / f"{stem}_A.raw") as rec:
            assert rec.metadata["stem"] == stem
            np.testing.assert_allclose(rec.pulses_ms, pulses, atol=0.011)
            assert rec.metadata["pulses"]["log_file"].endswith(f"{stem}_summary.txt")
            assert rec.metadata["pulses"]["sample_period_source"] == "acquisition_log"


def test_two_pulse_files_are_reported_not_guessed(tmp_path):
    video = np.zeros((4, 3, 5), np.uint16)
    write_raw(tmp_path / "run1_A.raw", video)
    write_dat(tmp_path / "run1_ESTM-9 Pulse output 1.dat", pulse_signal([10.0], 50.0))
    write_dat(tmp_path / "run1_other Pulse output 1.dat", pulse_signal([20.0], 50.0))
    with open_recording(tmp_path / "run1_A.raw") as rec:
        assert rec.pulses_ms is None and rec.metadata["pulses"]["status"] == "ambiguous"
        assert any("Several pulse files" in w for w in rec.warnings)
