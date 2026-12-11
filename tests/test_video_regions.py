"""Region options of the single-video path: ``analyze_video(..., layers=..., hotspots=...)`` writes the region
folders of ``dev/regions_contract.md`` before the report, and the report shows them as tabs."""

import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from transientkit import analyze_video
from transientkit import roi as R
from transientkit import video as V
from transientkit.regions.layers import FILES as LAYER_FILES
from synthetic import DT, paced_trace
from test_regions_layers import UM, layered_video

FIXTURE = Path(__file__).resolve().parent / "data" / "regions_fixture"


def recording(tmp_path):
    trace, pulses = paced_trace(n_beats=10)
    video, mask = layered_video(trace)
    path = tmp_path / "rec.npy"
    np.save(path, video)
    roi = R.Roi("given", {}, mask, background=R.background_mask(mask, gap_px=3), method="test disk")
    return path, roi, pulses


def analyse(tmp_path, name, **options):
    path, roi, pulses = recording(tmp_path)
    return analyze_video(path, channels={"rec": "voltage"}, dt_ms=DT, um_per_px=UM, roi=roi, pulses=pulses,
                         out_dir=tmp_path / name, **options)


@pytest.mark.parametrize("options, geometry, direction", [
    (dict(layers="concentric", n_layers=4, edge_exclusion_um=4.0), "concentric", None),
    (dict(layers="parallel", n_layers=3), "parallel", "long_axis"),
    (dict(layers="parallel", n_layers=5, direction="manual", angle_deg=90), "parallel", "manual"),
])
def test_layers_option_writes_the_folder_and_the_tab(tmp_path, options, geometry, direction):
    result = analyse(tmp_path, "out", **options)
    folder = result.out_dir / "layers"
    assert result.regions == {"layers": folder}
    assert sorted(p.name for p in folder.iterdir()) == sorted(LAYER_FILES)
    meta = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
    assert meta["analysis"] == "layers" and meta["geometry"] == geometry and meta["n_layers"] == options["n_layers"]
    assert meta["direction"] == direction
    if direction == "manual":
        assert meta["angle_deg"] == 90
    assert not (result.out_dir / "hotspots").exists()
    page = result.report.read_text(encoding="utf-8")
    assert ">Layers<" in page and ">Hotspots<" not in page


def test_options_off_change_nothing(tmp_path, monkeypatch):
    from transientkit import video_page

    original = video_page.render
    monkeypatch.setattr(video_page, "render", lambda *a, **k: original(*a, **{**k, "created": "2026-12-10 12:00"}))
    plain = analyse(tmp_path, "a")
    off = analyse(tmp_path, "b", layers="off", hotspots=False, n_layers=7, direction="manual", angle_deg=12.0)
    none = analyse(tmp_path, "c", layers=None)
    for result in (plain, off, none):
        assert result.regions == {}
        assert sorted(p.name for p in result.out_dir.iterdir()) == sorted(V.FILES)
    # the page does not depend on the options (summary.json differs only in its creation time)
    assert plain.report.read_bytes() == off.report.read_bytes() == none.report.read_bytes()
    for name in ("beats.csv", "summary.csv", "trace.csv"):
        assert (plain.out_dir / name).read_bytes() == (off.out_dir / name).read_bytes()


def fake_hotspots(calls):
    """A stand-in for ``transientkit.regions.hotspots`` (built in parallel): copies the fixture's folder."""

    def analyze_hotspots(out_dir, recording, outputs, rois, *, pulses_ms=None, config=None, reference=None,
                         image=None):
        calls.append(dict(out_dir=Path(out_dir), channels=list(outputs), rois=rois, pulses_ms=pulses_ms,
                          config=config, reference=reference, image=image,
                          report_exists=(Path(out_dir) / "report.html").exists()))
        shutil.copytree(FIXTURE / "hotspots", Path(out_dir) / "hotspots")

    return types.SimpleNamespace(analyze_hotspots=analyze_hotspots)


def test_hotspots_option_calls_the_module_before_the_report(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(V, "hotspots_module", lambda: fake_hotspots(calls))
    result = analyse(tmp_path, "out", hotspots=True, layers="concentric")
    assert len(calls) == 1
    call = calls[0]
    assert call["out_dir"] == result.out_dir and call["channels"] == ["rec"] and call["reference"] is None
    assert not call["report_exists"]  # the folders are written before the report
    assert isinstance(call["rois"]["rec"], R.Roi) and call["rois"]["rec"].mask.sum() > 0
    np.testing.assert_array_equal(call["pulses_ms"], paced_trace(n_beats=10)[1])
    assert result.regions == {"layers": result.out_dir / "layers", "hotspots": result.out_dir / "hotspots"}
    page = result.report.read_text(encoding="utf-8")
    assert ">Layers<" in page and ">Hotspots<" in page


def test_hotspots_missing_is_a_clear_error_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "transientkit.regions.hotspots", None)  # as if the module were not installed
    with pytest.raises(RuntimeError, match="hotspots analysis is not available"):
        analyse(tmp_path, "out", hotspots=True)
    assert not (tmp_path / "out").exists()
    # with hotspots off the module is never imported
    assert analyse(tmp_path, "out2", layers="parallel").regions.keys() == {"layers"}


@pytest.mark.parametrize("options, message", [
    (dict(layers="rings"), "layers must be one of"),
    (dict(layers="concentric", n_layers=1), "from 2 to 10"),
    (dict(layers="concentric", n_layers=11), "from 2 to 10"),
    (dict(layers="concentric", n_layers=2.5), "from 2 to 10"),
    (dict(layers="parallel", direction="propagation"), "direction must be one of"),
    (dict(layers="parallel", direction="manual"), "needs angle_deg"),
    (dict(layers="concentric", edge_exclusion_um=-1), "0 or more"),
])
def test_bad_region_options_are_refused_before_anything_is_written(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        analyse(tmp_path, "out", **options)
    assert not (tmp_path / "out").exists()
