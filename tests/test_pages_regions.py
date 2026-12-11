"""The Layers and Hotspots tabs of the video page, from the fixture that follows ``dev/regions_contract.md``."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import regions_fixture as F
from test_pages import assert_links_resolve, assert_self_contained, embedded


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The fixture recording analysed twice: with the fixture's region folders, and without."""

    root = tmp_path_factory.mktemp("regions")
    folder, _, _ = F.recording(root / "acq")
    with_regions = F.analyse(folder, root / "with", regions=F.FIXTURE)
    without = F.analyse(folder, root / "without")
    return with_regions, without


def test_fixture_follows_the_contract(runs):
    _, plain = runs
    main_beats = pd.read_csv(plain.out_dir / "beats.csv")
    main_summary = pd.read_csv(plain.out_dir / "summary.csv")
    frame = tuple(np.load(F.FIXTURE / "layers" / "labels.npy").shape)
    for analysis, regions in (("layers", [f"L{k}" for k in range(1, F.N_LAYERS + 1)]), ("hotspots", ["H1", "H2"])):
        folder = F.FIXTURE / analysis
        assert {p.name for p in folder.iterdir()} == {f"{analysis}.png", "traces.png", "labels.npy", "trace.csv",
                                                      "beats.csv", "summary.csv", "regions.json"}
        beats = pd.read_csv(folder / "beats.csv")
        summary = pd.read_csv(folder / "summary.csv")
        assert list(beats.columns) == ["region", *main_beats.columns, "F0", "dF_F0_pct"]
        assert list(summary.columns) == ["region", "area_um2", "n_px", *main_summary.columns, "dF_F0_pct_median",
                                         "dF_F0_pct_n"]
        assert list(dict.fromkeys(beats.region)) == ["whole", *regions]
        assert list(dict.fromkeys(summary.region)) == ["whole", *regions]
        # whole = the main rows; every region measured on the beats of the whole ROI (same cycles)
        whole = beats[beats.region.eq("whole")].drop(columns=["region", "F0", "dF_F0_pct"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(whole, main_beats, check_dtype=False)
        for region in regions:
            part = beats[beats.region.eq(region)]
            assert part.groupby("channel").cycle.apply(list).to_dict() == \
                main_beats.groupby("channel").cycle.apply(list).to_dict()
        labels = np.load(folder / "labels.npy")
        assert labels.dtype == np.int16 and labels.shape == frame
        assert sorted(set(np.unique(labels)) - {0}) == list(range(1, len(regions) + 1))
        trace = pd.read_csv(folder / "trace.csv")
        assert list(trace.columns) == ["frame", "time_ms", *[f"{c}__{r}" for r in regions for c in F.CHANNELS]]
        info = json.loads((folder / "regions.json").read_text(encoding="utf-8"))
        assert info["analysis"] == analysis and [r["label"] for r in info["regions"]] == regions
        for entry in info["regions"]:
            assert entry["n_px"] == int((labels == int(entry["label"][1:])).sum())


def test_region_tabs_follow_the_recording_tab(runs):
    result, _ = runs
    text = result.report.read_text(encoding="utf-8")
    assert_self_contained(text)
    assert_links_resolve(result.report)
    tabs = re.findall(r'role="tab" id="t-(\w+)"', text)
    assert tabs == ["rec", "ana", "lay", "hot"]
    assert text.count('<img class="fig" src="data:image/png;base64,') == 3  # ROI, layers.png, hotspots.png
    data = embedded(result.report)
    assert [g["key"] for g in data["regions"]] == ["lay", "hot"]
    lay, hot = data["regions"]
    assert lay["names"] == ["whole", "L1", "L2", "L3", "L4", "L5"] and hot["names"] == ["whole", "H1", "H2"]
    labels = np.load(F.FIXTURE / "layers" / "labels.npy")
    decoded = np.repeat(lay["rle"][0::2], lay["rle"][1::2]).reshape(lay["shape"])
    assert np.array_equal(decoded, labels) and lay["codes"]["L3"] == 3
    # the region selector above one table per region, each the table of the Recording tab
    n_cycles = len(pd.read_csv(result.out_dir / "beats.csv").cycle.unique())
    for g in (lay, hot):
        for name in g["names"]:
            assert f'data-rsel="{g["key"]}:{name}"' in text
            block = re.search(rf'<div data-rreg="{g["key"]}:{name}"( hidden)?>(.*?)</table></div></section></div></div>',
                              text, re.S)
            assert block and bool(block.group(1)) == (name != "whole")
            assert block.group(2).count('<tr data-rcyc="') == 2 * n_cycles  # Ch0 | Ch1 halves, one row per cycle
            assert 'data-frozen="2"' in block.group(2) and 'class="cph ch-voltage"' in block.group(2)
            assert ">F0 (counts)<" in block.group(2) and ">dF/F0 (%)<" in block.group(2)
    assert 'id="cycle-box"' in text and text.count('<tr data-cyc="') == 2 * n_cycles  # main table untouched
    # embedded values are the values of the region beats.csv
    beats = pd.read_csv(result.out_dir / "layers" / "beats.csv")
    row = beats[beats.region.eq("L2") & beats.channel.eq("CHV")].iloc[3]
    got = lay["beats"]["L2"]["CHV"][3]
    assert got["c"] == row.cycle and got["m"]["APD75"] == pytest.approx(row.APD75)
    assert got["m"]["dF_F0_pct"] == pytest.approx(row.dF_F0_pct)
    assert len(lay["traces"]["CHC"]["L5"]) == len(pd.read_csv(result.out_dir / "layers" / "trace.csv"))
    # chart controls of their own (the Recording tab's controls keep data-series)
    assert 'data-rs-lay="CHV:APD75" data-unit="ms" checked>' in text and 'data-rs-hot="CHC:dF_F0_pct"' in text
    # summary: one row per region and channel, a click selects the region
    assert text.count('data-rsel="lay:') == 6 + 6 * 2 and 'href="layers/summary.csv"' in text


def test_no_region_folder_no_change(runs, monkeypatch):
    """The page with ``regions_dir`` pointing at a results folder without region folders is the page of 0.1.0."""

    from transientkit import video_page

    _, plain = runs
    calls = []
    original = video_page.render

    def render(*args, **kwargs):
        kwargs = {**{k: v for k, v in kwargs.items() if k != "regions_dir"}, "created": "2026-12-10 12:00"}
        calls.append((original(*args, **kwargs), original(*args, regions_dir=plain.out_dir, **kwargs)))
        return calls[-1][0]

    monkeypatch.setattr(video_page, "render", render)
    folder, _, _ = F.recording(plain.out_dir.parent / "acq2")
    F.analyse(folder, plain.out_dir.parent / "again")
    assert calls and calls[0][0] == calls[0][1]
    assert "data-rsel" not in calls[0][0] and "regions" not in embedded_text(calls[0][0])


def embedded_text(text: str) -> dict:
    match = re.search(r'<script type="application/json" id="embedded-data">(.*?)</script>', text, re.S)
    return json.loads(match.group(1))


def test_one_region_folder_one_tab(tmp_path):
    folder, _, _ = F.recording(tmp_path / "acq")
    only = tmp_path / "only_layers"
    shutil.copytree(F.FIXTURE / "layers", only / "layers")
    result = F.analyse(folder, tmp_path / "out", regions=only)
    text = result.report.read_text(encoding="utf-8")
    assert re.findall(r'role="tab" id="t-(\w+)"', text) == ["rec", "ana", "lay"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_region_page_script_parses(runs, tmp_path):
    result, _ = runs
    scripts = re.findall(r"<script>\n(.*?)</script>", result.report.read_text(encoding="utf-8"), re.S)
    assert len(scripts) == 1
    path = tmp_path / "regions.js"
    path.write_text(scripts[0], encoding="utf-8")
    check = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
