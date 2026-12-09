"""The HTML pages: study index, statistics and series pages, the video page: valid links, self-contained, JSON."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest

from transientkit import analyze_study, analyze_video
from transientkit.page_style import embed_json, sortable_table
from transientkit.study.series import SERIES_DIR, series_folder
from study_example import make_study
from synthetic import bv_folder

HREF = re.compile(r'(?:href|src)="([^"]*)"')
DATA = re.compile(r'<script type="application/json" id="embedded-data">(.*?)</script>', re.S)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    folder = make_study(tmp_path_factory.mktemp("pages") / "example")
    return folder, analyze_study(folder, stage_folders=True)


def links(page: Path) -> list[str]:
    return HREF.findall(page.read_text(encoding="utf-8"))


def assert_self_contained(text: str) -> None:
    assert "http://" not in text and "https://" not in text
    assert "<link" not in text and not re.search(r"<script[^>]*\bsrc=", text)
    assert "default-src 'none'" in text


def assert_links_resolve(page: Path) -> None:
    for href in links(page):
        if href.startswith(("data:image/png;base64,", "#")):
            continue
        assert not re.match(r"^[a-z]+:", href), href  # relative links only
        target = (page.parent / unquote(href.split("#")[0])).resolve()
        assert target.exists(), (page.name, href)


def embedded(page: Path) -> dict:
    match = DATA.search(page.read_text(encoding="utf-8"))
    assert match, page
    return json.loads(match.group(1))


def series_pages(result) -> list[Path]:
    return sorted((result.out_dir / SERIES_DIR).glob("*/report.html"))


def test_one_folder_per_series_and_index_links(study):
    folder, result = study
    samples = pd.read_csv(folder / "samples.csv")
    pages = series_pages(result)
    assert len(pages) == samples.recording.nunique() == result.counts["series"]
    assert {p.parent.name for p in pages} == {series_folder(r) for r in samples.recording.unique()}
    index = result.report.read_text(encoding="utf-8")
    for recording in samples.recording.unique():
        assert f'href="{SERIES_DIR}/{series_folder(recording)}/report.html"' in index
    assert index.count('<img src="data:image/png;base64,') == samples.recording.nunique()  # trace thumbnails
    assert_links_resolve(result.report)
    assert_self_contained(index)
    statistics = result.out_dir / "statistics" / "statistics.html"
    assert_links_resolve(statistics)
    assert_self_contained(statistics.read_text(encoding="utf-8"))


def test_every_series_page_is_self_contained_with_valid_links_and_json(study):
    folder, result = study
    beats = pd.read_csv(result.out_dir / "02_measurements" / "beats.csv")
    for page in series_pages(result):
        text = page.read_text(encoding="utf-8")
        assert_self_contained(text)
        assert_links_resolve(page)
        assert 'href="../../index.html"' in text and 'href="beats.csv"' in text
        data = embedded(page)
        recording = data["id"]
        assert page.parent.name == series_folder(recording)
        table = pd.read_csv(page.parent / "beats.csv")
        for channel in data["channels"]:
            assert len(channel["sig"]) * channel["step"] >= channel["n"] and channel["dt"] > 0
            n = len(beats[beats.recording_id.eq(recording) & beats.channel.eq(channel["key"])])
            assert len(channel["beats"]) == n == int(table.channel.eq(channel["key"]).sum())
        order = [text.index(marker) for marker in ('id="fig-traces"', 'id="fig-b2b"', 'id="cycle-box"',
                                                   "What was done", "Notes and warnings")]
        assert order == sorted(order) and "data-pick" not in text


def test_series_beats_are_the_measured_values(study):
    """beats.csv of a series holds the measured value of every beat x metric, and the inclusion flag of QC."""

    _, result = study
    metrics = pd.read_csv(result.out_dir / "02_measurements" / "beat_metrics.csv")
    qc = pd.read_csv(result.out_dir / "03_qc" / "beat_metrics.csv")
    checked = 0
    for page in series_pages(result)[:6]:
        recording = embedded(page)["id"]
        table = pd.read_csv(page.parent / "beats.csv")
        for row in metrics[metrics.recording_id.eq(recording)].itertuples():
            beat = table[table.channel.eq(row.channel) & table.beat.eq(row.beat_index)].iloc[0]
            value = beat[row.metric_name]
            assert (pd.isna(value) and pd.isna(row.metric_value)) or value == row.metric_value
            checked += 1
        primary = qc[qc.recording_id.eq(recording) & qc.metric_name.isin(["APD75", "CTD75"])]
        for row in primary.itertuples():
            beat = table[table.channel.eq(row.channel) & table.beat.eq(row.beat_index)].iloc[0]
            assert bool(beat.included_in_statistics) == bool(row.included_for_confirmatory)
    assert checked > 1000


def test_missing_channel_and_user_traces_are_said(study):
    folder, result = study
    page = result.out_dir / SERIES_DIR / series_folder("mutant_dish1_drug_2Hz") / "report.html"
    text = page.read_text(encoding="utf-8")
    assert "<b>Ca.</b>" in text and "no trace (no file)" in text
    assert [c["key"] for c in embedded(page)["channels"]] == ["V"]
    summary = pd.read_csv(page.parent / "summary.csv")
    assert summary.channel.tolist() == ["V", "Ca"] and summary.study_status.tolist()[1] == "not measured"
    assert "trace supplied by the user" in text and "data:image/png" not in text  # no image: no ROI


def test_single_video_report_is_the_recording_page(tmp_path):
    folder, pulses, _ = bv_folder(tmp_path / "data" / "acq")
    result = analyze_video(folder, channels={"CHV": "voltage", "CHC": "calcium"}, roi="full_frame",
                           out_dir=tmp_path / "data" / "out")
    text = result.report.read_text(encoding="utf-8")
    assert_self_contained(text)
    assert_links_resolve(result.report)
    assert "data:image/png;base64," in text  # the ROI over the reference image
    data = embedded(result.report)
    assert [c["key"] for c in data["channels"]] == ["CHV", "CHC"]
    for channel in data["channels"]:
        assert len(channel["beats"]) == len(pulses) and channel["pulses"] is not None
        assert all(b["ok"] for b in channel["beats"])  # every beat measured
    # both channels at once, no channel switch: one header row and one trace panel per channel, cycles shared
    assert "data-pick" not in text and text.count('class="ind chn"') == 2
    assert [b["c"] for b in data["channels"][0]["beats"]] == [b["c"] for b in data["channels"][1]["beats"]]
    assert text.count('<tr data-cyc="') == 2 * len(pulses) and 'href="beats.csv"' in text  # one panel per channel
    order = [text.index(marker) for marker in ('id="fig-traces"', 'id="fig-b2b"', 'id="cycle-box"', "What was done",
                                               "Notes and warnings")]
    assert order == sorted(order)
    for c in ("CHV", "CHC"):
        prefix = "APD" if c == "CHV" else "CTD"
        assert f'data-series="{c}:{prefix}75" data-unit="ms" checked>' in text
        for column in ("tau", "inverse_tau", "max_rate_of_rise_raw", "amplitude", "RT50", "DI", "interval_ms"):
            assert f'data-series="{c}:{column}"' in text
    # every metric group in the beat table, and every metric of beats.csv shown is a number of beats.csv
    for title in ("Timing", "Durations", "Relaxation", "Rates", "Amplitude", "Tau (ms)", "1/tau (1/s)",
                  "Max rate of rise (counts/s)", "Raw amplitude (counts)"):
        assert f">{title}<" in text
    # table colours: channel headers tinted by kind, metric group bands, zebra rows in the shared style
    assert 'class="cph ch-voltage"' in text and 'class="cph ch-calcium"' in text
    assert text.index('class="cph ch-voltage"') < text.index('class="cph ch-calcium"')  # channel order
    assert all(f"mg-{g}" in text for g in ("tim", "dur", "rel", "rate", "amp"))
    assert "tbody tr:nth-child(even) td" in text and "table tr.out td" in text
    # cycle and time frozen on the left, the beat status as a marker per channel in the cycle cell
    assert 'table class="cyc" aria-label="Beats of CHV by cycle" data-frozen="2"' in text
    assert text.count('class="bm ok"') == 2 * len(pulses) and "function freeze()" in text
    beats = pd.read_csv(result.out_dir / "beats.csv")
    v = data["channels"][0]
    first = beats[beats.channel.eq("CHV")].iloc[0]
    for column, *_ in v["series"]:
        expected = first.get(column)
        got = v["beats"][0]["m"][column]
        assert (got is None and pd.isna(expected)) or got == pytest.approx(float(expected), rel=1e-12), column


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_scripts_parse(study, tmp_path):
    """A syntax error would leave every figure blank: check the inline script of each kind of page."""

    _, result = study
    folder, _, _ = bv_folder(tmp_path / "video" / "acq")
    video = analyze_video(folder, channels={"CHV": "voltage", "CHC": "calcium"}, roi="full_frame",
                          out_dir=tmp_path / "video" / "out")
    for page in (result.report, series_pages(result)[0], video.report):
        scripts = re.findall(r"<script>\n(.*?)</script>", page.read_text(encoding="utf-8"), re.S)
        assert len(scripts) == 1
        path = tmp_path / f"{page.stem}.js"
        path.write_text(scripts[0], encoding="utf-8")
        check = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        assert check.returncode == 0, check.stderr


def test_embed_json_cannot_close_the_script_and_drops_nan():
    text = embed_json({"a": "</script><!--", "b": float("nan"), "c": np.float32(1.5), "d": np.arange(2)})
    assert "</" not in text and "<!--" not in text
    assert json.loads(text) == {"a": "</script><!--", "b": None, "c": 1.5, "d": [0, 1]}


def test_sortable_table_escapes_and_sort_values():
    html = sortable_table([("a", "A<"), ("b", "B")], [[("<b>x</b>", "x&y"), ("1.0", 1.0)]], "t", numeric=["b"])
    assert "A&lt;" in html and 'data-v="x&amp;y"' in html and 'data-v="1.0"' in html
    assert sortable_table([("a", "A")], [], "t") == '<p class="nodata">None.</p>'
