"""The double-click flow with its settings window mocked, including batch mode.

``launcher.run(ui)`` is the whole flow of ``Run.py``; ``FakeUI`` fills in the
settings window as a user who accepts what it proposes would (the window's own
model, ``launcher.read_input`` / ``default_values`` / ``form_answers``), so every
step (and every cancel) is checked without a display.
"""

import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transientkit import analyze_batch, analyze_video, find_recordings
from transientkit import launcher as L
from transientkit import roi as R
from transientkit.roi_window import NEEDS_REFERENCE, RoiEditor, RoiSources
from transientkit.video import NO_PULSES_NO_WINDOW, attention_items
from synthetic import DT, bv_folder, disk, paced_trace, video_from_trace, write_raw


# --- helpers -------------------------------------------------------------------------------

def add_transmission(folder: Path, name: str = "CHT", shape=(24, 28), frames: int | None = None) -> Path:
    """A transmission-like channel: the preparation dark on a bright background."""

    if frames is None:
        frames = int(np.fromfile(folder / "CHV.raw", dtype=np.uint16).size // (24 * 28))
    image = np.full(shape, 3000.0)
    image[disk(shape, (shape[0] // 2, shape[1] // 2), 7)] = 1200.0
    video = np.repeat(image[None], frames, axis=0) + np.random.default_rng(3).normal(0, 5, (frames, *shape))
    return write_raw(folder / f"{name}.raw", np.round(video).astype(np.uint16))


def tree(folder: Path) -> dict:
    """Every file and folder below ``folder`` with its size and modification time."""

    out = {}
    for path in sorted(Path(folder).rglob("*")):
        info = path.stat()
        out[path.relative_to(folder).as_posix()] = (path.is_dir(), info.st_size if path.is_file() else 0,
                                                     info.st_mtime_ns)
    return out


class FakeUI:
    """Answers ``launcher.run``'s settings window; ``cancel`` names the step that is cancelled (``settings``: the
    window's Cancel). ``options`` overrides fields of the window (``launcher.default_values`` keys)."""

    def __init__(self, path, *, cancel=None, results=None, chooser=None, options=None, series=None):
        self.path, self.cancel, self.results, self.chooser = path, cancel, results, chooser
        self.overrides, self.series = dict(options or {}), series
        self.messages, self.opened, self.log = [], [], []
        self.info_seen = self.proposed = self.batch_count = self.state = None

    def settings(self, settings):
        if self.cancel == "settings":
            return None
        state = self.state = L.read_input(self.path, self.series)
        self.info_seen, self.batch_count = state.info, state.batch_count
        self.proposed = (state.proposed, state.why)
        values = L.default_values(state, settings)
        if self.results is not None:
            values["results"] = str(self.results)
        values.update(self.overrides)
        if state.mode == "error":  # the window keeps Run disabled; the flow refuses such a path too
            return {"path": Path(self.path), "results": Path(self.path).parent}
        return L.form_answers(state, values)

    def roi_chooser(self):
        return self.chooser

    def before_analysis(self):
        pass

    def progress(self, message):
        self.log.append(message)

    def info(self, message):
        self.messages.append(("info", message))

    def warning(self, message):
        self.messages.append(("warning", message))

    def error(self, message):
        self.messages.append(("error", message))

    def open_report(self, path):
        self.opened.append(Path(path))


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "settings" / "launcher_settings.json"
    monkeypatch.setenv(L.SETTINGS_ENV, str(path))
    return path


def accept(record):
    def chooser(image, proposal, label, um_per_px, sources=None):
        record.append((label, proposal, sources))
        return proposal
    return chooser


# --- single video ----------------------------------------------------------------------------

def test_single_video_flow_transmission_reference_and_roi_reuse(tmp_path, settings_file):
    folder, pulses, _ = bv_folder(tmp_path / "data" / "acq")
    add_transmission(folder)
    seen = []
    ui = FakeUI(folder, chooser=accept(seen))
    assert L.run(ui) == 0
    # the transmission-like channel is proposed as reference; results go next to the recording
    assert ui.info_seen.transmission_like == {"CHC": False, "CHT": True, "CHV": False}
    assert ui.proposed == (tmp_path / "data", "next to the recording")
    first = next((tmp_path / "data").glob("acq_results_*"))
    assert ui.opened == [first / "report.html"]
    assert (tmp_path / "data" / "rois" / "acq__CHV.json").is_file()
    shown = {label: (proposal, sources) for label, proposal, sources in seen}
    proposal, sources = shown["CHV"]
    assert proposal.type == "object" and sources.reference == "CHT" and "CHT" in sources.channels
    # the calcium camera (another frame size) has no reference image: full frame, said in the final message
    assert shown["CHC"][0].type == "full_frame" and shown["CHC"][1].reference is None
    level, text = ui.messages[-1]
    assert level == "warning" and "CHC: no transmission / reference image" in text and str(first) in text
    assert settings_file.is_file() and L.load_settings()["roles"]["CHT"] == "reference"
    # a rerun reuses the saved ROI
    seen.clear()
    ui = FakeUI(folder, chooser=accept(seen))
    assert L.run(ui) == 0
    second = sorted((tmp_path / "data").glob("acq_results_*"))[-1]
    assert second != first
    import json
    summary = json.loads((second / "summary.json").read_text(encoding="utf-8"))["channels"]["CHV"]
    assert summary["roi"]["obtained"].startswith("reused acq__CHV.json")
    assert {label: p for label, p, _ in seen}["CHV"].hash == proposal.hash


@pytest.mark.parametrize("step", ["settings", "roi"])
def test_cancel_at_each_step_writes_nothing(tmp_path, settings_file, step):
    folder, _, _ = bv_folder(tmp_path / "data" / "acq")
    add_transmission(folder)
    before = tree(tmp_path / "data")
    cancel = None if step == "roi" else step
    chooser = (lambda image, proposal, label, um_per_px, sources=None: None) if step == "roi" else None
    ui = FakeUI(folder, cancel=cancel, chooser=chooser)
    assert L.run(ui) == 0
    assert tree(tmp_path / "data") == before
    assert not [m for m in ui.messages if m[0] != "info"]
    if step == "settings":
        assert not settings_file.exists()


def test_read_only_input_location_is_never_written(tmp_path, settings_file, monkeypatch):
    share = tmp_path / "share"
    folder, _, _ = bv_folder(share / "acq")
    documents = tmp_path / "docs"
    monkeypatch.setattr(L, "documents_folder", lambda: documents)
    # the share behaves as a network drive (as a mapped network letter does)
    real = L._drive_type
    monkeypatch.setattr(L, "_drive_type", lambda path: L._DRIVE_REMOTE if str(path).startswith(str(share.resolve()))
                        else real(path))
    for path in share.rglob("*"):
        if path.is_file():
            os.chmod(path, stat.S_IREAD)
    try:
        before = tree(share)
        assert L.check_results_folder(share / "out", folder)  # refused: same drive as the input
        assert L.check_results_folder(share, folder)
        ui = FakeUI(folder, options={"roi": "full_frame"})
        assert L.run(ui) == 0
        assert ui.proposed[0] == documents / L.RESULTS_FOLDER_NAME and "network" in ui.proposed[1]
        assert tree(share) == before
        out = next((documents / L.RESULTS_FOLDER_NAME).glob("acq_results_*"))
        assert (out / "report.html").is_file()
        assert (documents / L.RESULTS_FOLDER_NAME / "rois" / "acq__CHV.json").is_file()
    finally:
        for path in share.rglob("*"):
            if path.is_file():
                os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def test_refused_results_folder_is_shown_in_the_window_and_never_run(tmp_path, settings_file, monkeypatch):
    folder, _, _ = bv_folder(tmp_path / "data" / "acq")
    monkeypatch.setattr(L, "check_results_folder", lambda chosen, path: "refused" if Path(chosen).name == "bad" else "")
    state = L.read_input(folder)
    values = {**L.default_values(state, {}), "roi": "full_frame", "results": str(tmp_path / "bad")}
    assert L.check_form(state, values) == {"results": "refused"}  # under "Save in"; Run stays disabled
    with pytest.raises(ValueError, match="refused"):
        L.form_answers(state, values)
    # a refused folder that reaches the flow anyway is refused there, before anything is written
    answers = L.form_answers(state, {**values, "results": str(tmp_path / "good")})
    ui = FakeUI(folder)
    ui.settings = lambda settings: {**answers, "results": tmp_path / "bad"}
    assert L.run(ui) == 1 and ui.messages == [("error", "refused")] and not (tmp_path / "bad").exists()
    ui = FakeUI(folder, results=tmp_path / "good", options={"roi": "full_frame"})
    assert L.run(ui) == 0
    assert list((tmp_path / "good").glob("acq_results_*"))


def test_api_refuses_a_read_only_input_folder_without_out_dir(tmp_path, monkeypatch):
    trace, pulses = paced_trace(n_beats=6)
    np.save(tmp_path / "r.npy", video_from_trace(trace, (20, 20))[0])
    monkeypatch.setattr(os, "access", lambda path, mode: False)
    with pytest.raises(PermissionError, match="out_dir"):
        analyze_video(tmp_path / "r.npy", channels={"r": "voltage"}, dt_ms=DT, pulses=pulses, roi="full_frame")


# --- batch -----------------------------------------------------------------------------------

def make_batch(root: Path) -> Path:
    bv_folder(root / "acq1")
    bv_folder(root / "acq2", n_beats=12)
    np.save(root / "broken.npy", np.zeros(5))           # not a video: listed as failed, the batch goes on
    (root / "notes.txt").write_text("not a recording")
    return root


def test_find_recordings(tmp_path):
    root = make_batch(tmp_path / "b")
    # a flat export: two channel files of one recording -> one item
    trace, _ = paced_trace(n_beats=4)
    video, _ = video_from_trace(trace)
    write_raw(root / "rec7_CHV.raw", video)
    write_raw(root / "rec7_CHC.raw", video)
    (root / "acq1_results_20260101-000000").mkdir()
    items = find_recordings(root)
    assert [(i.label, i.status) for i in items] == [
        ("acq1", "pending"), ("acq2", "pending"), ("broken", "pending"), ("rec7", "pending")]
    # one flat export in the folder: read as before (an acquisition folder); two or more: a batch
    assert L.classify(root) == "bv_folder"
    write_raw(root / "rec8_CHV.raw", video)
    assert L.classify(root) == "batch_folder"
    assert [i.label for i in find_recordings(root)][-2:] == ["rec7", "rec8"]


def test_batch_flow_index_and_failure(tmp_path, settings_file):
    root = make_batch(tmp_path / "b")
    ui = FakeUI(root, options={"roi": "full_frame"})
    assert L.run(ui) == 0
    assert ui.batch_count == 3 and ui.proposed[0] == root
    out = next(root.glob("b_batch_*"))
    assert ui.opened == [out / "index.html"]
    table = pd.read_csv(out / "batch.csv", keep_default_na=False)
    status = dict(zip(table.recording, table.status))
    assert status["acq1"] in ("done", "attention") and status["acq2"] in ("done", "attention")
    assert status["broken"] == "failed" and table.set_index("recording").loc["broken", "error"]
    html = (out / "index.html").read_text(encoding="utf-8")
    for name in ("acq1", "acq2"):
        assert f'href="{name}/report.html"' in html and (out / name / "report.html").is_file()
    assert html.count("data:image/png;base64,") >= 2 and "broken" in html and "failed" in html
    assert (root / "rois" / "acq1__CHV.json").is_file()
    level, text = ui.messages[-1]
    assert level == "warning" and "1 failed" in text and "2 of 3" in text


def test_batch_api_review_cancel_skips_and_rerun_reuses(tmp_path):
    root = tmp_path / "b"
    bv_folder(root / "acq1")
    bv_folder(root / "acq2")
    calls = []

    def review(image, proposal, label, um_per_px, sources=None):
        calls.append(label)
        return None if len(calls) == 1 else proposal  # cancel the first ROI of acq1

    result = analyze_batch(root, channels={"CHV": "voltage", "CHC": "calcium"}, roi="full_frame",
                           roi_chooser=review, out_dir=tmp_path / "o1")
    by = {i.label: i for i in result.items}
    assert by["acq1"].status == "skipped" and by["acq1"].error == "ROI window cancelled"
    assert by["acq2"].status in ("done", "attention") and not (tmp_path / "o1" / "acq1").exists()
    again = analyze_batch(root, channels={"CHV": "voltage", "CHC": "calcium"}, out_dir=tmp_path / "o2")
    assert {i.label: i.status for i in again.items}["acq2"] in ("done", "attention")
    s = again.items[1].result.channels["CHV"].summary
    assert s["roi"]["obtained"].startswith("reused")


def test_batch_roles_for_one_channel_files(tmp_path):
    from transientkit.batch import roles_for

    assert roles_for(["a"], {"x": "voltage"}) == {"a": "voltage"}
    assert roles_for(["a"], {"x": "voltage", "y": "calcium"}) == {}
    assert roles_for(["CHV", "CHC"], {"CHV": "voltage", "Z": "calcium"}) == {"CHV": "voltage"}
    trace, pulses = paced_trace(n_beats=8)
    for name in ("one", "two"):
        np.save(tmp_path / f"{name}.npy", video_from_trace(trace, (20, 20))[0])
    result = analyze_batch(tmp_path, channels={"first": "calcium"}, dt_ms=DT, pulses=pulses, roi="full_frame",
                           out_dir=tmp_path / "out")
    assert [i.status for i in result.items] in (["done", "done"], ["done", "attention"], ["attention", "done"],
                                                ["attention", "attention"])
    assert result.items[0].result.channels["one"].kind == "calcium"


# --- study -----------------------------------------------------------------------------------

def test_study_flow(tmp_path, settings_file, monkeypatch):
    from transientkit.study import StudyError

    study = tmp_path / "study"
    study.mkdir()
    (study / "samples.csv").write_text("recording\n")
    calls = []

    def fake(path, progress=print, analyze=None, out_dir=None):
        calls.append((Path(path), out_dir))
        return type("R", (), {"out_dir": out_dir or path / "results_x", "report": tmp_path / "report.html",
                              "warnings": []})()

    monkeypatch.setattr(L, "run_study", fake)
    ui = FakeUI(study)
    assert L.run(ui) == 0
    assert ui.proposed[0] == study and calls == [(study, None)]
    assert ui.opened == [tmp_path / "report.html"] and ui.messages[-1][0] == "info"
    ui = FakeUI(study, results=tmp_path / "elsewhere")
    assert L.run(ui) == 0
    assert calls[-1][1].parent == tmp_path / "elsewhere" and calls[-1][1].name.startswith("study_results_")

    def broken(path, progress=print, analyze=None, out_dir=None):
        raise StudyError("samples.csv: column 'group' is missing")

    monkeypatch.setattr(L, "run_study", broken)
    ui = FakeUI(study)
    assert L.run(ui) == 1 and ui.messages[-1][0] == "error" and "group" in ui.messages[-1][1]


def test_folder_without_recordings_and_unsupported_file(tmp_path, settings_file):
    (tmp_path / "empty").mkdir()
    # the window shows the message under the input and keeps Run disabled
    for path, message in ((tmp_path / "empty", L.FOLDER_MESSAGE), (tmp_path / "missing.raw", L.UNSUPPORTED_MESSAGE)):
        state = L.read_input(path)
        assert state.mode == "error" and state.error == message
        assert L.check_form(state, L.default_values(state, {})) == {"input": message}
    ui = FakeUI(tmp_path / "empty")
    assert L.run(ui) == 1 and ui.messages == [("error", L.FOLDER_MESSAGE)]
    (tmp_path / "x.txt").write_text("x")
    ui = FakeUI(tmp_path / "x.txt")
    assert L.run(ui) == 1 and ui.messages == [("error", L.UNSUPPORTED_MESSAGE)]


# --- dialog texts and the final message ------------------------------------------------------------

def test_texts_are_in_plain_words():
    assert "batch folder" in L.FIRST_SCREEN and "study folder" in L.FIRST_SCREEN
    for text in (NO_PULSES_NO_WINDOW, NEEDS_REFERENCE, L.roles_note({"a": "voltage"}, "auto")):
        assert "window_ms" not in text and ".png" not in text and ".csv" not in text
    assert L.roles_note({"a": "voltage", "b": "reference"}, "auto") == ""
    assert L.roles_note({"a": "voltage"}, "electrodes") == ""
    assert "full frame" in L.roles_note({"a": "voltage"}, "object")
    level, text = L.finished_message([], Path("C:/r"))
    assert level == "info" and text.startswith("Done.")
    level, text = L.finished_message(["Ch0 (voltage): 17 beats detected for 19 stimulus pulses."], Path("C:/r"))
    assert level == "warning" and "17 beats" in text
    # the no-pulses / no-window note reaches the final window too (it was only in the console)
    assert L.final_notes(["x", NO_PULSES_NO_WINDOW]) == [L.NO_PULSES_FINAL_NOTE] and L.final_notes(["x"]) == []
    level, text = L.finished_message([], Path("C:/r"), notes=L.final_notes([NO_PULSES_NO_WINDOW]))
    assert level == "info" and "Note: No stimulus pulses and no analysis window" in text
    assert text.endswith("Results: C:" + chr(92) + "r") or text.endswith("Results: C:/r")


def test_attention_items(tmp_path):
    trace, pulses = paced_trace(n_beats=10)
    np.save(tmp_path / "r.npy", video_from_trace(trace, (20, 20))[0])
    good = analyze_video(tmp_path / "r.npy", channels={"r": "calcium"}, dt_ms=DT, pulses=pulses, roi="full_frame",
                         out_dir=tmp_path / "o1")
    items = attention_items(good)
    # the full frame was asked for, not forced by a missing reference; pulses and beats match
    assert items == []
    fewer = analyze_video(tmp_path / "r.npy", channels={"r": "calcium"}, dt_ms=DT, pulses=np.r_[pulses, pulses[-1] + 500],
                          roi="full_frame", out_dir=tmp_path / "o2")
    assert any("beats detected for 11 stimulus pulses" in i for i in attention_items(fewer))
    # a fresh folder: the full-frame ROI saved beside r.npy by the runs above would be reused
    (tmp_path / "fresh").mkdir()
    np.save(tmp_path / "fresh" / "r.npy", np.load(tmp_path / "r.npy"))
    flat = analyze_video(tmp_path / "fresh" / "r.npy", channels={"r": "calcium"}, dt_ms=DT, pulses=None,
                         out_dir=tmp_path / "other" / "o3", window_ms=(0.0, 400.0))
    texts = attention_items(flat)
    assert any("only" in t and "beat" in t for t in texts) and any("full frame" in t for t in texts)
    assert not any("window_ms" in t or ".png" in t for t in texts)


# --- channel roles and the ROI window --------------------------------------------------------------

def test_transmission_guess_and_default_roles():
    shape = (40, 48)
    fluorescence = np.full(shape, 10.0)
    fluorescence[disk(shape, (20, 24), 10)] = 200.0
    transmission = np.full(shape, 220.0)
    transmission[disk(shape, (20, 24), 10)] = 60.0
    assert not L.looks_like_transmission(fluorescence) and L.looks_like_transmission(transmission)
    assert not L.looks_like_transmission(np.zeros(shape))
    looks = {"Ch0": False, "Ch1": False, "Ch2": True}
    assert L.default_roles(["Ch0", "Ch1", "Ch2"], {}, looks) == {"Ch0": "voltage", "Ch1": "calcium", "Ch2": "reference"}
    # a remembered "ignore" for a transmission-like channel becomes "reference"; other remembered roles stay
    remembered = {"roles": {"Ch0": "calcium", "Ch2": "ignore"}}
    assert L.default_roles(["Ch0", "Ch1", "Ch2"], remembered, looks)["Ch2"] == "reference"
    assert L.default_roles(["Ch0", "Ch1", "Ch2"], remembered, looks)["Ch0"] == "calcium"
    # the first two channels are never taken from voltage/calcium by the image guess
    assert L.default_roles(["A", "B"], {}, {"A": True, "B": True}) == {"A": "voltage", "B": "calcium"}


def _sources(shape, reference=None):
    transmission = np.full(shape, 3000.0)
    transmission[disk(shape, (shape[0] // 2, shape[1] // 2), 8)] = 1000.0
    images = {"CHV": np.full(shape, 5.0), "CHT": transmission}
    return RoiSources(channels=["CHV", "CHT"], reference=reference,
                      object_for=lambda name: R.object_roi(images[name], None, reference_channel=name,
                                                           object_is="dark"),
                      image_of=lambda name: images[name])


def test_roi_window_automatic_needs_and_picks_a_reference():
    shape = (30, 34)
    editor = RoiEditor(np.zeros(shape), R.full_frame(shape), sources=_sources(shape))
    assert "No reference channel" in editor.message and NEEDS_REFERENCE in editor.message
    assert editor.key("a") and editor.message == NEEDS_REFERENCE and editor.candidate.type == "full_frame"
    editor.key("c")  # first channel
    editor.key("c")  # the transmission channel
    assert editor.reference == "CHT" and editor.candidate.type == "object"
    assert editor.candidate.method == "transmission_otsu" and "Reference: CHT" in editor.message
    assert "reference CHT" in editor.title()
    editor.key("p")
    editor.key("a")  # back to the object mask of the chosen reference
    assert editor.mode == "view" and editor.candidate.type == "object"
    editor.key("enter")
    assert editor.finished and editor.result.params["reference_channel"] == "CHT"


def test_roi_window_automatic_follows_the_mode():
    shape = (30, 34)
    # without sources (older callers): A in object mode gives back the proposal or says what is missing
    editor = RoiEditor(np.zeros(shape), R.full_frame(shape))
    editor.key("a")
    assert editor.message == NEEDS_REFERENCE and editor.candidate.type == "full_frame"
    # A while marking electrodes asks for the electrode proposal
    editor.key("e")
    editor.key("a")
    assert editor.mode == "electrodes"
    assert "electrode" in editor.message.lower()
    # an object proposal is given back as it is
    obj = _sources(shape, "CHT").object_for("CHT")
    editor = RoiEditor(np.zeros(shape), obj, sources=_sources(shape, "CHT"))
    editor.key("f")
    editor.key("a")
    assert editor.candidate is obj


def test_reference_picked_in_the_roi_window_is_saved_and_reused(tmp_path):
    folder, _, _ = bv_folder(tmp_path / "data" / "acq")
    add_transmission(folder)
    picked = []

    def chooser(image, proposal, label, um_per_px, sources=None):
        # CHT is not set as reference: the proposal is the full frame; the user picks CHT in the window
        assert proposal.type == "full_frame" and sources.reference is None
        editor = RoiEditor(image, proposal, sources=sources)
        while editor.reference != "CHT":
            editor.key("c")
        editor.key("enter")
        picked.append(editor.result)
        return editor.result

    roles = {"CHV": "voltage", "CHT": "ignore"}
    first = analyze_video(folder, channels=roles, roi_chooser=chooser, out_dir=tmp_path / "data" / "o1")
    s = first.channels["CHV"].summary
    assert s["roi"]["params"]["reference_channel"] == "CHT" and "reference CHT" in s["roi"]["obtained"]
    assert s["roi"]["params"]["object_is"] == "dark"
    again = analyze_video(folder, channels=roles, out_dir=tmp_path / "data" / "o2")
    s2 = again.channels["CHV"].summary
    assert s2["roi"]["obtained"].startswith("reused") and s2["roi"]["geometry_hash"] == picked[0].hash


def test_no_pulses_note_in_the_final_window(tmp_path, settings_file):
    folder, _, _ = bv_folder(tmp_path / "data" / "acq")
    add_transmission(folder)
    ui = FakeUI(folder, chooser=accept([]), options={"pulses": "none"})
    assert L.run(ui) == 0
    level, text = ui.messages[-1]
    assert "Note: " + L.NO_PULSES_FINAL_NOTE in text
    assert any(NO_PULSES_NO_WINDOW in line for line in ui.log)
