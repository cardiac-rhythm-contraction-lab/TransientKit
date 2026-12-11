"""The settings window: its model in ``launcher`` (no display) and the Tk window built hidden (skipped without a
display)."""

import json
from pathlib import Path

import numpy as np
import pytest

from transientkit import launcher as L
from synthetic import bv_folder
from test_launcher_flow import FakeUI, add_transmission, make_batch


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "settings" / "launcher_settings.json"
    monkeypatch.setenv(L.SETTINGS_ENV, str(path))
    return path


# --- the model (no display) -------------------------------------------------------------------

def test_defaults_and_states(tmp_path):
    nothing = L.read_input(None)
    assert nothing.mode == "nothing" and L.check_form(nothing, L.default_values(nothing, {})) == {
        "input": L.NOTHING_CHOSEN}
    folder, _, _ = bv_folder(tmp_path / "acq")
    state = L.read_input(folder)
    assert state.mode == "single" and state.proposed == tmp_path and state.why == "next to the recording"
    values = L.default_values(state, {})
    assert values["layers"] == "off" and values["n_layers"] == "5" and values["direction"] == "long_axis"
    assert values["hotspots"] is False and values["pulses"] == "auto" and values["roi"] == "auto"
    assert values["start"] == values["end"] == "" and values["results"] == str(tmp_path)
    assert L.check_form(state, values) == {}
    answers = L.form_answers(state, values)
    assert answers["regions"] == {} and answers["window_ms"] is None and answers["results"] == tmp_path
    assert "1 channel" not in state.found() and "One acquisition folder: 2 channels" in state.found()
    head, tail = L.run_summary(state, values)
    assert head.startswith("1 recording \u2192 ") and head.endswith("acq_results_<date and time>")
    assert tail.startswith("Main analysis.") and "ROI window" in tail
    # remembered answers come back
    remembered = {"roi": "full_frame", "binning": 2,
                  "regions": {"layers": "parallel", "n_layers": 7, "direction": "manual", "angle_deg": 30.0,
                              "hotspots": True}}
    values = L.default_values(state, remembered)
    assert (values["roi"], values["binning"], values["layers"], values["n_layers"], values["angle"]) == (
        "full_frame", True, "parallel", "7", "30")


def test_region_fields(tmp_path):
    folder, _, _ = bv_folder(tmp_path / "acq")
    state = L.read_input(folder)
    base = L.default_values(state, {})
    rings = {**base, "layers": "concentric", "n_layers": "4", "hotspots": True}
    assert L.region_arguments(state, rings) == {"layers": "concentric", "n_layers": 4, "hotspots": True}
    assert L.regions_title(state, rings) == "optional \u00b7 now: 4 rings, hotspots"
    assert "Main analysis + 4 rings + hotspots." in L.run_summary(state, rings)[1]
    bands = {**base, "layers": "parallel", "n_layers": "3", "direction": "manual", "angle": "30"}
    assert L.region_arguments(state, bands) == {"layers": "parallel", "n_layers": 3, "direction": "manual",
                                                "angle_deg": 30.0}
    assert L.region_arguments(state, {**bands, "direction": "long_axis"}) == {
        "layers": "parallel", "n_layers": 3, "direction": "long_axis"}
    assert L.check_form(state, {**bands, "n_layers": "11"}) == {"n_layers": "Number of layers: a whole number "
                                                                             "from 2 to 10."}
    assert "angle" in L.check_form(state, {**bands, "angle": ""})
    assert "angle" in L.check_form(state, {**bands, "angle": "thirty"})
    assert L.check_form(state, {**bands, "direction": "long_axis", "angle": "thirty"}) == {}
    assert L.check_form(state, {**base, "n_layers": "99"}) == {}  # not used while the layers are off
    # hotspots need a voltage channel
    calcium_only = {**base, "roles": {"CHV": "ignore", "CHC": "calcium"}, "hotspots": True}
    assert not L.hotspots_allowed(calcium_only) and L.region_arguments(state, calcium_only) == {}
    # batch: the same region options (R3); no .lif file here, so no reference selector
    batch = L.read_input(make_batch(tmp_path / "b"))
    assert batch.mode == "batch" and batch.batch_count == 3 and batch.why == "inside the chosen folder"
    assert L.regions_allowed(batch) and L.reference_rows(batch) == []
    assert L.region_arguments(batch, {**L.default_values(batch, {}), "layers": "concentric", "n_layers": "4"}) == {
        "layers": "concentric", "n_layers": 4}
    assert "review_roi" in L.form_answers(batch, L.default_values(batch, {}))


def test_problems_by_field(tmp_path):
    np.save(tmp_path / "v.npy", np.zeros((8, 4, 4)))
    state = L.read_input(tmp_path / "v.npy")
    values = L.default_values(state, {})
    assert state.info.needs_dt and values["pulses"] == "none"
    problems = L.check_form(state, {**values, "pulses": "csv", "start": "50", "end": "10"})
    assert set(problems) == {"dt", "pulses", "window"}
    assert L.check_form(state, {**values, "dt": "2", "roles": {"v": "reference"}}) == {
        "roles": "Choose at least one channel as voltage or calcium."}
    assert L.form_answers(state, {**values, "dt": "2,5", "start": "0", "end": "100"})["dt_ms"] == 2.5
    assert L.short_path(Path("C:/a") / ("x" * 80)).startswith("C:")


def test_regions_through_the_flow_and_remembered(tmp_path, settings_file):
    folder, _, _ = bv_folder(tmp_path / "data" / "acq")
    add_transmission(folder)
    ui = FakeUI(folder, options={"layers": "parallel", "n_layers": "3", "direction": "manual", "angle": "90"})
    assert L.run(ui) == 0
    out = next((tmp_path / "data").glob("acq_results_*"))
    meta = json.loads((out / "layers" / "regions.json").read_text(encoding="utf-8"))
    assert (meta["geometry"], meta["n_layers"], meta["direction"], meta["angle_deg"]) == ("parallel", 3, "manual", 90)
    assert ">Layers<" in (out / "report.html").read_text(encoding="utf-8")
    assert L.load_settings()["regions"] == {"layers": "parallel", "n_layers": 3, "direction": "manual",
                                            "angle_deg": 90.0, "hotspots": False}
    # the next window opens with them
    assert L.default_values(L.read_input(folder), L.load_settings())["layers"] == "parallel"


# --- the window (needs a display) ------------------------------------------------------------------

@pytest.fixture
def root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"no display ({error})")
    root.withdraw()
    from transientkit import ui_style

    ui_style.apply(root)
    yield root
    root.destroy()


def window(root, settings=None):
    from transientkit.settings_window import SettingsWindow

    return SettingsWindow(root, dict(settings or {}), read_async=False, hidden=True)


def shown(widget) -> bool:
    return bool(widget.grid_info())


def test_window_defaults_and_run_enabled_only_when_valid(root, tmp_path):
    w = window(root)
    assert w.run_button.instate(["disabled"]) and w.found_var.get() == L.NOTHING_CHOSEN
    assert w.layers_var.get() == "off" and w.n_var.get() == "5" and not w.hotspots_var.get()
    assert w.direction_var.get() == "long_axis" and w.roi_var.get() == L.ROI_CHOICES["auto"]
    assert not shown(w.regions_inner)  # the regions section starts closed
    assert w.dt_entry.instate(["disabled"]) and w.results_var.get() == ""
    folder, _, _ = bv_folder(tmp_path / "acq")
    w.load(folder)
    assert w.run_button.instate(["!disabled"]) and w.results_var.get() == str(tmp_path)
    assert set(w.role_vars) == {"CHV", "CHC"} and w.pulse_var.get() == "auto"
    assert "next to the recording" in w.why.cget("text")
    w.end_var.set("10")
    w.start_var.set("50")
    assert w.run_button.instate(["disabled"]) and shown(w.window_error)
    w.start_var.set("")
    assert w.run_button.instate(["!disabled"]) and not shown(w.window_error)
    # regions: Direction only with parallel bands; the angle box only with a fixed angle
    w.toggle_regions()
    assert shown(w.regions_inner) and not shown(w.direction_row) and w.n_spin.instate(["disabled"])
    w.layers_var.set("parallel")
    assert shown(w.direction_row) and w.n_spin.instate(["!disabled"]) and w.angle_entry.instate(["disabled"])
    w.direction_var.set("manual")
    w.angle_var.set("x")
    assert w.angle_entry.instate(["!disabled"]) and w.run_button.instate(["disabled"])
    w.angle_var.set("45")
    w.hotspots_var.set(True)
    assert w.regions_title.cget("text") == "optional \u00b7 now: 5 parallel bands, hotspots"
    assert w.win.bind("<Return>") and w.win.bind("<Escape>")
    w._enter()  # Enter = Run
    assert w.answers["regions"] == {"layers": "parallel", "n_layers": 5, "direction": "manual", "angle_deg": 45.0,
                                    "hotspots": True}


def test_window_states(root, tmp_path):
    (tmp_path / "empty").mkdir()
    w = window(root)
    w.load(tmp_path / "empty")
    assert w.run_button.instate(["disabled"]) and shown(w.input_error)
    assert L.FOLDER_MESSAGE in w.input_error.cget("text")
    w.load(make_batch(tmp_path / "b"))
    assert w.state.mode == "batch" and shown(w.review_row) and shown(w.regions_batch_note)
    assert w.run_button.instate(["!disabled"]) and "3 recordings" in w.summary_var.get()
    study = tmp_path / "study"
    study.mkdir()
    (study / "samples.csv").write_text("recording\n")
    w.load(study)
    assert w.state.mode == "study" and shown(w.study_note)
    assert not shown(w.sections["channels"]) and not shown(w.sections["regions"])
    assert w.run_button.instate(["!disabled"])
    w.cancel()  # Esc = Cancel
    assert w.answers is None


def lif_state(tmp_path, references_csv=None):
    """A batch state with one .lif file of three video series (S1-S3) and a non-video S0, beside real recordings."""

    from transientkit.batch import BatchItem

    folder = make_batch(tmp_path / "b")
    if references_csv:
        (folder / "references.csv").write_text(references_csv, encoding="utf-8")
    state = L.read_input(folder)
    lif = folder / "prep.lif"
    state.items = state.items + [BatchItem("prep_S0", lif, series="S0", status="skipped", error="not a video")] + [
        BatchItem(f"prep_{s}", lif, series=s) for s in ("S1", "S2", "S3")]
    return state


def test_reference_rows_and_arguments(tmp_path):
    state = lif_state(tmp_path)
    assert L.reference_rows(state) == [("prep.lif", ["S1", "S2", "S3"], "S1")]
    values = {**L.default_values(state, {}), "hotspots": True}
    assert L.region_arguments(state, {**values, "references": {"prep.lif": "S1"}}) == {"hotspots": True}
    assert L.region_arguments(state, {**values, "references": {"prep.lif": "S3"}}) == {
        "hotspots": True, "references": {"prep.lif": "S3"}}
    assert L.region_arguments(state, {**values, "hotspots": False, "references": {"prep.lif": "S3"}}) == {}
    # references.csv gives the first choice; the window only passes a change
    state = lif_state(tmp_path / "csv", "file,reference_series\nprep,S2\n")
    assert L.reference_rows(state) == [("prep.lif", ["S1", "S2", "S3"], "S2")]
    assert L.region_arguments(state, {**values, "references": {"prep.lif": "S2"}}) == {"hotspots": True}


def test_window_reference_selector(root, tmp_path):
    w = window(root)
    state = lif_state(tmp_path)
    w._loaded(w._job, state)
    w.toggle_regions()
    assert set(w.reference_vars) == {"prep.lif"} and w.reference_vars["prep.lif"].get() == "S1"
    assert not shown(w.reference_row)  # only with hotspots on
    w.hotspots_var.set(True)
    assert shown(w.reference_row) and shown(w.regions_batch_note)
    w.reference_vars["prep.lif"].set("S2")
    w.run()
    assert w.answers["regions"] == {"hotspots": True, "references": {"prep.lif": "S2"}}
