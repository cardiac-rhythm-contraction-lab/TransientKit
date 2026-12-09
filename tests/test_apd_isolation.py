from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transientkit.analysis import apd_table, raw_event_amplitudes  # noqa: E402
def _close_events_signal(polarity: float) -> np.ndarray:
    """Two close beats where the second is taller and starts rising before
    the first has fully repolarised - the scenario that used to make
    ``apd_table``/``raw_event_amplitudes`` attribute event 1's peak (and
    therefore its APD/amplitude) to event 2's rising edge.
    """
    n = 700
    signal = np.zeros(n)
    # Event 1 (own beat): quick upstroke, short plateau at amplitude 1.0,
    # partial decay down to 0.2 - genuinely incomplete when event 2 starts.
    signal[295:300] = np.linspace(0, polarity * 1.0, 5)
    signal[300:310] = polarity * 1.0
    signal[310:350] = np.linspace(polarity * 1.0, polarity * 0.2, 40)
    # Event 2 (taller neighbour, RR = 90 samples): rises straight out of
    # event 1's unfinished decay, up to amplitude 3.0.
    signal[350:390] = np.linspace(polarity * 0.2, polarity * 3.0, 40)
    signal[390:400] = polarity * 3.0
    signal[400:500] = np.linspace(polarity * 3.0, 0, 100)
    return signal


def _well_separated_events_signal(polarity: float) -> np.ndarray:
    """Two beats far enough apart (RR = 500 samples) for full repolarisation."""
    n = 1200
    signal = np.zeros(n)
    signal[295:300] = np.linspace(0, polarity * 1.0, 5)
    signal[300:321] = polarity * 1.0
    signal[321:421] = np.linspace(polarity * 1.0, 0, 100)
    signal[795:800] = np.linspace(0, polarity * 1.5, 5)
    signal[800:821] = polarity * 1.5
    signal[821:921] = np.linspace(polarity * 1.5, 0, 100)
    return signal


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_apd_isolates_first_event_from_a_taller_close_neighbour(polarity: float) -> None:
    signal = _close_events_signal(polarity)
    event_frames = np.array([300, 390])
    apd = apd_table({"GLOBAL": signal}, event_frames, 1.0)
    first, second = apd.iloc[0], apd.iloc[1]

    # The first event's peak must stay near its own beat (~300-310), never
    # anywhere close to the second event's rise/peak (350-400).
    assert first["peak_time_ms"] == pytest.approx(304, abs=10)
    assert abs(first["peak_time_ms"] - 300) < abs(first["peak_time_ms"] - 390)
    # Its amplitude must reflect its own ~1.0 deflection, not the
    # neighbour's much larger ~2.7-3.0 one.
    assert abs(first["amplitude"]) == pytest.approx(1.0, abs=0.15)
    # Repolarisation search was correctly truncated before event 2's rise:
    # APD90 cannot be resolved within the shortened window, so the row must
    # not be silently accepted as "ok".
    assert first["quality"] != "ok"
    assert first["quality"] == "incomplete_repolarization"
    assert np.isnan(first["apd90_ms"])

    # The second event must resolve to its own peak/APD, unaffected by the
    # first event's tail.
    assert second["peak_time_ms"] == pytest.approx(394, abs=10)
    assert abs(second["amplitude"]) > 2.0
    assert second["quality"] == "ok"
    assert not np.isnan(second["apd90_ms"])


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_apd_accepts_well_separated_events_as_ok(polarity: float) -> None:
    """Sanity check: the tightened windows must not falsely reject a normal,
    well-separated beat that repolarises comfortably before the next one."""
    signal = _well_separated_events_signal(polarity)
    event_frames = np.array([300, 800])
    apd = apd_table({"GLOBAL": signal}, event_frames, 1.0)
    assert (apd["quality"] == "ok").all()
    assert apd.iloc[0]["peak_time_ms"] == pytest.approx(305, abs=15)
    assert apd.iloc[1]["peak_time_ms"] == pytest.approx(805, abs=15)
    assert apd.iloc[0]["apd90_ms"] == pytest.approx(apd.iloc[1]["apd90_ms"], abs=5)


def test_apd_window_never_reaches_backward_into_previous_event() -> None:
    """The second event's own window must not be wide enough to pick up the
    first event's peak either (symmetric protection, not just forward)."""
    signal = _close_events_signal(1.0)
    event_frames = np.array([300, 390])
    apd = apd_table({"GLOBAL": signal}, event_frames, 1.0)
    second = apd.iloc[1]
    assert abs(second["peak_time_ms"] - 390) < abs(second["peak_time_ms"] - 300)


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_raw_amplitude_isolates_first_event_from_a_taller_close_neighbour(polarity: float) -> None:
    signal = _close_events_signal(polarity)
    event_frames = np.array([300, 390])
    raw = raw_event_amplitudes(signal, event_frames, 1.0)
    first, second = raw.iloc[0], raw.iloc[1]

    # Event 1's raw amplitude must reflect its own ~1.0 deflection, not
    # event 2's ~3.0 peak.
    assert first["amplitude_raw"] == pytest.approx(1.0, abs=0.05)
    assert abs(first["peak_raw"]) == pytest.approx(1.0, abs=0.05)
    # Event 2's raw amplitude must reflect its own, much larger, deflection.
    assert second["amplitude_raw"] > 2.0


def _incomplete_decay_with_shoulder_signal(polarity: float) -> np.ndarray:
    """Large beat, incompletely decayed, with a small "shoulder" beat riding
    on its tail, followed by another large beat - the exact shape confirmed
    on a real alternans recording (a 5 Hz paced recording,
    calcium): a large beat decays only partway before the small beat's own
    upstroke begins, and the small beat itself is a shallow bump with no
    return to a shared "resting" baseline on either side. Timings mirror
    that recording's real proportions (beat cycle ~250 ms, shoulder ~50 ms
    wide - not an arbitrarily narrow synthetic shape): too narrow a shoulder
    relative to ``dt_ms=1.0`` here would itself be an unrealistic edge case
    no real recording in the development dataset's sampling range (3.6-19 ms/frame)
    actually produces.
    """
    n = 700
    signal = np.zeros(n)
    # Large beat A: rises 0 -> 1.0, brief plateau, decays only to 0.3 over
    # 145 ms (never reaches a resting baseline before the shoulder begins).
    signal[90:101] = np.linspace(0, polarity * 1.0, 11)
    signal[101:106] = polarity * 1.0
    signal[106:251] = np.linspace(polarity * 1.0, polarity * 0.3, 145)
    # Shoulder (small beat): a shallow ~50 ms bump on the decay, 0.3 -> 0.42 -> 0.1.
    signal[251:277] = np.linspace(polarity * 0.3, polarity * 0.42, 26)
    signal[277:327] = np.linspace(polarity * 0.42, polarity * 0.1, 50)
    # Large beat B: rises out of the shoulder's own tail up to 1.3.
    signal[327:343] = np.linspace(polarity * 0.1, polarity * 1.3, 16)
    signal[343:348] = polarity * 1.3
    signal[348:450] = np.linspace(polarity * 1.3, polarity * 0.2, 102)
    return signal


_SHOULDER_EVENT_FRAMES = np.array([100, 276, 342])


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_apd_table_resolves_shoulder_beat_between_two_incompletely_decayed_beats(polarity: float) -> None:
    """Confirmed on a real alternans recording: a fixed pre-event baseline
    window sampled the previous (large) beat's still-decaying tail instead
    of anything resembling this beat's own starting point, which both
    inverted the sign of the shoulder beat's amplitude and, separately, let
    its own-peak search window reach into the *following* large beat's
    rising edge. Both must be fixed: the shoulder beat's amplitude must be
    small, correctly signed, and not contaminated by either neighbour."""
    signal = _incomplete_decay_with_shoulder_signal(polarity)
    apd = apd_table({"GLOBAL": signal}, _SHOULDER_EVENT_FRAMES, dt_ms=1.0)
    shoulder = apd.iloc[1]

    assert shoulder["quality"] != "unresolved_peak"
    assert shoulder["peak_time_ms"] == pytest.approx(276, abs=5)
    # Own amplitude ~0.12 (0.42-0.3), not contaminated by neighbour A
    # (~1.0-1.3) or neighbour B (~1.2) in either direction.
    assert abs(shoulder["amplitude"]) == pytest.approx(0.12, abs=0.03)
    assert np.sign(shoulder["amplitude"]) == np.sign(polarity)

    # Beat A must show incomplete repolarisation (di_ms/quality), not be
    # silently marked "ok" - it truly never reached a resting baseline
    # before the shoulder began.
    beat_a = apd.iloc[0]
    assert beat_a["quality"] == "incomplete_repolarization"
    assert 0 < beat_a["repolarization_at_next_beat_pct"] < 100


def test_apd_table_reports_apd25_alongside_apd50_75_90() -> None:
    signal = _incomplete_decay_with_shoulder_signal(1.0)
    apd = apd_table({"GLOBAL": signal}, _SHOULDER_EVENT_FRAMES, dt_ms=1.0)
    assert "apd25_ms" in apd.columns
    assert "di_ms" in apd.columns
    assert "repolarization_at_next_beat_pct" in apd.columns
    # APD25 is closest to the peak and should resolve wherever APD50 does.
    resolved_50 = apd["apd50_ms"].notna()
    assert (apd.loc[resolved_50, "apd25_ms"].notna()).all()


def test_apd_table_repolarization_pct_reflects_incomplete_recovery() -> None:
    """A beat that decayed only 70% of the way back before the next beat's
    own cycle began must report that fraction, not silently drop to NaN
    alongside the censored APD levels it never reached."""
    signal = _incomplete_decay_with_shoulder_signal(1.0)
    apd = apd_table({"GLOBAL": signal}, _SHOULDER_EVENT_FRAMES, dt_ms=1.0)
    beat_a = apd.iloc[0]
    assert np.isnan(beat_a["apd90_ms"])  # never resolved - decayed only to 0.3 of 1.0
    assert not np.isnan(beat_a["repolarization_at_next_beat_pct"])
    assert beat_a["repolarization_at_next_beat_pct"] == pytest.approx(70.0, abs=10.0)


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_raw_amplitude_no_longer_degenerate_on_shoulder_beat(polarity: float) -> None:
    """Confirmed on real alternans recordings: with the old fixed-window
    baseline, ``_locate_own_peak`` found no genuine local extremum for the
    shoulder beat and fell back to the window edge, collapsing
    ``diastolic_raw`` onto ``peak_raw`` - a spurious zero peak-to-valley
    swing - on ~50% of beats. Confirmed systematically on the real batch
    (112 channels, 2796 events): zero degenerate swings remain."""
    signal = _incomplete_decay_with_shoulder_signal(polarity)
    raw = raw_event_amplitudes(signal, _SHOULDER_EVENT_FRAMES, dt_ms=1.0)
    shoulder = raw.iloc[1]
    assert abs(shoulder["peak_to_valley_raw"]) > 0.05
    assert bool(shoulder["peak_resolved"])
    assert "peak_resolved" in raw.columns


def test_raw_amplitude_baseline_raw_equals_diastolic_raw() -> None:
    """baseline_raw and diastolic_raw are now the same primitive (the true
    diastolic trough) by construction - previously two independently
    computed, inconsistent values."""
    signal = _incomplete_decay_with_shoulder_signal(1.0)
    raw = raw_event_amplitudes(signal, _SHOULDER_EVENT_FRAMES, dt_ms=1.0)
    assert np.allclose(raw["baseline_raw"], raw["diastolic_raw"])
