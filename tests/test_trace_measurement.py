import numpy as np

from transientkit.trace import refine_target_events_from_reference


def test_voltage_reference_recovers_small_calcium_alternant_peaks() -> None:
    signal = np.zeros(500)
    reference_times = np.arange(50, 450, 50, dtype=float)
    amplitudes = [1.0, 0.15] * 4
    for time, amplitude in zip(reference_times, amplitudes):
        frame = int(time + 5)
        signal[frame - 2:frame + 3] = [0.0, amplitude / 2, amplitude, amplitude / 2, 0.0]
    independent = np.asarray([105, 205, 305, 405])
    refined = refine_target_events_from_reference(
        signal, target_dt_ms=1.0, target_start_time_ms=0.0,
        reference_event_times_ms=reference_times, independent_event_frames=independent,
    )
    assert len(refined) == len(reference_times)
    np.testing.assert_array_equal(refined, np.arange(55, 455, 50))
