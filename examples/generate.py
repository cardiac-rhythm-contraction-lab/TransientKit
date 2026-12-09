"""Synthetic examples with known values: the generators behind the tests, the guide and the tutorial.

Everything here is generated, seeded and deterministic (the same bytes every time); nothing is downloaded and no
real recording is involved. ``make_all(folder)`` writes every example; the functions below write one each:

``trace_examples``   plain voltage and calcium traces (``.npy`` and ``.csv``) with stimulus pulses and known values
``raw_video``        one flat-export video (``.raw`` + ``.json``, voltage) with a CSV of pulse times
``bv_acquisition``   a BrainVision-style acquisition folder (voltage and calcium ``.raw``, analog pulses, log)
``make_study``       the 2 x 2 x 2 synthetic study (groups x conditions x frequencies) with its ``samples.csv``

Run ``python examples/generate.py --help`` for the command line (``examples/make_examples.py`` is the one-step form).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DT = 5.0

# --- building blocks ----------------------------------------------------------------------------------------------


def paced_trace(n_beats=16, cycle_ms=500.0, latency_ms=20.0, tau_ms=120.0, noise=0.01, seed=0, lead_ms=300.0,
                dt=DT, inverted=False):
    """A paced trace: per pulse a 15 ms linear rise after ``latency_ms``, then an exponential decay (``tau_ms``)."""

    n = int(round((lead_ms + (n_beats + 1) * cycle_ms) / dt))
    t = np.arange(n) * dt
    pulses = lead_ms + np.arange(n_beats) * cycle_ms
    signal = np.zeros(n)
    for pulse in pulses:
        rel = t - (pulse + latency_ms)
        rise = np.clip(rel / 15.0, 0, 1)
        signal += np.where(rel >= 0, rise * np.exp(-np.clip(rel - 15.0, 0, None) / tau_ms), 0.0)
    signal += np.random.default_rng(seed).normal(0, noise, n)
    return (-signal if inverted else signal), pulses


def disk(shape, center, radius):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


def video_from_trace(trace, shape=(24, 28), object_mask=None, baseline=1000.0, gain=100.0, outside=200.0):
    """uint16 video: ``baseline + gain * trace`` inside the object, a constant outside."""

    mask = disk(shape, (shape[0] // 2, shape[1] // 2), 7) if object_mask is None else object_mask
    video = np.full((len(trace), *shape), outside, dtype=np.float64)
    video[:, mask] = (baseline + gain * np.asarray(trace))[:, None]
    return np.round(video).astype(np.uint16), mask


def sidecar(frames, height, width, dt_ms=DT) -> dict:
    return {"Acquisition": {"FrameCount": int(frames)},
            "Image": {"Height": int(height), "Width": int(width), "SamplingTime": dt_ms / 1000.0}}


def write_raw(path: Path, video: np.ndarray, prefix_bytes: int = 0, dt_ms: float = DT) -> Path:
    path = Path(path)
    with path.open("wb") as handle:
        handle.write(b"\x07" * prefix_bytes)
        handle.write(np.ascontiguousarray(video, dtype=np.uint16).tobytes())
    path.with_suffix(".json").write_text(json.dumps(sidecar(*video.shape, dt_ms=dt_ms)), encoding="utf-8")
    return path


def pulse_signal(pulses_ms, duration_ms, sample_period_ms=0.01, width_ms=2.0, amplitude=5.0):
    n = int(round(duration_ms / sample_period_ms))
    signal = np.zeros(n)
    for p in pulses_ms:
        a = int(round(p / sample_period_ms))
        signal[a:a + int(round(width_ms / sample_period_ms))] = amplitude
    return signal


def write_dat(path: Path, signal: np.ndarray, header: bool = False) -> Path:
    with Path(path).open("wb") as handle:
        if header:
            handle.write(np.full(64, 1e300, dtype=np.float64).tobytes())  # 512 bytes of implausible values
        handle.write(np.asarray(signal, dtype=np.float64).tobytes())
    return Path(path)


def write_log_index(folder: Path, sample_period_ms: float | None = 0.01, period_ms: float = 500.0) -> Path:
    log = ["Pulse output 1 Enabled: True", f"Pulse output 1 Period 1: {period_ms:g} ms"]
    if sample_period_ms is not None:
        log.append(f"Input sampling rate: {sample_period_ms:g} ms")
    path = Path(folder) / "index.json"
    path.write_text(json.dumps({"Log": log}), encoding="utf-8")
    return path


def bv_folder(folder: Path, *, prefix_bytes=0, header=False, log=True, channels=("CHV", "CHC"),
              n_beats=16) -> tuple[Path, np.ndarray, dict]:
    """An acquisition folder with a voltage-like and a calcium-like channel, pulses and log."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    voltage, pulses = paced_trace(n_beats=n_beats, tau_ms=90.0)
    calcium, _ = paced_trace(n_beats=n_beats, tau_ms=200.0, latency_ms=30.0, seed=1)
    videos = {}
    for name, trace, shape in zip(channels, (voltage, calcium), ((24, 28), (20, 20))):
        video, mask = video_from_trace(trace, shape)
        write_raw(folder / f"{name}.raw", video, prefix_bytes)
        videos[name] = (video, mask)
    duration = len(voltage) * DT
    write_dat(folder / "ESTM-9 Pulse output 1.dat", pulse_signal(pulses, duration), header=header)
    if log:
        write_log_index(folder)
    return folder, pulses, videos


# --- known values -------------------------------------------------------------------------------------------------

RISE_MS = 15.0  # every synthetic beat rises linearly for 15 ms, then decays exponentially


def true_duration_ms(tau_ms: float, percent: int) -> float:
    """Duration to ``percent`` % recovery from the start of the rise: ``15 + tau * ln(1 / (1 - percent / 100))``.

    The measured medians agree with it within 5 % (frame period, noise, the exact start of the rise).
    """

    return RISE_MS + tau_ms * float(np.log(1.0 / (1.0 - percent / 100.0)))


TRACE_DT_MS = 2.0
TRACE_CYCLE_MS = 1000.0
TRACE_BEATS = 20
VOLTAGE_TAU_MS = 100.0
CALCIUM_TAU_MS = 160.0


def known_values() -> dict:
    """The true values of ``trace_examples`` (also written to ``known_values.json`` beside the traces)."""

    out = {"dt_ms": TRACE_DT_MS, "cycle_ms": TRACE_CYCLE_MS, "n_beats": TRACE_BEATS, "frequency_hz": 1.0,
           "rise_ms": RISE_MS, "tolerance_percent": 5.0,
           "note": "duration = rise_ms + tau_ms * ln(1 / (1 - percent / 100))"}
    for kind, tau, prefix in (("voltage", VOLTAGE_TAU_MS, "APD"), ("calcium", CALCIUM_TAU_MS, "CTD")):
        out[kind] = {"tau_ms": tau, **{f"{prefix}{p}": round(true_duration_ms(tau, p), 1) for p in (25, 50, 75, 90)}}
    return out


# --- the examples -------------------------------------------------------------------------------------------------


def trace_examples(folder: Path) -> Path:
    """Plain traces with known values: ``voltage``/``calcium`` as ``.npy`` and ``.csv``, ``pulses_ms.csv``, ``known_values.json``."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for kind, tau, latency, seed in (("voltage", VOLTAGE_TAU_MS, 20.0, 11), ("calcium", CALCIUM_TAU_MS, 30.0, 12)):
        signal, pulses = paced_trace(n_beats=TRACE_BEATS, cycle_ms=TRACE_CYCLE_MS, latency_ms=latency, tau_ms=tau,
                                     noise=0.005, seed=seed, dt=TRACE_DT_MS)
        counts = np.round(1000 + 100 * signal, 3)
        np.save(folder / f"{kind}.npy", counts)
        pd.DataFrame({"time_ms": np.arange(len(counts)) * TRACE_DT_MS, "counts": counts}).to_csv(
            folder / f"{kind}.csv", index=False)
    pd.DataFrame({"pulse_ms": pulses}).to_csv(folder / "pulses_ms.csv", index=False)
    (folder / "known_values.json").write_text(json.dumps(known_values(), indent=2) + "\n", encoding="utf-8")
    return folder


def raw_video(folder: Path, name: str = "flat_export") -> Path:
    """One flat-export video: ``<name>_V.raw`` + ``.json`` (voltage, 24 x 28) and ``<name>_pulses.csv`` (pulse times, ms)."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signal, pulses = paced_trace(n_beats=16, cycle_ms=500.0, tau_ms=90.0, seed=21)
    video, _ = video_from_trace(signal)
    path = write_raw(folder / f"{name}_V.raw", video)
    pd.DataFrame({"pulse_ms": pulses}).to_csv(folder / f"{name}_pulses.csv", index=False)
    return path


def bv_acquisition(folder: Path) -> Path:
    """A BrainVision-style acquisition folder: ``CHV.raw`` (voltage), ``CHC.raw`` (calcium), analog pulses and log."""

    return bv_folder(Path(folder))[0]


GROUPS = ("control", "mutant")
CONDITIONS = ("baseline", "drug")
FREQUENCIES = (1.0, 2.0)
STUDY_DT = 2.0

EXPERIMENT = """\
name: synthetic example study
groups: {reference: control, test: mutant}
conditions: {reference: baseline, treatment: drug}
doses:
  default: 10
  unit: uM
  schemes:
    - {name: all_doses, doses: all, role: main}
metrics:
  voltage: {primary: APD75, sensitivity: [APD50, APD90]}
  calcium: {primary: CTD75, sensitivity: [CTD50, CTD90]}
lock: {auto_approve_kinds: [voltage, calcium]}
"""


def make_study(folder: Path, n_preparations: int = 4, n_beats: int = 12, missing_channel: bool = True) -> Path:
    """Write the study folder; the mutant group and the drug prolong the decay (longer durations)."""

    folder = Path(folder)
    (folder / "traces").mkdir(parents=True, exist_ok=True)
    (folder / "decisions").mkdir(exist_ok=True)
    rows = []
    seed = 0
    for g, group in enumerate(GROUPS):
        for p in range(n_preparations):
            preparation = f"{group}_dish{p + 1}"
            date = f"2026-01-{10 + p:02d}"  # each date holds both groups
            for c, condition in enumerate(CONDITIONS):
                for frequency in FREQUENCIES:
                    recording = f"{preparation}_{condition}_{frequency:g}Hz"
                    cycle = 1000.0 / frequency
                    tau = (60 + 25 * g + 15 * c + 3 * p) / frequency ** .3
                    seed += 1
                    signal, pulses = paced_trace(n_beats=n_beats, cycle_ms=cycle, tau_ms=tau, noise=.004, seed=seed,
                                                 dt=STUDY_DT)
                    np.save(folder / "traces" / f"{recording}_pulses.npy", pulses)
                    for channel, kind, factor in (("V", "voltage", 1.0), ("Ca", "calcium", 1.8)):
                        if kind == "calcium":
                            signal, _ = paced_trace(n_beats=n_beats, cycle_ms=cycle, tau_ms=tau * factor,
                                                    latency_ms=30, noise=.004, seed=seed + 1000, dt=STUDY_DT)
                        file = f"traces/{recording}_{channel}.npy"
                        status = ""
                        if missing_channel and kind == "calcium" and g == 1 and p == 0 and c == 1 and frequency == 2.0:
                            file, status = "", "missing"
                        else:
                            np.save(folder / file, 1000 + 100 * signal)
                        rows.append({
                            "recording": recording, "channel": channel, "kind": kind, "file": file,
                            "file_status": status, "dt_ms": STUDY_DT, "group": group, "condition": condition,
                            "dose": "" if c == 0 else 10, "dose_unit": "" if c == 0 else "uM",
                            "preparation": preparation, "session": f"{date}_s1", "date": date,
                            "protocol": "main", "frequency_hz": frequency,
                            "pulses": f"traces/{recording}_pulses.npy",
                        })
    pd.DataFrame(rows).to_csv(folder / "samples.csv", index=False)
    (folder / "experiment.yaml").write_text(EXPERIMENT, encoding="utf-8")
    return folder


# --- everything ---------------------------------------------------------------------------------------------------

DEFAULT_FOLDER = Path(__file__).resolve().parent / "data"


def make_all(folder: Path = DEFAULT_FOLDER) -> dict[str, Path]:
    """Write every example under ``folder``; returns ``{name: path}``.

    ``traces/``, ``videos/`` (a ``flat_export_*`` single video and the ``brainvision_folder/``; the folder is also a
    ready-made batch folder) and ``study/``.
    """

    folder = Path(folder)
    videos = folder / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    return {
        "traces": trace_examples(folder / "traces"),
        "raw_video": raw_video(videos),
        "brainvision_folder": bv_acquisition(videos / "brainvision_folder"),
        "videos": videos,
        "study": make_study(folder / "study"),
    }


def folder_hash(folder: Path) -> str:
    """SHA-256 over the relative names and bytes of every file in ``folder`` (the determinism check)."""

    digest = hashlib.sha256()
    folder = Path(folder)
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write the synthetic examples (seeded, deterministic).")
    parser.add_argument("folder", nargs="?", default=str(DEFAULT_FOLDER), help="where to write (default: examples/data)")
    parser.add_argument("--only", choices=("traces", "raw_video", "brainvision_folder", "study"),
                        help="write one example only")
    arguments = parser.parse_args(argv)
    folder = Path(arguments.folder)
    if arguments.only:
        folder.mkdir(parents=True, exist_ok=True)
        {"traces": lambda: trace_examples(folder / "traces"), "raw_video": lambda: raw_video(folder / "videos"),
         "brainvision_folder": lambda: bv_acquisition(folder / "videos" / "brainvision_folder"),
         "study": lambda: make_study(folder / "study")}[arguments.only]()
    else:
        make_all(folder)
    print(f"Examples written to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
