"""The region fixture of the report tests: ``tests/data/regions_fixture/{layers,hotspots}``.

A synthetic paced recording (voltage ``CHV`` and calcium ``CHC``, 40 x 40 px, one disk-shaped object) whose
amplitude and decay change with the depth from the edge of the object, plus two small brighter spots. It is
analysed with ``roi="full_frame"``; the region folders are then written as ``dev/regions_contract.md`` describes
("Output layout"), with the columns of that contract, so the report can be built and tested before the region
analysis itself exists. Every region trace is the mean of its pixels and is measured with ``measure_trace`` on
the events of the whole ROI, as the contract says; the geometry (rings, two disks) is a simple stand-in for the
real layers and hotspots.

Everything is seeded: ``python tests/regions_fixture.py`` rebuilds the same folders (the PNG files may differ in
bytes between matplotlib versions). ``recording(folder)`` and ``analyse(folder, out)`` give the recording and the
main results folder that the fixture belongs to; the tests use them to render the page.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from synthetic import DT, paced_trace, pulse_signal, write_dat, write_log_index, write_raw  # noqa: E402

FIXTURE = HERE / "data" / "regions_fixture"
SHAPE = (40, 40)
CENTER = (20.0, 19.0)
RADIUS = 16.0
N_LAYERS = 5
N_BEATS = 10
UM_PER_PX = 1.0  # the synthetic recording has no pixel size; areas are in px (1 px = 1 µm²) for the fixture
SPOTS = (((13.0, 14.0), 3.2, 1.9), ((26.0, 25.0), 2.6, 1.5))  # (centre, radius, gain factor) of H1, H2
CHANNELS = {"CHV": "voltage", "CHC": "calcium"}


def _depth() -> np.ndarray:
    """Relative depth from the edge of the object: 0 at the edge, 1 at the centre, NaN outside."""

    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    r = np.hypot(yy - CENTER[0], xx - CENTER[1])
    return np.where(r <= RADIUS, 1.0 - r / RADIUS, np.nan)


def layer_labels() -> np.ndarray:
    """int16, 0 outside, k = layer Lk: equal relative depth, L1 outermost, LN at the centre."""

    depth = _depth()
    labels = np.zeros(SHAPE, np.int16)
    inside = np.isfinite(depth)
    labels[inside] = np.minimum(N_LAYERS, 1 + np.floor(depth[inside] * N_LAYERS)).astype(np.int16)
    return labels


def hotspot_labels() -> np.ndarray:
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    labels = np.zeros(SHAPE, np.int16)
    for k, (centre, radius, _) in enumerate(SPOTS, start=1):
        labels[np.hypot(yy - centre[0], xx - centre[1]) <= radius] = k
    return labels


def _videos() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """uint16 videos of both channels: per layer its own decay, gain rising towards the centre and in the spots."""

    layers = layer_labels()
    spots = hotspot_labels()
    gain = np.where(layers > 0, 60.0 + 12.0 * layers, 0.0)
    for k, (_, _, factor) in enumerate(SPOTS, start=1):
        gain[spots == k] *= factor
    videos = {}
    pulses = None
    for name, kind in CHANNELS.items():
        n = len(paced_trace(n_beats=N_BEATS)[0])
        video = np.full((n, *SHAPE), 200.0)
        for layer in range(1, N_LAYERS + 1):
            if kind == "voltage":
                trace, pulses = paced_trace(n_beats=N_BEATS, tau_ms=70.0 + 8.0 * layer, seed=10 + layer)
            else:
                trace, _ = paced_trace(n_beats=N_BEATS, tau_ms=170.0 + 15.0 * layer, latency_ms=30.0,
                                       seed=20 + layer)
            mask = layers == layer
            video[:, mask] = 1000.0 + gain[mask][None, :] * trace[:, None]
        videos[name] = np.round(video).astype(np.uint16)
    return videos, pulses


def recording(folder: Path) -> tuple[Path, np.ndarray, dict[str, np.ndarray]]:
    """The acquisition folder (BrainVision-style, as ``synthetic.bv_folder``); returns (folder, pulses, videos)."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    videos, pulses = _videos()
    for name, video in videos.items():
        write_raw(folder / f"{name}.raw", video)
    n = len(next(iter(videos.values())))
    write_dat(folder / "ESTM-9 Pulse output 1.dat", pulse_signal(pulses, n * DT))
    write_log_index(folder)
    return folder, pulses, videos


def analyse(folder: Path, out: Path, regions: Path | None = None):
    """The main analysis of the recording into ``out``. With ``regions`` (a folder holding ``layers/`` and
    ``hotspots/``, the fixture say), those folders are copied into ``out`` just before the page is written and the
    page gets the results folder (``regions_dir``), so it has the region tabs.

    ``report.write_report`` gives the results folder to the page (``regions_dir``); copying the folders just before
    the page is written puts them where the page looks for them."""

    from transientkit import analyze_video, video_page

    if regions is None:
        return analyze_video(folder, channels=dict(CHANNELS), roi="full_frame", out_dir=out)
    original = video_page.render

    def render(*args, **kwargs):
        for name in ("layers", "hotspots"):
            if (Path(regions) / name).is_dir():
                shutil.copytree(Path(regions) / name, Path(out) / name)
        return original(*args, **{**kwargs, "regions_dir": out})

    video_page.render = render
    try:
        return analyze_video(folder, channels=dict(CHANNELS), roi="full_frame", out_dir=out)
    finally:
        video_page.render = original


# ---------------------------------------------------------------------------------------------------------------
# The region folders


def _f0(signal: np.ndarray, trough_ms, dt: float) -> float:
    if trough_ms is None or not np.isfinite(trough_ms):
        return np.nan
    frame = int(round(trough_ms / dt))
    values = signal[max(0, frame - 1):frame + 2]
    return float(np.mean(values)) if len(values) else np.nan


def _add_f0(beats: pd.DataFrame, traces: dict[str, np.ndarray], dt: float) -> pd.DataFrame:
    beats = beats.copy()
    f0 = [_f0(traces[row.channel], row.trough_time_ms, dt) for row in beats.itertuples()]
    beats["F0"] = f0
    raw = pd.to_numeric(beats["raw_amplitude"], errors="coerce").to_numpy(float)
    f0 = np.asarray(f0, float)
    ok = np.isfinite(f0) & (f0 > 0) & np.isfinite(raw)
    beats["dF_F0_pct"] = np.where(ok, raw / np.where(ok, f0, 1.0) * 100.0, np.nan)
    return beats


def _medians(result, prefix: str) -> dict:
    from transientkit.video import _metric_medians

    return _metric_medians(result, prefix)


def write_region_folder(out: Path, analysis: str, labels: np.ndarray, names: list[str], result, videos,
                        pulses) -> Path:
    """One region folder (``layers`` or ``hotspots``) inside the results folder ``out`` of ``result``."""

    from transientkit import video_tables as T
    from transientkit.api import measure_trace as measure
    from transientkit.config import load_config

    folder = out / analysis
    folder.mkdir(parents=True, exist_ok=True)
    dt = DT
    main_beats = pd.read_csv(out / "beats.csv")
    main_summary = pd.read_csv(out / "summary.csv")
    whole_traces = {name: np.asarray(o.trace.signal, float) for name, o in result.channels.items()}
    region_beats = [_add_f0(main_beats, whole_traces, dt).assign(region="whole")]
    summary_rows = []
    n_whole = int(np.prod(SHAPE))
    for row in main_summary.to_dict("records"):
        whole = region_beats[0][region_beats[0].channel.eq(row["channel"]) & region_beats[0].accepted]
        values = whole.dF_F0_pct.dropna()
        summary_rows.append({"region": "whole", "area_um2": n_whole * UM_PER_PX ** 2, "n_px": n_whole, **row,
                             "dF_F0_pct_median": float(values.median()) if len(values) else None,
                             "dF_F0_pct_n": int(len(values))})
    trace_columns: dict[str, np.ndarray] = {}
    for k, region in enumerate(names, start=1):
        mask = labels == k
        n_px = int(mask.sum())
        channels = []
        traces = {}
        for name, kind in CHANNELS.items():
            output = result.channels[name]
            signal = videos[name][:, mask].astype(float).mean(axis=1)
            traces[name] = signal
            trace_columns[f"{name}__{region}"] = signal
            engine = load_config(kind, None)
            hz = output.summary["pulses"]["pacing_frequency_hz"]
            measured = measure(signal, dt, kind, pulses_ms=pulses, reference_events=output.result.reference,
                               confirmed_frequency_hz=hz, nominal_frequency_hz=hz, config=engine)
            channels.append((name, kind, measured, f"{engine.duration_prefix}75"))
            medians = _medians(measured, engine.duration_prefix)
            row = T.summary_row(name, kind, measured, engine.duration_prefix, medians)
            summary_rows.append({"region": region, "area_um2": n_px * UM_PER_PX ** 2, "n_px": n_px, **row})
        table, _ = T.beats_table(channels)
        table = _add_f0(table, traces, dt).assign(region=region)
        region_beats.append(table)
        for entry in summary_rows[-len(CHANNELS):]:
            part = table[table.channel.eq(entry["channel"]) & table.accepted]
            values = part.dF_F0_pct.dropna()
            entry["dF_F0_pct_median"] = float(values.median()) if len(values) else None
            entry["dF_F0_pct_n"] = int(len(values))
    beats = pd.concat(region_beats, ignore_index=True)
    beats = beats[["region", *main_beats.columns, "F0", "dF_F0_pct"]]
    beats.to_csv(folder / "beats.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary = summary[["region", "area_um2", "n_px", *main_summary.columns, "dF_F0_pct_median", "dF_F0_pct_n"]]
    summary.to_csv(folder / "summary.csv", index=False)
    n = len(next(iter(trace_columns.values())))
    trace = pd.DataFrame({"frame": np.arange(n), "time_ms": np.arange(n) * dt, **trace_columns})
    trace.to_csv(folder / "trace.csv", index=False, float_format="%.6g")
    np.save(folder / "labels.npy", labels.astype(np.int16))
    regions = [{"label": region, "n_px": int((labels == k).sum()),
                "area_um2": float((labels == k).sum() * UM_PER_PX ** 2)} for k, region in enumerate(names, start=1)]
    if analysis == "layers":
        for k, entry in enumerate(regions):
            entry.update(depth_from=k / N_LAYERS, depth_to=(k + 1) / N_LAYERS)
        info = {"analysis": "layers", "geometry": "concentric", "n_layers": N_LAYERS, "edge_exclusion_um": 0.0,
                "direction": None, "angle_deg": None}
    else:
        for entry, (_, _, factor) in zip(regions, SPOTS):
            entry["mean_map_value"] = factor
        info = {"analysis": "hotspots", "map": "dF_F0", "threshold": None,
                "parameters": {"note": "synthetic fixture: two disks, not the hotspot method"}, "reference": None}
    from transientkit import __version__

    info.update(regions=regions, um_per_px=UM_PER_PX, binning=1, version=f"TransientKit {__version__} (fixture)")
    (folder / "regions.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    _pictures(folder, analysis, labels, names, trace_columns, dt)
    return folder


def _pictures(folder: Path, analysis: str, labels: np.ndarray, names: list[str], traces: dict, dt: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = plt.get_cmap("viridis")(np.linspace(0.0, 0.9, len(names)))
    if analysis == "hotspots":
        colours = np.array([[0.800, 0.475, 0.655, 1.0], [0.902, 0.624, 0.0, 1.0]])  # the page's H1, H2
    image = np.ones((*labels.shape, 4))
    for k in range(1, len(names) + 1):
        image[labels == k] = colours[k - 1]
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=100)
    ax.imshow(image, interpolation="nearest")
    for k, region in enumerate(names, start=1):
        yy, xx = np.nonzero(labels == k)
        if len(yy):
            i = int(np.argmin(np.hypot(yy - yy.mean(), xx - xx.mean())))
            ax.text(xx[i], yy[i], region, ha="center", va="center", fontsize=7,
                    color="white" if k <= len(names) / 2 or analysis == "hotspots" else "black")
    ax.set_axis_off()
    fig.savefig(folder / f"{analysis}.png", bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(6, 3.2), dpi=100, sharex=True)
    for ax, name in zip(axes, CHANNELS):
        for k, region in enumerate(names):
            values = traces[f"{name}__{region}"]
            ax.plot(np.arange(len(values)) * dt / 1000, values, lw=0.6, color=colours[k], label=region)
        ax.set_ylabel(f"{name} (counts)")
    axes[0].legend(fontsize=6, ncol=len(names), frameon=False)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(folder / "traces.png", bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def build(out: Path) -> Path:
    """The recording under ``out/acq``, its results under ``out/results`` with ``layers/`` and ``hotspots/``."""

    folder, pulses, videos = recording(Path(out) / "acq")
    result = analyse(folder, Path(out) / "results")
    write_region_folder(result.out_dir, "layers", layer_labels(), [f"L{k}" for k in range(1, N_LAYERS + 1)],
                        result, videos, pulses)
    write_region_folder(result.out_dir, "hotspots", hotspot_labels(), ["H1", "H2"], result, videos, pulses)
    return result.out_dir


def main(argv=None) -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        results = build(Path(tmp))
        for analysis in ("layers", "hotspots"):
            target = FIXTURE / analysis
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(results / analysis, target)
    print(f"Wrote {FIXTURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
