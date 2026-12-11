"""Figures and the HTML report of the single-video mode."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from .readers import Recording
    from .video import ChannelOutput

COLORS = {"voltage": "#2f7d32", "calcium": "#c62828"}


def _figure(**kwargs):
    """A matplotlib Figure that never touches pyplot (no window, whatever the active backend)."""
    from matplotlib.figure import Figure
    return Figure(**kwargs)


def roi_figure(path: Path, panels: list, *, paper: bool = False) -> Path:
    """PNG of ROI outlines over reference images: ``panels`` = [(image, roi, title)]. Cyan: ROI; yellow dashed: background.

    ``paper``: the paper style at 300 dpi, as PNG (single-video mode).
    """

    import contextlib

    from .figure_style import paper_style, save_png

    with paper_style() if paper else contextlib.nullcontext():
        return _roi_figure(path, panels, paper, save_png)


def _roi_figure(path: Path, panels: list, paper: bool, save_png) -> Path:
    width = 3.4 if paper else 5.5
    fig = _figure(figsize=(width * len(panels), width * 0.95 if paper else 5.2))
    axes = fig.subplots(1, len(panels), squeeze=False)
    for ax, (image, roi, title) in zip(axes[0], panels):
        ax.imshow(image, cmap="gray", interpolation="nearest",
                  vmin=np.percentile(image, 1), vmax=np.percentile(image, 99))
        if not roi.mask.all():
            ax.contour(roi.mask, levels=[0.5], colors="c", linewidths=0.8 if paper else 1.0)
        if roi.background is not None and roi.background.any():
            ax.contour(roi.background, levels=[0.5], colors="y", linewidths=0.6 if paper else 0.7, linestyles="--")
        ax.set_title(title, fontsize=7 if paper else 8)
        ax.set_axis_off()
    fig.tight_layout()
    if paper:
        return save_png(fig, path)
    fig.savefig(path, dpi=110)
    return path


def write_roi_png(path: Path, recording: "Recording", groups: Mapping, rois: Mapping, references: list[str]) -> Path:
    panels = []
    for shape, names in groups.items():
        roi, _, how = rois[names[0]][:3]
        reference = next((r for r in references if recording.channels[r].frame_shape == shape), None)
        image = recording.channels[reference or names[0]].reference_image(100).astype(float)
        panels.append((image, roi, f"{' + '.join(names)}: {roi.method}, {roi.pixel_count} px\n"
                                   f"image: {reference or names[0]}; {how}"))
    return roi_figure(path, panels, paper=True)


def write_trace_png(path: Path, outputs: Mapping[str, "ChannelOutput"], dt_ms: float, pulses_ms=None) -> Path:
    """The measured traces stacked on one time axis, with the analysed window (grey, when given), the stimulus
    pulses (ticks) and the beats (filled: accepted; open: excluded); paper style, PNG."""

    from .figure_style import paper_style

    with paper_style():
        return _trace_png(path, list(outputs.values()), dt_ms, pulses_ms)


def _trace_png(path: Path, outputs: list, dt_ms: float, pulses_ms) -> Path:
    from .figure_style import channel_colors, save_png

    colors = channel_colors([(o.name, o.kind) for o in outputs])
    n = max(len(outputs), 1)
    fig = _figure(figsize=(7.1, 1.45 * n + 0.45))
    axes = fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
    for ax, output in zip(axes, outputs):
        signal = np.asarray(output.trace.signal, float)
        t = np.arange(len(signal)) * dt_ms / 1000.0
        s = output.summary
        start, end = int(s["window"]["start_frame"]), int(s["window"]["end_frame"])
        color = colors[output.name]
        if s["window"]["given_ms"] is not None:
            ax.axvspan(t[start], t[min(end, len(t) - 1)], color="0.92", lw=0, zorder=0)
        ax.plot(t, signal, lw=0.6, color=color)
        marks = _beat_marks(output, dt_ms, signal)
        if marks:
            span = np.nanpercentile(signal, 99.8) - np.nanpercentile(signal, 0.2)
            for x, y, ok in marks:
                ax.plot(x, y + 0.06 * span, "o", ms=2.6, color=color, mfc=color if ok else "white", mew=0.6)
        if pulses_ms is not None and len(pulses_ms):
            ax.plot(np.asarray(pulses_ms, float) / 1000.0, np.zeros(len(pulses_ms)), "|", color="0.4", ms=4, mew=0.6,
                    transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_ylabel(f"{output.name} {output.kind}\n(counts)")
        ax.set_xlim(0, t[-1] if len(t) else 1)
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", bottom=False)
    axes[-1].set_xlabel("Time (s)")
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.4)
    return save_png(fig, path)


def write_average_png(path: Path, views: list) -> Path | None:
    """The average beat of each channel side by side (a display aid: accepted beats aligned at their onset, each
    scaled 0 at the onset to 1 at the peak), with the 50/75/90 % levels and the median durations; PNG.
    ``views``: ``[(TraceView, colour)]``. ``None`` when no channel has an average beat."""

    from .figure_style import paper_style
    from .recording_page import average_beat

    items = [(view, color, average_beat(view)) for view, color in views]
    items = [item for item in items if item[2] is not None]
    if not items:
        return None
    with paper_style():
        return _average_png(path, items)


def _average_png(path: Path, items: list) -> Path:
    from .figure_style import save_png
    from .recording_page import LEVELS, medians

    fig = _figure(figsize=(2.6 * len(items) + 0.3, 2.3))
    axes = fig.subplots(1, len(items), squeeze=False)[0]
    styles = {50: (0, (1.5, 1.5)), 75: "-", 90: (0, (4, 1.5))}
    for ax, (view, color, avg) in zip(axes, items):
        med = medians(view)
        ax.plot(avg["t"], avg["y"], color=color, lw=1.0)
        for level in LEVELS:
            y = 1 - level / 100
            ax.axhline(y, color="0.6", lw=0.5, ls=styles[level])
            m = med.get(f"{view.prefix}{level}", (None, 0))[0]
            if m is not None:
                ax.axvline(m, color="0.2", lw=0.5, ls=styles[level])
                ax.text(m, y + 0.03, f" {view.prefix}{level} {m:.0f} ms", fontsize=6, va="bottom")
        ax.set_xlabel("Time from onset (ms)")
        ax.set_ylabel("Scaled (onset 0, peak 1)")
        ax.set_title(f"{view.channel} {view.kind}: mean of {avg['n']} beats", fontsize=7)
    fig.tight_layout()
    return save_png(fig, path)


def _beat_marks(output: "ChannelOutput", dt_ms: float, signal: np.ndarray) -> list[tuple[float, float, bool]]:
    """(time s, value, accepted) at the peak of each beat (the event when the peak is unresolved)."""

    beats = output.result.beats
    if not len(beats):
        return []
    start = int(output.summary["window"]["start_frame"])
    primary = output.summary.get("primary_metric")
    metrics = output.result.beat_metrics
    ok = set()
    if len(metrics) and primary:
        ok = set(metrics.loc[metrics.metric_name.eq(primary) & metrics.measurement_status.eq("measured"),
                             "beat_index"])
    marks = []
    for b in beats.to_dict("records"):
        peak = pd.to_numeric(b.get("peak_time_ms"), errors="coerce")
        frame = start + peak / dt_ms if np.isfinite(peak) else pd.to_numeric(b.get("event_frame_trace"), errors="coerce")
        if not np.isfinite(frame):
            continue
        i = int(np.clip(round(float(frame)), 0, len(signal) - 1))
        marks.append((float(frame) * dt_ms / 1000.0, float(signal[i]), b["beat_index"] in ok))
    return marks


def _fmt(value, digits: int = 1) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if np.isfinite(value) else "–"
    return html.escape(str(value))


def _trace_view(output: "ChannelOutput", pulses_ms) -> "TraceView":
    """The recording-page model of one measured channel of a video."""

    from .recording_page import TraceView, plain

    s = output.summary
    result = output.result
    dt = float(s["dt_ms"])
    start, end = int(s["window"]["start_frame"]), int(s["window"]["end_frame"])
    prefix = "APD" if output.kind == "voltage" else "CTD"
    primary = f"{prefix}75"
    metrics = result.beat_metrics
    if len(metrics):
        long_ = metrics.assign(metric_value=pd.to_numeric(metrics.metric_value, errors="coerce"))
        wide = long_.pivot_table(index="beat_index", columns="metric_name", values="metric_value", aggfunc="first",
                                 dropna=False).reset_index()
        units = dict(zip(metrics.metric_name, metrics.unit))
        prim = metrics[metrics.metric_name.eq(primary)].drop_duplicates("beat_index").set_index("beat_index")
    else:
        wide, units, prim = pd.DataFrame({"beat_index": pd.Series(dtype=int)}), {}, pd.DataFrame()
    rows = []
    for b in result.beats.to_dict("records"):
        index = int(b["beat_index"])
        p = prim.loc[index].to_dict() if index in prim.index else None
        accepted = p is not None and p["measurement_status"] == "measured"
        reason = ""
        if not accepted:
            reason = p["measurement_reason"] if p is not None and isinstance(p["measurement_reason"], str) else ""
            reason = reason or str(b.get("quality") or "not measured")

        def frame(column, _b=b):
            v = pd.to_numeric(_b.get(column), errors="coerce")
            return float(start + v / dt) if np.isfinite(v) else np.nan

        rows.append({"beat_index": index,
                     "event_frame": float(pd.to_numeric(b.get("event_frame_trace"), errors="coerce")),
                     "onset_frame": frame("onset_time_ms"), "peak_frame": frame("peak_time_ms"), "accepted": accepted,
                     "reason": reason})
    beats = pd.DataFrame(rows, columns=["beat_index", "event_frame", "onset_frame", "peak_frame", "accepted", "reason"])
    beats["accepted"] = beats.accepted.astype(bool)
    rhythm = result.rhythm.iloc[0].to_dict() if len(result.rhythm) else {}
    detect = result.detectability.iloc[0].to_dict() if len(result.detectability) else {}
    warnings = [("w", w) for w in s["warnings"]]
    pulses = None if pulses_ms is None else np.asarray(pulses_ms, float) / dt
    inside = s["pulses"].get("in_window")
    if not inside:
        warnings.append(("w", "No stimulus pulses in the analysed window: events come from detection on the trace "
                              "alone, so spurious or missed beats are possible."))
    elif len(beats) != inside:
        warnings.append(("w", f"{len(beats)} beats for {inside} stimulus pulses in the analysed window."))
    bad = beats.loc[~beats.accepted, "reason"].map(plain).value_counts() if len(beats) else pd.Series(dtype=int)
    if len(bad):
        warnings.append(("w", f"{int(bad.sum())} of {len(beats)} beats without {primary}: "
                              + "; ".join(f"{v} × {k}" for k, v in bad.items()) + "."))
    rhythm_class = str(rhythm.get("rhythm_class") or "")
    if "alternans" in rhythm_class:
        warnings.append(("i", f"Rhythm {rhythm_class}: long and short beats alternate (see the beat-to-beat figure)."))
    roi = s["roi"]
    extra = [("ROI", html.escape(f"{roi.get('method', roi.get('type', ''))}, {roi.get('pixel_count', '–')} px "
                                 f"({roi['obtained']})")),
             ("Trace", html.escape(f"{'background-subtracted' if s['extraction']['background_subtracted'] else 'raw'} "
                                   f"mean, binning {s['extraction']['binning']}×{s['extraction']['binning']}")),
             ("Config hash", f"<code>{html.escape(str(s['config_hash'])[:16])}</code>")]
    links = [(f, f) for f in ("beats.csv", "summary.csv", "trace.csv", "summary.json")]
    beat_corr = pd.to_numeric(detect.get("beat_corr_bw"), errors="coerce") if detect else None
    return TraceView(
        key=output.name.replace(" ", "_"), label=f"{output.name} ({output.kind})", channel=output.name,
        kind=output.kind, window_id="", prefix=prefix, dt_ms=dt, signal=np.asarray(output.trace.signal, float),
        start=start, end=end, beats=beats, metrics=wide, primary_metric=primary, pulses_frames=pulses,
        pulse_source=str(s["pulses"]["source"]), rhythm_class=rhythm_class,
        rhythm_source=str(rhythm.get("rhythm_class_source") or "automatic"),
        automatic_rhythm_class=str(rhythm.get("automatic_rhythm_class") or ""),
        snr=s.get("snr"), beat_corr=None if beat_corr is None else float(beat_corr),
        warnings=warnings, accepted_rule=f"beats with a measured {primary}", units=units, extra_rows=extra,
        links=links)


def write_report(path: Path, recording: "Recording", outputs: Mapping[str, "ChannelOutput"], warnings: list[str],
                 pulses_ms=None, beats: pd.DataFrame | None = None) -> Path:
    """The page of the video (``report.html``, see ``video_page``): every channel at once, no statistics.

    ``beats`` is the ``beats.csv`` table (read from the results folder when not given).
    """

    from . import __version__
    from .page_style import esc
    from .video import FILES
    from .video_page import render

    first = next(iter(outputs.values()), None)
    s = first.summary if first is not None else {}
    roles = s.get("roles") or {}
    record = [("File", esc(recording.path)), ("Format", esc(recording.format)),
              ("Series", esc(recording.metadata.get("series") or "–")),
              ("Channels", esc(", ".join(f"{name} ({role})" for name, role in roles.items()) or
                               ", ".join(f"{o.name} ({o.kind})" for o in outputs.values())))]
    if s:
        frequency = s["pulses"]["pacing_frequency_hz"]
        record += [("Frames", f"{s['n_frames']} × {s['frame_shape'][0]}×{s['frame_shape'][1]} px"),
                   ("Frame period", f"{_fmt(s['dt_ms'], 3)} ms ({_fmt(s['frame_rate_hz'], 2)} Hz)"),
                   ("Pixel size", f"{_fmt(s['um_per_px'], 3)} µm/px"),
                   ("Frequency", f"{_fmt(frequency, 2)} Hz (from the pulses)" if frequency else "– (no pulses)"),
                   ("Statistics", "Single video: no statistics (study mode only).")]
    if beats is None:
        beats = pd.read_csv(Path(path).parent / "beats.csv")
    roi_png = Path(path).parent / "roi.png"
    shared = len({o.summary["roi"].get("geometry_hash") for o in outputs.values()}) <= 1
    roi_text = ("Cyan: ROI; yellow dashed: background region (when subtracted). "
                + ("One ROI shared by the channels. " if shared and len(outputs) > 1 else "")
                + "Also saved as roi.png.")
    html = render(recording, outputs, [_trace_view(o, pulses_ms) for o in outputs.values()], beats, warnings,
                  record, _small_png_uri(roi_png) if roi_png.is_file() else None, roi_text,
                  [(name, name, note) for name, note in FILES.items() if name != "report.html"],
                  f"TransientKit {__version__}", regions_dir=Path(path).parent)
    Path(path).write_text(html, encoding="utf-8")
    return Path(path)


def _small_png_uri(path: Path, width: int = 1100) -> str:
    """``path`` as a ``data:`` URI, at most ``width`` pixels wide (keeps the page small; the file stays 300 dpi)."""

    import base64
    import io

    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def plain_beat_reason(code: str, parameters: Mapping | None = None) -> str:
    """Plain words for the reason a beat is not accepted (the code itself when unknown)."""

    if code == "low_relative_amplitude":
        f = ((parameters or {}).get("beat_acceptance") or {}).get("unpaced_min_relative_amplitude")
        share = f"{float(f):.0%} of " if f is not None else "a set fraction of "
        return f"amplitude below {share}the median of the trace's other beats (trace without stimulus pulses)"
    return {"selected_peak_before_principal_rise": "the selected peak comes before the main rise",
            "preceding_optical_response_missing_from_events": "the preceding response is missing from the events",
            }.get(code, code.replace("_", " "))
