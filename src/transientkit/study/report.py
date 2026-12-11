"""The study's pages: ``index.html`` (design, main result, every series) and ``statistics/statistics.html``.

Formats only: every number is read from the stage tables. A contrast whose q
is not below the report threshold is written as *not detected*, which is not
*no difference*. Same look as the series pages (``page_style``). The
preparation-value figures are saved in ``statistics/figures/`` (paper style,
PNG 300 dpi) and shown inline.

``statistics/`` also holds ``statistics.csv`` (every contrast: the columns of
the stage table, plus ``comparison`` in words and ``n`` as shown), ``values.csv``
(the preparation values entering the statistics) and ``group_summary.csv``
(median and quartiles per group, condition and frequency), copied from the
statistics stage without change.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd

from ..page_style import chip, esc, fmt, indicator, is_missing, kv_table, page, png_data_uri, sortable_table
from ..recording_page import plain
from ..report import _figure
from .design import Study
from .tables import read_table

STATISTICS_DIR = "statistics"
FIGURES_DIR = "figures"
COMPARISON = {"control_vs_mutant": "group difference", "baseline_vs_drug_paired": "condition effect (paired)",
              "drug_delta_control_vs_mutant": "condition effect: group difference"}
MARKERS = ("o", "s")
STATUS = {  # recording_channels.status -> (chip class, short text)
    "locked": ("ok", "in statistics"),
    "qc_not_eligible": ("no", "QC failed"),
    "qc_eligible_not_uniform": ("no", "not uniform"),
    "uniform_not_locked": ("no", "not approved"),
    "manual_exclusion": ("no", "excluded by reviewer"),
    "channel_missing": ("mu", "no file"),
    "channel_truncated": ("mu", "truncated file"),
}


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size <= 1:
        return pd.DataFrame()
    return read_table(path, dtype={"dose": str})


def _table(frame: pd.DataFrame, columns: dict[str, str], digits: dict[str, int] | None = None, label: str = "Table",
           frozen: int = 1,
           max_height: int | None = None) -> str:
    """A sortable table of ``frame`` (numbers formatted, p and q with 3 significant digits)."""

    if frame.empty:
        return '<p class="sub">None.</p>'
    digits = digits or {}
    numeric = []
    rows = []
    for record in frame.to_dict("records"):
        row = []
        for column in columns:
            value = record.get(column)
            if isinstance(value, (float, np.floating, int, np.integer)) and not isinstance(value, bool):
                value = float(value)
                if column not in numeric:
                    numeric.append(column)
                text = ("–" if not np.isfinite(value) else f"{value:.3g}") if column in ("p_value", "q_family") \
                    else fmt(value, digits.get(column, 1))
            else:
                text = fmt(value)
            row.append((text, value))
        rows.append(row)
    return sortable_table(list(columns.items()), rows, label, numeric=numeric, max_height=max_height, frozen=frozen)


def verdict(q: float, threshold: float) -> str:
    if q is None or not np.isfinite(q):
        return "no q (descriptive)"
    return "detected" if q < threshold else "not detected"


def primary_figure(path: Path, study: Study, preparation_values: pd.DataFrame, cohort: str, channel: str) -> Path | None:
    """One point per preparation of the primary metric of a cohort, per frequency, group and condition (bar:
    median); paper style, PNG (300 dpi)."""

    from ..figure_style import KIND_COLORS, paper_style

    kind = study.channel_kinds[channel]
    metric = study.primary_metric(kind)
    data = preparation_values[preparation_values.cohort.eq(cohort) & preparation_values.metric_name.eq(metric)]
    if data.empty:
        return None
    with paper_style():
        return _primary_figure(path, study, data, cohort, metric, KIND_COLORS.get(kind, ("#000000",))[0])


def _primary_figure(path: Path, study: Study, data: pd.DataFrame, cohort: str, metric: str, color: str) -> Path:
    from ..figure_style import save_png

    frequencies = sorted(data.confirmed_frequency_hz.unique())
    fig = _figure(figsize=(1.2 + 1.3 * len(frequencies), 2.6))
    ax = fig.subplots()
    groups, conditions = study.groups, study.conditions
    offsets = {(g, c): (gi * 2 + ci - 1.5) * 0.16 for gi, g in enumerate(groups) for ci, c in enumerate(conditions)}
    for (g, c), offset in offsets.items():
        sub = data[data.group.eq(g) & data.condition.eq(c)]
        for fi, frequency in enumerate(frequencies):
            v = sub[sub.confirmed_frequency_hz.eq(frequency)].metric_value.dropna().to_numpy()
            if not len(v):
                continue
            x = np.full(len(v), fi + offset)
            filled = c == conditions[0]
            ax.scatter(x, v, s=10, marker=MARKERS[groups.index(g)], facecolors=color if filled else "none",
                       edgecolors=color, linewidths=0.6, label=f"{g} · {c}")
            ax.hlines(np.median(v), fi + offset - .07, fi + offset + .07, color="#000000", lw=1.0)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), frameon=False, loc="best")
    ax.set_xticks(range(len(frequencies)), [f"{f:g} Hz" for f in frequencies])
    ax.set_xlabel("Pacing frequency")
    ax.set_ylabel(f"{metric} (ms)")
    ax.set_title(f"{cohort}: {metric} per preparation (bar = median)")
    fig.tight_layout()
    return save_png(fig, path)


def _thumb(path: Path, width: int) -> str | None:
    from ..batch import roi_thumbnail

    return roi_thumbnail(path, width) if path.is_file() else None


def _series_table(study: Study, out_dir: Path, work: Path, folders: dict) -> tuple[str, dict]:
    """Sortable table of every series, linked to its folder's page: thumbnails, design, and per channel its status
    (with the reason when it is not in the statistics) and the median of its primary metric."""

    from .series import SERIES_DIR

    channels = _read(work / "04_cohorts" / "recording_channels.csv")
    status = {(r["recording_id"], r["channel"]): r for r in channels.to_dict("records")} if not channels.empty else {}
    columns = [("series", "Series"), ("thumb", ""), ("group", "Group"), ("condition", "Condition"), ("hz", "Hz")]
    for channel in study.channels:
        metric = study.primary_metric(study.channel_kinds[channel])
        columns += [(f"st:{channel}", f"{channel}"), (f"md:{channel}", f"{metric} (ms)")]
    columns.append(("stats", "Statistics"))
    numeric = ["hz"] + [f"md:{c}" for c in study.channels]
    rows, counts = [], {"recordings": 0, "in": 0, "out": 0, "pages": 0}
    attrs = []
    kinds = {f"{p}:{c}": f"ch-{study.channel_kinds[c]}" for c in study.channels for p in ("st", "md")}
    for recording, samples in study.samples.groupby("recording", sort=False):
        first = samples.iloc[0]
        folder = folders.get(recording)
        base = out_dir / SERIES_DIR / folder if folder else None
        exists = base is not None and (base / "report.html").is_file()
        counts["recordings"] += 1
        counts["pages"] += exists
        href = f"{SERIES_DIR}/{esc(folder)}/report.html" if exists else ""
        link = f'<a href="{href}">{esc(recording)}</a>' if exists else esc(recording)
        tabs = [f'<a href="{href}#{tab}">{label}</a>' for name, tab, label in
                (("layers", "lay", "Layers"), ("hotspots", "hot", "Hotspots")) if exists and (base / name).is_dir()]
        if tabs:
            link += '<br><span class="sub">' + " · ".join(tabs) + "</span>"
        thumbs = []
        if base is not None:
            for name, alt, width in (("trace.png", "traces", 150), ("roi.png", "ROI", 60)):
                uri = _thumb(base / name, width * 2)
                if uri:
                    thumbs.append(f'<img src="{uri}" alt="{alt} of {esc(recording)}" style="width:{width}px;'
                                  f'height:auto;vertical-align:middle;background:#fff">')
        thumb = (f'<a href="{href}">{"".join(thumbs)}</a>' if exists and thumbs else "".join(thumbs)) or "–"
        dose = f" {first['dose']} {first['dose_unit']}".rstrip() if first["dose"] else ""
        hz = float(first["frequency_hz"]) if first["frequency_hz"] else None
        row = [(link, recording), (thumb, ""), (esc(first["group"]), first["group"]),
               (esc(first["condition"] + dose), first["condition"] + dose), (fmt(hz, 0) if hz else "–", hz)]
        summary = pd.read_csv(base / "summary.csv") if exists and (base / "summary.csv").is_file() else pd.DataFrame()
        any_in = False
        for channel in study.channels:
            r = status.get((recording, channel))
            code = str(r.get("status") or "") if r is not None else ""
            cls, text = STATUS.get(code, ("mu", "no trace") if not code else ("no", code.replace("_", " ")))
            any_in |= code == "locked"
            reasons = []
            if r is not None and not is_missing(r.get("qc_blocking_reasons")):
                reasons = [plain(x) for x in str(r.get("qc_blocking_reasons")).split(";") if x]
            if code != "locked" and not summary.empty and "channel" in summary:
                own = summary[summary.channel.astype(str).eq(channel)]
                if len(own) and not is_missing(own.iloc[0].get("status_reasons")):
                    reasons += [plain(x) for x in str(own.iloc[0]["status_reasons"]).split(";") if x]
            reasons = list(dict.fromkeys(reasons))
            label = text + (f": {'; '.join(reasons)}" if reasons and cls != "ok" else "")
            row.append((chip(text, cls, title=label) + (f'<div class="sub wr">{esc("; ".join(reasons))}</div>'
                                                        if reasons and cls != "ok" else ""), f"{0 if cls == 'ok' else 1}{text}"))
            median = None
            if not summary.empty and "channel" in summary:
                own = summary[summary.channel.astype(str).eq(channel)]
                metric = study.primary_metric(study.channel_kinds[channel])
                if len(own) and f"{metric}_median" in own:
                    median = pd.to_numeric(own.iloc[0][f"{metric}_median"], errors="coerce")
                    median = None if not np.isfinite(median) else float(median)
            row.append((fmt(median, 0), median))
        counts["in" if any_in else "out"] += 1
        row.append((chip("in", "ok") if any_in else chip("not in", "no"), 0 if any_in else 1))
        rows.append(row)
        attrs.append({} if any_in else {"class": "out"})
    html = sortable_table(columns, rows, "Series", numeric=numeric, max_height=760, row_attrs=attrs,
                          header_classes=kinds)
    return html, counts


def _design_table(study: Study) -> str:
    """Series per group x condition x frequency."""

    s = study.samples.drop_duplicates("recording")
    freqs = sorted({float(f) for f in s.frequency_hz if f})
    head = "<tr><th class='plain'>Group</th><th class='plain'>Condition</th>" + "".join(
        f"<th class='plain n'>{f:g} Hz</th>" for f in freqs) + "<th class='plain n'>Preparations</th></tr>"
    body = []
    for g in study.groups:
        for c in study.conditions:
            sub = s[s.group.eq(g) & s.condition.eq(c)]
            cells = "".join(f"<td class='n'>{int((sub.frequency_hz.astype(float) == f).sum()) if len(sub) else 0}</td>"
                            for f in freqs)
            body.append(f"<tr><td>{esc(g)}</td><td>{esc(c)}</td>{cells}<td class='n'>{sub.preparation.nunique()}</td></tr>")
    return (f'<div class="tbox"><table aria-label="Design"><thead>{head}</thead><tbody>{"".join(body)}</tbody>'
            '</table></div>')


def _n_text(frame: pd.DataFrame) -> list[str]:
    """``n`` as shown: pairs for a paired contrast, reference / test otherwise."""

    out = []
    for r in frame.to_dict("records"):
        paired = str(r.get("contrast_type", "")).endswith("_paired")
        if paired:
            out.append(f"{int(r['n_preparations'])} pairs")
        elif not is_missing(r.get("n_test")) and float(r["n_test"]) > 0:
            out.append(f"{int(r['n_reference'])} / {int(r['n_test'])}")
        else:
            out.append(str(int(r["n_preparations"])) if not is_missing(r.get("n_preparations")) else "–")
    return out


def _main_contrasts(study: Study, contrasts: pd.DataFrame, threshold: float) -> pd.DataFrame:
    main = contrasts[contrasts.dose_scheme.eq(study.main_scheme) & contrasts.metric_role.eq("primary")].copy()
    main = main.sort_values(["cohort", "contrast_type", "confirmed_frequency_hz", "condition", "paired_group"])
    main["verdict"] = [verdict(q, threshold) for q in main.q_family]
    main["n"] = _n_text(main)
    main["comparison"] = main.contrast_type.map(COMPARISON).fillna(main.contrast_type)
    main["ci"] = [f"{fmt(lo)} to {fmt(hi)}" for lo, hi in zip(main.confidence_interval_low,
                                                                 main.confidence_interval_high)]
    main["where"] = [str(g) if isinstance(g, str) and g else ("" if c in ("paired", "paired_delta") else str(c))
                     for c, g in zip(main.condition, main.paired_group)]
    return main


MAIN_COLUMNS = {"cohort": "Cohort", "outcome": "Metric", "comparison": "Comparison", "confirmed_frequency_hz": "Hz",
                "where": "Condition / group", "n": "n", "estimate": "Estimate (ms)", "ci": "95% CI",
                "p_value": "p", "q_family": "q", "verdict": "Result"}


SCRIPT = r"""
var q=$("rec-filter");if(q){q.addEventListener("input",function(){var v=q.value.toLowerCase(),n=0,rows=document.querySelectorAll("#rec-table tbody tr");
 rows.forEach(function(r){var on=!v||r.textContent.toLowerCase().indexOf(v)>=0;r.hidden=!on;if(on)n++});$("rec-count").textContent=n+" of "+rows.length+" shown"})}
"""


def write_statistics_files(folder: Path, work: Path) -> dict:
    """``statistics.csv``, ``values.csv`` and ``group_summary.csv`` (see the module docstring); returns row counts."""

    folder.mkdir(parents=True, exist_ok=True)
    stats = work / "05_statistics"
    counts = {}
    contrasts = _read(stats / "contrasts.csv")
    if not contrasts.empty:
        contrasts.insert(contrasts.columns.get_loc("contrast_type") + 1, "comparison",
                         contrasts.contrast_type.map(COMPARISON).fillna(contrasts.contrast_type))
        contrasts.insert(contrasts.columns.get_loc("n_test") + 1, "n", _n_text(contrasts))
    contrasts.to_csv(folder / "statistics.csv", index=False)
    counts["statistics.csv"] = len(contrasts)
    for source, name in (("preparation_values.csv", "values.csv"), ("group_summary.csv", "group_summary.csv")):
        path = stats / source
        if path.is_file():
            (folder / name).write_bytes(path.read_bytes())
            counts[name] = max(0, len(path.read_text(encoding="utf-8").splitlines()) - 1)
    return counts


def write_statistics(folder: Path, study: Study, work: Path) -> Path:
    """``statistics/statistics.html`` and its figures and tables."""

    from .. import __version__

    folder = Path(folder)
    write_statistics_files(folder, work)
    stats_dir, cohort_dir = work / "05_statistics", work / "04_cohorts"
    threshold = float(study.experiment["statistics"]["leave_one_out_report_q"])
    contrasts = _read(stats_dir / "contrasts.csv")
    prep_values = _read(stats_dir / "preparation_values.csv")
    group = _read(stats_dir / "group_summary.csv")
    prevalence = _read(stats_dir / "rhythm_prevalence.csv")
    design_issues = _read(stats_dir / "design_issues.csv")
    loo = _read(stats_dir / "leave_one_out_summary.csv")
    traces = _read(cohort_dir / "traces.csv")
    name = str(study.experiment.get("name") or study.folder.name)
    reference, test = study.groups
    base, treatment = study.conditions
    s = study.samples

    stats = ['<p class="sub"><a href="../index.html">← study index</a></p>']
    for warning in study.warnings:
        stats.append(f'<ul class="warns"><li class="w"><b>Warning.</b> {esc(warning)}</li></ul>')
    if not traces.empty:
        locked = traces.locked.astype(str).str.casefold().eq("true")
        lock = traces.assign(locked_=locked).groupby("cohort").agg(in_scope=("recording_id", "size"),
                                                                    locked=("locked_", "sum")).reset_index()
        stats.append('<div class="card ok"><p class="h2">Locked traces</p>'
                     + _table(lock, {"cohort": "Cohort", "in_scope": "Traces in scope", "locked": "Locked"},
                              {"in_scope": 0, "locked": 0}, "Locked traces")
                     + '<p class="sub">Locked = eligible, uniform rhythm and approved; only locked traces enter the '
                       'contrasts. Rhythm prevalence uses every active trace in scope.</p></div>')
    detected_n = 0
    if not contrasts.empty:
        main = _main_contrasts(study, contrasts, threshold)
        stats.append(
            f'<div class="card ac"><p class="h2">Primary contrasts ({esc(study.main_scheme)})</p>'
            + _table(main, MAIN_COLUMNS, label="Primary contrasts", frozen=2)
            + f'<p class="sub">Estimate: test minus reference ({esc(test)} − {esc(reference)}; {esc(treatment)} − '
              f'{esc(base)}). n: preparations per group (reference / test), or pairs for a paired contrast. Exact '
              f'permutation p (rank-sum between groups, signed-rank for paired {esc(base)}→{esc(treatment)} deltas); '
              f'q = Benjamini–Hochberg within the declared family (table × dose scheme × metric, primary metrics '
              f'pooled; n ≥ {int(study.experiment["multiplicity"]["minimum_n"])}). Result threshold q &lt; '
              f'{threshold:g}. <b>“Not detected” is not “no difference”</b>: a contrast that is not detected was not '
              'shown to differ at this sample size; it does not exclude a difference.</p></div>')
        detected = contrasts[contrasts.q_family < threshold]
        detected_n = int(len(detected))
        stats.append('<div class="card ac"><p class="h2">Every contrast with q below the threshold</p>'
                     + _table(detected.sort_values("q_family"),
                              {"cohort": "Cohort", "outcome": "Metric", "dose_scheme": "Scheme",
                               "contrast_type": "Contrast", "confirmed_frequency_hz": "Hz", "condition": "Condition",
                               "paired_group": "Group", "estimate": "Estimate", "p_value": "p", "q_family": "q"},
                              label="Detected contrasts", frozen=2) + "</div>")
    figures = []
    figure_dir = folder / FIGURES_DIR
    for channel, _, cohort in study.cohorts:
        png = None
        if not prep_values.empty:
            figure_dir.mkdir(parents=True, exist_ok=True)
            png = primary_figure(figure_dir / f"{cohort}_primary.png", study, prep_values, cohort, channel)
        if png:
            figures.append(f'<figure class="paper"><img class="fig" src="{png_data_uri(png)}" alt="{esc(cohort)} '
                           f'preparation values"><figcaption class="sub">{FIGURES_DIR}/{esc(png.name)} '
                           '</figcaption></figure>')
    if figures:
        stats.append('<div class="card ok"><p class="h2">Preparation values of the primary metrics</p><div class="gr">'
                     + "".join(figures) + f'</div><p class="sub">Filled: {esc(base)}; open: {esc(treatment)}. '
                     'One point per preparation.</p></div>')
    if not group.empty:
        rows = []
        for channel, _, cohort in study.cohorts:
            metric = study.primary_metric(study.channel_kinds[channel])
            rows.append(group[group.cohort.eq(cohort) & group.metric_name.eq(metric)])
        summary = pd.concat(rows, ignore_index=True)
        stats.append('<div class="card"><p class="h2">Group summaries (primary metrics, medians of preparations)</p>'
                     + _table(summary, {"cohort": "Cohort", "metric_name": "Metric", "group": "Group",
                                        "condition": "Condition", "dose": "Dose", "confirmed_frequency_hz": "Hz",
                                        "n_preparations": "n prep.", "n_recordings": "n rec.", "median": "Median",
                                        "q25": "Q1", "q75": "Q3"}, {"n_preparations": 0, "n_recordings": 0},
                              "Group summaries") + "</div>")
    if not prevalence.empty:
        view = prevalence[prevalence.dose_scheme.eq("separate")]
        stats.append('<div class="card lb"><p class="h2">Rhythm: alternans prevalence</p>'
                     + _table(view, {"cohort": "Cohort", "group": "Group", "condition": "Condition", "dose": "Dose",
                                     "frequency_hz": "Hz", "n_rhythm_denominator": "Cells", "strict_k": "Alternans",
                                     "strict_pct": "%", "strict_ci95_low_pct": "CI low",
                                     "strict_ci95_high_pct": "CI high"},
                              {"n_rhythm_denominator": 0, "strict_k": 0}, "Alternans prevalence")
                     + '<p class="sub">A cell is one preparation × frequency × condition. Group differences: '
                       "Fisher's exact test; within-preparation changes: exact McNemar (in audit.json, "
                       "statistics_detail).</p></div>")
    stats.append('<div class="card wn"><p class="h2">Design audit</p>'
                 + _table(design_issues.drop_duplicates(["code"]) if not design_issues.empty else design_issues,
                          {"severity": "Severity", "code": "Code", "message": "Message"}, label="Design audit")
                 + "</div>")
    if not loo.empty:
        stats.append('<div class="card"><p class="h2">Leave-one-out robustness</p>'
                     + _table(loo, {"cohort": "Cohort", "contrast_type": "Contrast", "outcome": "Metric",
                                    "confirmed_frequency_hz": "Hz", "condition": "Condition", "drop_kind": "Dropped",
                                    "n_drops": "Drops", "q_min": "q min", "q_max": "q max",
                                    "n_drops_q_below_report": f"q < {threshold:g}"},
                              {"q_min": 3, "q_max": 3, "n_drops": 0, "n_drops_q_below_report": 0}, "Leave-one-out")
                     + "</div>")
    stats.append(
        '<div class="card"><p class="h2">Tables</p><ul>'
        '<li><a href="statistics.csv">statistics.csv</a>: every contrast, one row each (all metrics, schemes and '
        'roles): cohort, dose scheme, contrast type and <i>comparison</i> in words, metric (<i>outcome</i>), '
        'frequency (Hz), condition or paired group, n (preparations, <i>n</i> as shown here), estimate with its 95% '
        'CI (ms for durations; the unit of the metric otherwise), p, q within the family, family, method, status.</li>'
        '<li><a href="values.csv">values.csv</a>: the value of each preparation entering the statistics (median of '
        'its recordings; per group, condition, dose, frequency, metric), to redo them elsewhere.</li>'
        '<li><a href="group_summary.csv">group_summary.csv</a>: per group, condition, dose, frequency and metric: '
        'n preparations, recordings and dates, median, quartiles, min, max, mean, SD.</li>'
        f'<li>{FIGURES_DIR}/: the figures above (PNG 300 dpi).</li>'
        '<li>Every other statistics table (recording values, condition pairs, leave-one-out, rhythm tests, '
        'coverage, date offsets) is in ../audit.json, <i>statistics_detail</i>.</li></ul></div>')

    design = kv_table([
        ("Groups", f"{esc(reference)} (reference) · {esc(test)} (test)"),
        ("Conditions", f"{esc(base)} (reference) · {esc(treatment)} (treatment)"),
        ("Protocols", esc(", ".join(study.protocols))),
        ("Frequencies", f"{', '.join(f'{f:g}' for f in study.frequencies)} Hz"),
        ("Channels", esc(", ".join(f"{c} ({k})" for c, k in study.channel_kinds.items()))),
        ("Preparations", " · ".join(f"{esc(g)}: {s[s.group.eq(g)].preparation.nunique()}" for g in study.groups)),
        ("Series", str(s.recording.nunique())),
        ("Dose schemes", " · ".join(f"{esc(d['name'])} ({esc(d['role'])})" for d in study.dose_schemes)),
        ("Folder", f'<span class="mono">{esc(study.folder)}</span>'),
    ], "Design")
    design_panel = (f'<div class="card ac"><p class="h2">Design</p>{design}<p class="sub">The preparation is the '
                    'statistical unit: recording value = median of its included beats; preparation value = median '
                    'of its recordings.</p></div>')
    n_locked = int(traces.locked.astype(str).str.casefold().eq("true").sum()) if not traces.empty else 0
    indicators = "".join([
        indicator("Series", str(s.recording.nunique()), cls="ac"),
        indicator("Preparations", str(s.preparation.nunique())),
        indicator("Locked traces", f"{n_locked}/{len(traces)}", cls="ok", title="locked / traces in scope"),
        indicator(f"q < {threshold:g}", str(detected_n), "contrasts", color="var(--lb)",
                  title="contrasts (all schemes and metrics) with q below the report threshold"),
        indicator("Warnings", str(len(study.warnings)), cls="w" if study.warnings else ""),
    ])
    html = page(title=f"{name} — statistics — TransientKit study", name=f"{name}: statistics", subtitle=esc(study.folder),
                meta=[("Groups", esc(f"{reference} · {test}")), ("Conditions", esc(f"{base} · {treatment}")),
                      ("Written", _dt.datetime.now().strftime("%Y-%m-%d %H:%M"))],
                version=f"TransientKit {__version__}", indicators=indicators,
                tabs=[("stat", "Statistics"), ("des", "Design")], panels=["".join(stats), design_panel], data={},
                script="", foot="Every number comes from the statistics stage of this study.")
    path = folder / "statistics.html"
    path.write_text(html, encoding="utf-8")
    return path


def write_index(path: Path, study: Study, out_dir: Path, work: Path, folders: dict) -> Path:
    """``index.html``: the design, the main result (primary contrasts) and every series, linked to its page."""

    from .. import __version__

    threshold = float(study.experiment["statistics"]["leave_one_out_report_q"])
    contrasts = _read(work / "05_statistics" / "contrasts.csv")
    traces = _read(work / "04_cohorts" / "traces.csv")
    name = str(study.experiment.get("name") or study.folder.name)
    reference, test = study.groups
    base, treatment = study.conditions
    s = study.samples
    table, counts = _series_table(study, out_dir, work, folders)
    parts = [f'<div class="card ac"><p class="h2">Design: series per group, condition and frequency</p>'
             f'{_design_table(study)}</div>']
    for warning in study.warnings:
        parts.append(f'<ul class="warns"><li class="w"><b>Warning.</b> {esc(warning)}</li></ul>')
    if not contrasts.empty:
        main = _main_contrasts(study, contrasts, threshold)
        parts.append(f'<div class="card ok"><p class="h2">Main result: primary contrasts ({esc(study.main_scheme)})</p>'
                     + _table(main, MAIN_COLUMNS, label="Main result", frozen=2)
                     + f'<p class="sub">Estimate: test minus reference ({esc(test)} − {esc(reference)}; '
                       f'{esc(treatment)} − {esc(base)}). “Not detected” (q ≥ {threshold:g}) is not “no '
                       f'difference”. <a href="{STATISTICS_DIR}/statistics.html">All statistics, figures and '
                       'tables →</a></p></div>')
    else:
        parts.append(f'<p class="sub"><a href="{STATISTICS_DIR}/statistics.html">Statistics →</a></p>')
    parts.append(
        '<div class="card ac"><div class="spread"><p class="h2">Series</p><div class="row">'
        '<label class="sub" for="rec-filter">Filter</label><input id="rec-filter" type="search" class="btn" '
        'style="cursor:text;min-width:220px" placeholder="series, group, status…"><span class="sub" id="rec-count">'
        '</span></div></div>'
        f'<div id="rec-table">{table}</div>'
        f'<p class="sub">One folder per series in series/ ({counts["pages"]} of {counts["recordings"]} written), laid '
        'out like a single-video result: report.html, trace.csv, trace.png, beats.csv, summary.csv, '
        'summary.json, and roi.png when the series comes from a video. Per channel: '
        '<span style="color:var(--okt)">in statistics</span> = the trace enters the contrasts (locked); otherwise '
        'the reason is given. Click a header to sort; click a series to open its page. The QC, cohort and '
        'statistics details that are not in these folders are in audit.json.</p></div>')
    n_locked = int(traces.locked.astype(str).str.casefold().eq("true").sum()) if not traces.empty else 0
    detected = int((contrasts.q_family < threshold).sum()) if not contrasts.empty else 0
    indicators = "".join([
        indicator("Series", str(counts["recordings"]), cls="ac"),
        indicator("Preparations", str(s.preparation.nunique())),
        indicator("Included", str(counts["in"]), "series", cls="ok",
                  title="series with at least one locked trace: in the statistics"),
        indicator("Excluded", str(counts["out"]), "series", cls="no",
                  title="series with no locked trace: not in the statistics"),
        indicator("Locked traces", f"{n_locked}/{len(traces)}", cls="ok", title="locked / traces in scope"),
        indicator(f"q < {threshold:g}", str(detected), "contrasts", color="var(--lb)",
                  title="contrasts (all schemes and metrics) with q below the report threshold"),
        indicator("Warnings", str(len(study.warnings)), cls="w" if study.warnings else ""),
    ])
    html = page(title=f"{name} — TransientKit study", name=name, subtitle=esc(study.folder),
                meta=[("Groups", esc(f"{reference} · {test}")), ("Conditions", esc(f"{base} · {treatment}")),
                      ("Written", _dt.datetime.now().strftime("%Y-%m-%d %H:%M"))],
                version=f"TransientKit {__version__}", indicators=indicators, panels=["".join(parts)], data={},
                script=SCRIPT, foot="Every number comes from the stage tables of this study (see audit.json).")
    Path(path).write_text(html, encoding="utf-8")
    return Path(path)
