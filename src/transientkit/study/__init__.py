"""Study mode: many recordings, two groups, two conditions, statistics at the preparation level.

Results go to ``<study>/results_<date-time>/`` unless ``out_dir`` is given. A study folder holds ``samples.csv`` (one
row per recording x channel), ``experiment.yaml`` (the design and the statistics declared in advance) and
``decisions/`` (reviewer decisions, all optional). ``analyze_study`` writes, under the output folder:

* ``index.html``: the design, the main result (primary contrasts) and every series, linked to its page;
* ``series/<series>/``: one folder per series (recording), laid out like a single-video results folder
  (``report.html``, ``trace.csv``, ``trace.png``, ``beats.csv``, ``summary.csv``, ``summary.json``,
  ``roi.png`` for a video sample), see ``series``;
* ``statistics/``: ``statistics.html``, ``statistics.csv`` (every contrast), ``values.csv`` (preparation values),
  ``group_summary.csv`` and ``figures/``, see ``report``;
* ``audit.json``: what the stages hold that the folders above do not (QC, cohorts, lock, statistics details,
  parameters, versions, decision hashes), see ``audit``.

The analysis runs in five stages, each reading the tables of the one before: ``01_traces`` (the traces measured:
own traces and named windows), ``02_measurements`` (events, beats, beat metrics, rhythm, signal quality),
``03_qc`` (trace and beat eligibility after QC and the reviewer's decisions), ``04_cohorts`` (traces in scope per
cohort and the lock) and ``05_statistics`` (recording, preparation and group values, contrasts with BH q within
declared families, rhythm prevalence, leave-one-out). Their folders are working files, removed at the end;
``stage_folders=True`` (for validation, not offered by the launcher) keeps them in the output folder exactly as
written, with the stage ``summary.json``.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

from .design import Study, StudyError, is_study_folder, load_study

__all__ = ["StudyError", "StudyResult", "analyze_study", "is_study_folder", "load_study"]

STAGES = ("01_traces", "02_measurements", "03_qc", "04_cohorts", "05_statistics")
WORK_DIR = "_stages"


@dataclass
class StudyResult:
    out_dir: Path
    report: Path
    counts: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _free_folder(path: Path) -> Path:
    if not path.exists() or not any(path.iterdir()):
        return path
    for i in range(2, 1000):
        candidate = path.with_name(f"{path.name}_{i}")
        if not candidate.exists():
            return candidate
    raise StudyError(f"No free output folder next to {path}")


def analyze_study(folder: Path | str, out_dir: Path | str | None = None, *, config: Mapping | str | Path | None = None,
                  progress: Callable[[str], None] | None = None, stage_folders: bool = False,
                  regions: Mapping | None = None) -> StudyResult:
    """Analyse a study folder (see the module docstring); returns the output folder and ``index.html``.

    Region analyses (layers, hotspots) are asked for in ``experiment.yaml`` under ``regions``, or with ``regions``
    (the same keys; it replaces that section); see ``study.regions``. They add ``layers/`` and ``hotspots/`` to the
    series folders read from a video and change nothing else."""

    import shutil

    from .audit import write_audit
    from .cohorts import build_cohorts
    from .measure import measure_study
    from .quality import build_qc
    from .report import STATISTICS_DIR, write_index, write_statistics
    from .series import write_series
    from .statistics import build_statistics
    from .traces import build_traces

    say = progress or (lambda message: None)
    study = load_study(folder)
    if regions is not None:
        from .design import set_regions

        set_regions(study, regions)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = _free_folder(Path(out_dir) if out_dir else study.folder / f"results_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    work = out if stage_folders else out / WORK_DIR
    work.mkdir(parents=True, exist_ok=True)
    stage = {name: work / name for name in STAGES}
    say("Loading traces ...")
    extracted: dict = {}
    traces, trace_table, raw_values = build_traces(study, cache_dir=work, extracted=extracted)
    stage["01_traces"].mkdir()
    trace_table.to_csv(stage["01_traces"] / "traces.csv", index=False)
    say(f"Measuring {len(traces)} traces ...")
    counts = {"02_measurements": measure_study(study, traces, stage["02_measurements"], config=config, progress=say)}
    say("Quality control ...")
    counts["03_qc"] = build_qc(study, trace_table, stage["02_measurements"], stage["03_qc"])
    say("Cohorts and lock ...")
    counts["04_cohorts"] = build_cohorts(study, stage["02_measurements"], stage["03_qc"], stage["04_cohorts"])
    say("Statistics ...")
    counts["05_statistics"] = build_statistics(study, stage["03_qc"], stage["04_cohorts"], stage["05_statistics"],
                                               raw_values)
    if stage_folders:
        (out / "summary.json").write_text(json.dumps({"study": str(study.folder), "warnings": study.warnings,
                                                      "stages": counts}, indent=1, default=str) + "\n", encoding="utf-8")
    say("Series folders ...")
    series = write_series(study, out, work, traces, extracted, config=config, progress=say)
    counts["series"] = len(series["folders"])
    say("Statistics page ...")
    write_statistics(out / STATISTICS_DIR, study, work)
    say("Audit ...")
    write_audit(out / "audit.json", study, work, series["summary"], counts, config, regions=series.get("regions"))
    report = write_index(out / "index.html", study, out, work, series["folders"])
    if not stage_folders:
        shutil.rmtree(work, ignore_errors=True)
    say(f"Report: {report}")
    return StudyResult(out_dir=out, report=report, counts=counts, warnings=list(study.warnings))
