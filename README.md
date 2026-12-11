# TransientKit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25018760.svg)](https://doi.org/10.5281/zenodo.25018760)

Analysis of voltage and calcium optical-mapping videos: action-potential and calcium-transient durations,
amplitudes, rise and decay, rhythm (alternans, irregular beats) and signal quality, beat by beat. It analyses one
video, a whole folder of videos (batch), or a study with groups and conditions (statistics). Every result is a
folder of plain CSV tables plus one HTML page per recording that opens in any browser.

Windows only. Licence: GPL-3.0-or-later (see `LICENSE`). If you use it in a publication, please cite it
(`CITATION.cff`; DOI [10.5281/zenodo.25018760](https://doi.org/10.5281/zenodo.25018760), which always resolves
to the latest version). Source: https://github.com/cardiac-rhythm-contraction-lab/TransientKit

## Install

You need nothing installed beforehand.

1. Copy (or clone) this folder anywhere on your computer, e.g. `Documents\transientkit`.
2. Double-click `Run.bat`. The first time it offers to install **uv**, a small tool that downloads the right Python
   and the packages this program uses (from the official installer at astral.sh; it needs internet once). Answer
   `Y`. Later runs start directly.

`Run.bat` always runs through uv, even when Python is already installed, so the package versions are the validated
ones. From a terminal in the folder, `uv run --project . python Run.py` does the same as the double-click.
The numerical packages are fixed in `uv.lock` (numpy 2.2.6, scipy 1.15.3, pandas 2.3.0, Python 3.12), the versions the
results were validated with; `uv run` and `uv sync` keep them. The validation numbers (P1 and later gates) are exact
only with them: newer numpy, scipy or pandas change the last digits of floats (relative differences up to 1e-8).

## What you can analyse

`Run.bat` opens one settings window ([docs/launcher.md](docs/launcher.md)): you choose what to analyse with
*File…* or *Folder…*, the window says what it found and asks only what applies, and you press **Run**.

| You choose | What happens |
|---|---|
| **one video file**: BV Workbench / MiCAM `.raw` or `.tif` with its `.json`, a Leica `.lif` (you pick one series), a multipage `.tif`, a `.npy` stack | single video: one results folder with one page |
| **an acquisition folder** (BV Workbench: `<channel>.raw` + `.json`, pulses, log) | single video |
| **a batch folder**: a folder holding several recordings (acquisition folders, BV exports, `.lif` files — every video series of each —, `.tif`, `.npy`) | every recording is analysed with the same settings; one page per recording and an index page |
| **a study folder**: a folder with `samples.csv` and `experiment.yaml` | the study: groups × conditions, statistics, one folder per series (like a single video) and a study index |

Optional **analyses by region** (layers of the ROI, the two most active areas H1 and H2) add a Layers and a Hotspots
tab to the page of each recording, in every mode; the main analysis does not change.

### One video

1. **What to analyse**: *File…* for a video file, *Folder…* for an acquisition folder. The window reads it and says
   what it found (channels, frames, frame period); for a `.lif` file pick the series in the *Series* list.
2. **Channels and region of interest**: say what each channel records — voltage, calcium, transmission /
   reference (a bright-field image of the preparation), or ignore. A channel whose image looks like transmission is
   proposed as reference. Then the frame period (only when the file does not state it), the ROI proposal and 2×2
   binning.
3. **Stimulation and time window**: stimulus pulses (from the recording, none, or a CSV of pulse times in ms) and
   an optional analysis window in ms. *Without stimulus pulses, give an analysis window that covers only the
   beating part:* on noisy voltage traces beat detection can fail otherwise (the window warns).
4. **Where to save**: the results go in a new folder inside the folder shown. The proposal is the folder of the
   recording when it is on a local drive you can write to; for recordings on a network or read-only drive (a shared
   data copy, for example) it is `Documents\transientkit_results`, and TransientKit never writes on that drive.
5. **Extra analyses by region** (optional, closed until you open it): split the ROI into rings or parallel bands,
   and/or find the hotspots H1 and H2 (it needs a voltage channel).
6. Press **Run** (Enter). Every problem is said under its field and keeps Run disabled; the line beside Run says
   what will be analysed and where the results go. The answers are remembered for the next time.
7. **The ROI window** shows the proposed region of interest (cyan) and the background region used for background
   subtraction (yellow dashed). Buttons (or keys): *Accept* (Enter), *Full frame* (F), *Polygon* (P, click the
   corners, Enter), *Electrodes* (E, click the 4 ends of two electrodes), *Automatic* (A: the automatic proposal of
   the current mode — the electrode proposal when marking electrodes, otherwise the object mask), *Reference*
   (C: use another channel's image for the object mask), *Undo* (Backspace), *Cancel* (Q/Esc: nothing is written).
   The automatic object mask needs a transmission / reference image; without one the ROI is the full frame and the
   window says so.
8. The analysis runs (progress in the black window) and the page opens in your browser. A final message says
   *Done*, or lists in plain words what needs your attention: beats left out of the measurements, beats that do
   not match the stimulus pulses, very few beats, or a full-frame ROI for lack of a reference image.

The ROI is saved in `rois/` next to the results folders and proposed again the next time you analyse the same
recording. It is looked for there first, then in `rois/` next to the recording (only read: nothing is written
beside the recording); the report says which saved file was reused.

### A batch folder

Choose a folder with several recordings (*Folder…*). The settings are asked once (channels are matched by name) and
apply to every recording; you can tick *Show each ROI before analysing it*, otherwise each recording uses its saved
ROI or the automatic proposal. The results folder `<folder>_batch_<date-time>` holds one results folder per
recording, an `index.html` (one row per recording: ROI thumbnail, status — done, check, failed or skipped —, beats,
frequency, rhythm and what to check, each linked to its page) and `batch.csv` (the same rows). A recording that
fails is listed with its error and the batch goes on. Batch mode computes no statistics.

The region analyses apply to every recording of the batch. **Hotspots** are found once per preparation and moved
onto its other recordings: a `.lif` file is one preparation (its video series), and its **reference series** is
its first video series with the widest view (the largest pixel size) unless you choose another one in the window
(one selector per `.lif` file, shown when hotspots are on) or in a `references.csv` in the batch folder (columns
`file`, `reference_series`). The hotspots are moved by the shift that best overlaps the organoid outlines; a series
at another zoom or frame size gets none (its folder says why). Any other recording is its own reference. The index
links each recording to its region tabs and says which reference its hotspots come from.

### A study folder

A study is many recordings of two groups (e.g. two lines) under two conditions (e.g. baseline and a drug), each
preparation recorded in both conditions. The study folder describes it:

```
my_study/
  samples.csv        one row per recording x channel
  experiment.yaml    groups, conditions, doses, primary metrics (declared before looking at results)
  decisions/         optional reviewer decisions (windows, beat and trace exclusions, reviews, inclusions)
  traces/ ...        the files samples.csv names (.npy/.csv traces, or videos)
```

The guide [docs/study_folder.md](docs/study_folder.md) explains every file with an example. The preparation is the
statistical unit: recording value = median of its included beats, preparation value = median of its recordings.
Contrasts: group vs group per condition (exact rank-sum), condition within preparation (exact signed-rank on the
paired deltas) and the group difference of those deltas; q-values are Benjamini–Hochberg within the declared
families (table × dose scheme × metric, primary metrics pooled, n ≥ 3). A contrast without q below 0.05 is
reported as *not detected*, which is not *no difference*.

A study can also have region analyses (a `regions` section in `experiment.yaml`): every series read from a video
gets the Layers and Hotspots tabs; hotspots are defined on one recording of each preparation (by default its first
one; a `reference` column in `samples.csv` chooses another). They are descriptive: no statistics are computed on
them.

## Try it on synthetic examples

`examples/` generates synthetic recordings and a small study with known values (no download, nothing real):
double-click `examples\Make examples.bat`, then follow [examples/README.md](examples/README.md).

## The results

[docs/outputs.md](docs/outputs.md) describes every folder and table. In short, for one video:

```
<recording>_results_<date-time>/
  report.html          the recording page (traces, beat-by-beat chart, beat table, ROI, what was done)
  roi.png  trace.png   the ROI on the reference image; the traces stacked on one time axis
  average_beat.png     the average beat per channel (paper style, PNG 300 dpi)
  trace.csv            the traces of every measured channel, side by side
  beats.csv            one row per beat and channel, every per-beat metric as a column
  summary.csv          one row per channel: medians, counts, rhythm, signal quality
  summary.json         provenance: settings, ROI, window, pulses, warnings, parameters, versions
rois/<recording>__<channels>.json   the ROI, reused next time
```

Durations are in ms (`APD` for voltage, `CTD` for calcium, at 25/50/75/90 % of recovery); `amplitude` is measured on
the trace normalised by its 1–99 percentile range (unit `normalized`), `raw_amplitude` in camera counts.

## From Python

```python
from transientkit import analyze_video, analyze_batch, analyze_study

result = analyze_video("recording.lif", series="Series030",
                       channels={"Ch0": "voltage", "Ch1": "calcium", "Ch2": "reference"},
                       roi="auto", pulses=None, window_ms=(1000, None), binning=2,
                       results_in="D:/analysis")          # or out_dir= a new folder
print(result.report)

batch = analyze_batch("D:/data/day1", channels={"Ch0": "voltage", "Ch1": "calcium", "Ch2": "reference"},
                      pulses=None, binning=2, results_in="D:/analysis",
                      layers="concentric", hotspots=True,                      # optional region analyses
                      references={"Org_01.lif": "Series029"})                  # optional reference series
print(batch.index, batch.count("failed"))

study = analyze_study("my_study")                   # regions: experiment.yaml, or regions={"hotspots": True}
print(study.report)
```

The per-trace engine is `transientkit.measure_trace` (see its docstring). `examples/generate.py` writes a small
synthetic study.

## Credits

Authors: see `CITATION.cff`. The look of the HTML pages is adapted from the one-page report of SparkSimple (same
authors, GPL-3.0-or-later).
