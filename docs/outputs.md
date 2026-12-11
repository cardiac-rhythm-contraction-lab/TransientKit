# What TransientKit writes

Results never overwrite anything: each run writes a new folder named with the date and time. Everything is plain
CSV (comma-separated, one header row), JSON, PNG and self-contained HTML pages that open from disk in any browser.

## One video

```
<recording>_results_<date-time>/      one folder for the video, no per-channel folders
  report.html        the recording page
  roi.png            the ROI (cyan) and background region (yellow dashed) on the reference image
  trace.png          the measured traces stacked on one time axis, with the beats (filled: accepted, open: excluded)
  average_beat.png   the average beat of each channel with its 50/75/90 % levels (a display aid)
                     the three figures are PNG only, paper style:
                     white background, left and bottom axes only, Arial 7-9 pt, units on the axes, 300 dpi, the
                     same colour per channel as on the page (voltage blue, calcium vermillion; Okabe-Ito palette)
  trace.csv          frame, time_ms and per measured channel <channel>_raw (ROI mean), and when the background is
                     subtracted <channel>_background and <channel>_signal (the measured trace)
  beats.csv          one row per beat and channel (wide): channel, kind, beat, cycle, accepted, exclusion_reason,
                     interval_ms, the event (event_index, frames, times, source), the landmarks (onset, peak, trough
                     times), quality and capture status, then for every metric <metric>, <metric>_status and
                     <metric>_reason
  summary.csv        one row per channel: n_events, n_beats, n_beats_accepted, primary_metric, the medians
                     (<metric>_median and <metric>_n over the measured beats of APD/CTD50/75/90, rise_time, tau),
                     the rhythm (class, alternans ratio, pairs …) and the signal quality (SNR, drift, saturation …)
  summary.json       provenance: input, format, series, roles, frame period, pixel size, versions, the warnings of
                     the video, the cycle rule, and per channel ("channels"): ROI (specification, hash, file, how it
                     was obtained, saved file reused), extraction, pulses, window, the channel's own warnings, metric
                     units, configuration hash and every parameter
rois/<recording>__<channels>.json   the ROI specification, reused next time (beside the results folders)
                                    (looked for there, then read-only in rois/ beside the recording)
```

**Metrics** (columns of `beats.csv`): `APD25…APD90` (voltage) or `CTD25…CTD90` (calcium): duration from the onset to
25–90 % recovery, ms; `RT25…RT90`: relaxation times, ms; `rise_time`, ms; `tau`: decay time constant, ms, with its
fit `tau_r2`; `DI`: diastolic interval, ms; `triangulation_90_50`, ms; `amplitude`: measured on the trace normalised
by its 1–99 percentile range (unit `normalized`); `raw_amplitude`: camera counts; maximal rates of rise and
relaxation (raw and normalised). The unit of every metric is in `summary.json` (`channels.<channel>.units`).
`<metric>_status` is `measured`, `unresolved` (the level was not reached, no clear peak …) or `not_measured` (beat
left out; `<metric>_reason` says why).

**Bookkeeping columns of `beats.csv`** (no measurement): `accepted` is true when the beat's primary duration (APD75
or CTD75) is measured, the rule of the report, and `exclusion_reason` says why not; `interval_ms` is the event time
minus the previous event time of the same channel; `cycle` pairs the beats of the channels: beats of different
channels belong to the same cycle when their event times are nearest to each other and closer than half the median
beat interval of the first channel (voltage first), each beat paired at most once, closest pairs first; a beat
without a partner is a cycle of its own (the other channels absent). Cycles are numbered from 1 in time order. The
rule and the tolerance used are in `summary.json` (`cycles`).

**The page** (`report.html`): every measured channel is shown at once (no channel switch). Recording tab, top to
bottom: one row of header tiles per channel (APD/CTD 50/75/90 medians, rhythm, beats accepted of all); the record and
the ROI picture (once; one panel per ROI when the channels have different ROIs); the traces stacked on one time
axis with the beats (filled: accepted, open: excluded), and directly below a beat-by-beat chart on the same time
axis whose checkboxes switch each variable on or off (per channel APD/CTD 50/75/90, amplitude on a right axis, beat
interval; APD75 and CTD75 on at first); the beat table, one row per cycle with the channels side by side (excluded
beats grey, the reason on hover; a click on a row marks the beat in the figures and a click on a beat marks its row);
what was done, channels in columns; the notes and warnings, each naming its channel. The Analysis tab shows, per
channel side by side, the average beat with its 50/75/90 levels, the primary duration beat by beat and the full
beat table. Numbers come from the tables; the average beat and the drawing of long traces are display aids and say
so. The page is one self-contained file that works offline.

**Region tabs** (`Layers`, `Hotspots`): present only when the results folder holds `layers/` or `hotspots/`
(the region analyses; without them the page is unchanged). Each tab shows the regions as a map drawn from
`labels.npy` beside the saved picture (`layers.png` / `hotspots.png`); the region traces, one strip per region and
channel on one time axis, with the beat-by-beat chart of the selected region below; a region selector (`Whole`,
`L1`…`LN` or `Whole`, `H1`, `H2`) above the beat table, which is the table of the Recording tab (channels side by
side, same columns, colours and frozen cycle and time) for that region, with F0 and dF/F0 added to the amplitude
group; and a summary table, one row per region and channel (area, dF/F0 median, APD/CTD 50/75/90 medians with the
number of beats). A click on a region in the map, its trace strip or its summary row selects it; a click on a beat
marks it in the trace, the chart and the table of that tab. Every number comes from the folder's `beats.csv` and
`summary.csv`.

### Layers (optional)

With the layers option the ROI is cut into N layers (2 to 10, default 5) and every layer is measured on the beats
of the whole ROI. Ask for it in the settings window (*Extra analyses by region*) or with `analyze_video(...,
layers="concentric" | "parallel", n_layers=..., direction=..., angle_deg=...)`; see [launcher.md](launcher.md).
The main files above are not changed; the layers go to their own folder:

```
<recording>_results_<date-time>/
  layers/
    layers.png       the ROI with the layers coloured (viridis, L1 dark) on the reference image, labels on the map
    traces.png       the measured trace of every layer stacked on one time axis, same colours (whole ROI in black,
                     each trace scaled by its p1-p99 range, a display aid), with its beats
    labels.npy       int16 image, the frame shape of the ROI: 0 = no layer, k = layer Lk
    trace.csv        frame, time_ms, then <channel>__<region> (the measured trace), e.g. C35__whole, C35__L1
    beats.csv        region, then the columns of the main beats.csv, then F0, amplitude_counts and dF_F0_pct;
                     region = whole (the
                     rows of the main beats.csv) then L1 ... LN
    summary.csv      region, area_um2, n_px, then the columns of the main summary.csv, then dF_F0_pct_median and
                     dF_F0_pct_n; one row per region and channel, whole first
    regions.json     analysis ("layers"), geometry ("concentric" | "parallel"), n_layers, edge_exclusion_um,
                     direction ("long_axis" | "manual" | null), angle_deg (the angle used), the regions (label,
                     n_px, area_um2, depth_from, depth_to), pixel size, binning, the beat and F0 rules, notes, version
```

**Geometry.** *Concentric*: depth from the ROI edge (Euclidean distance transform; the image border is not an
edge), the outer `edge_exclusion_um` (default 10 µm) removed because the edge moves with contraction, the rest cut
into N bins of equal relative depth: L1 outermost, LN the centre. *Parallel*: N bands of equal width across the ROI,
perpendicular to the long axis of the ROI (principal axis of its pixel coordinates) or to a manual angle, the same
for every recording: 0° = vertical bands ordered left to right, 90° = horizontal bands ordered top to bottom; L1 is
the band at the negative end of the direction. The long-axis angle used is in (−90°, 90°]. Every pixel of the ROI
is in exactly one band; with concentric layers, every pixel deeper than the edge exclusion is in exactly one layer.
With 2×2 binning the layers are cut on the binned ROI (a block belongs to the ROI when at least 2 of its 4 pixels
do) with the binned pixel size, and `labels.npy` gives each 2×2 block its layer; `n_px` counts pixels of the
measured (binned) image and `area_um2` is `n_px` times the measured pixel area. `depth_from`/`depth_to` are the
layer's bounds as fractions of the relative depth (concentric) or of the extent along the direction (parallel).

**Traces and beats.** A layer trace is the mean of its pixels on the same frames and binning as the ROI trace,
minus the same background trace when the background is subtracted. It is measured with the settings of the ROI
trace (pulses, window, configuration) on the events of the whole ROI of the same channel: the layer's own event
detection is switched off (`event_detection.prominence_factor` = 10¹²), so each whole-ROI event is refined onto
the layer's highest peak within min(100 ms, 0.36 × the median interval); with stimulus pulses the paced detector
may find the events itself. Each layer beat then takes the `beat` number and `cycle` of the whole-ROI beat it pairs
with (the cycle rule above), so a row of a layer and the row of the whole ROI with the same `channel` and `beat`
are the same beat. `F0` is the mean of the measured trace over the 3 frames centred on the beat's trough;
`amplitude_counts` is the beat's amplitude in camera counts measured on the layer's own trace (peak minus the
trough before it, at the beat's event frame, with the window and trough options of the configuration);
`dF_F0_pct` = `amplitude_counts` / `F0` × 100, blank when `F0` ≤ 0. In `summary.csv` the medians of
APD/CTD, rise time and tau follow the rule of the main summary (every measured beat); `dF_F0_pct_median` is over
the beats whose `raw_amplitude` is measured. Inner layers can be weak: check `traces.png` and the SNR of each layer
before reading their durations.

### Hotspots (optional)

With the hotspots option the two areas of highest activity of the ROI, H1 and H2, are found and measured on the
beats of the whole ROI, with the same traces, beat rule, `F0`, `amplitude_counts` and `dF_F0_pct` as the layers:

```
<recording>_results_<date-time>/
  hotspots/
    hotspots.png     the activity map (dF/F0 of the mean beat per pixel) inside the ROI, H1 and H2 outlined
    traces.png       the measured trace of the whole ROI, H1 and H2 stacked on one time axis, with their beats
    labels.npy       int16 image, the frame shape of the ROI: 0 = no hotspot, 1 = H1, 2 = H2
    trace.csv        frame, time_ms, then <channel>__<region>: whole, H1, H2
    beats.csv        as for the layers, regions whole, H1, H2
    summary.csv      as for the layers, regions whole, H1, H2
    regions.json     analysis ("hotspots"), map ("dF_F0"), map_channel, threshold, parameters, the regions (label,
                     n_px, area_um2, mean_map_value), ranking ("activity" or "area (activity within 5 %)", with both mean values), reason (why fewer than two hotspots,
                     else null), reference
                     ({series, shift_px: [dy, dx], score} or null), pixel size, binning, rules, notes, version
```

**Method** (the organoid analysis). On the measured image (binned with 2×2 binning) of the voltage channel: the
activity map is the dF/F0 (%) of the mean beat per pixel over the beats of the whole ROI (peak = 3 frames centred on
the event; baseline = the frames from −290 ms to −110 ms before it; both Gaussian-smoothed with σ = 10 µm, the
baseline floored at 0.2 counts); the threshold is Otsu's of the map values inside the ROI; the pixels above it are
opened with a disk of 15 µm radius and their holes filled; connected components of at least 0.01 mm² are ranked by
their mean map value and the top two are H1 and H2 (H1 the more active; if the two mean values differ by less
than 5 %, relative, H1 is the larger one by area instead, and `regions.json` records which rule named them under
`ranking`); each outline is smoothed (Gaussian σ = 20 µm of the area,
re-thresholded at 0.5, clipped to the ROI, largest piece kept). A pixel in both smoothed areas belongs to H1. A
hotspot that does not exist is absent from every table and `reason` says why. A region analysis that raises never fails the recording: its folder keeps only `regions.json` with
`status: "failed"` and the error under `reason`, there is no tab for it, and the reason is in the recording's notes
(batch: `attention`; study: `audit.json`).

**Reference series.** Hotspots can instead be taken from a reference series of the same preparation (a previous
`hotspots/` folder and the mean image of that recording): the reference areas are moved by the translation that
best aligns the reference mean image with this recording's (phase cross-correlation, whole pixels; with 2×2
binning, half of it on the binned image, nearest pixel). `reference.score` is the correlation of the two images over
their overlap after the shift.

## A batch

```
<folder>_batch_<date-time>/
  index.html         one row per recording: ROI thumbnail, status, beats, frequency, rhythm, what to check, link
  batch.csv          the same rows: recording, file, series, status, error, attention, info, frequency_hz, beats, rhythm,
                     roi, report
  <recording>/       the results folder of each recording, as above
rois/                the ROIs, beside the batch folder (also used by single-video runs into the same place)
```

Status: `done` (nothing to check), `attention` (shown as *check*: the analysis finished but something needs a look —
the reason is in `attention`; beats left out only by the unpaced amplitude rule do not count and are noted in `info`), `failed` (the error is in `error`; the batch went on), `skipped` (not a video, or its
ROI window was cancelled).

### Regions in a batch (optional)

With a region option on (`analyze_batch(..., layers=..., hotspots=True)` or the settings window), every recording's
results folder has its `layers/` and/or `hotspots/` folder, as for one video. The index gets a **Regions** column:
links to the Layers and Hotspots tabs of each page (`report.html#lay`, `report.html#hot`) and, with hotspots, where
they come from. `batch.csv` gets these columns (only then):

| column | meaning |
|---|---|
| `regions` | the region folders of the recording (`<recording>/layers; <recording>/hotspots`) |
| `preparation` | the `.lif` file of the series; any other recording is its own preparation |
| `hotspot_reference` | the reference series of the preparation |
| `reference_source` | how it was chosen: `default` (the first video series of the `.lif` file in the batch with the widest view, i.e. the largest pixel size, and the most common frame shape), `file` (`references.csv` in the batch folder) or `window` (the settings window, or `analyze_batch(references=...)`) |
| `hotspot_role` | `reference` (H1/H2 found on this recording) or `moved` (the reference's H1/H2 moved onto it) |
| `hotspots_found` | `H1, H2`, `H1` or empty |
| `hotspot_shift_px` | the shift from the reference, `dy dx` in full-resolution pixels (moved series) |
| `hotspot_reason` | why fewer than two hotspots (as `reason` in `regions.json`) |

The reference series of each preparation is analysed first. A reference that gives no hotspots — none found, or
it could not be analysed — gives none to the other series of its preparation: their `hotspots/regions.json` has no
region and says why under `reason`; nothing is searched on them. Each `hotspots/regions.json` of a batch also has
`reference_choice`: `{preparation, reference_series, source, role}` (the columns above), and its `reference.shift_px`
is `null` when there was nothing to move. In batch and study modes the shift is the translation that best overlaps
the organoid outlines (cross-correlation of the two outlines, whole pixels): the outline is the ROI mask, or, when
the ROI is the full frame, the silhouette of the temporal mean image (Gaussian σ = 4 px, above the median, holes
filled); `reference` then has `alignment: "outline"`, `outline` (which of the two) and `outline_dice` (the overlap of
the moved reference outline with this series' outline, 1 = identical). A series whose pixel size differs from the
reference's by more than 1 %, or whose frame shape differs, gets no hotspots: `reason` = "different zoom or frame
from the reference <series>".

`references.csv` (optional, in the batch folder, only read):

```csv
file,reference_series
Org_01.lif,Series029
Org_02.lif,Series011
```

`file` is the `.lif` file name (with or without `.lif`); `reference_series` one of its video series. It is read
only when hotspots are on.

## A study

```
results_<date-time>/
  index.html         the study: design (series per group x condition x frequency), main result (primary
                     contrasts), every series with its trace (and ROI) thumbnail, group, condition, Hz and, per
                     channel, in statistics or the reason it is not, and the median of its primary metric
  series/<series>/   one folder per series (recording), laid out like a single-video result:
    report.html        the series page (same layout as a single video: every channel at once, traces,
                       beat-by-beat chart, beats by cycle, what was done, reviewer decisions, notes)
    trace.csv          frame, time_ms, per channel <channel>_signal (the trace measured); a channel read from
                       a video also has <channel>_raw (ROI mean) and <channel>_background (when subtracted);
                       a trace supplied by the user (.npy/.csv/.txt) has <channel>_signal only (no ROI, no
                       background subtraction by TransientKit). A reviewed window whose values differ from its
                       channel's (repaired frames) adds <channel>_<window>_signal. Channels of different
                       lengths: shorter ones end with empty cells.
    trace.png          the traces stacked on one time axis (paper style, 300 dpi)
    roi.png            the ROI on the reference image, roi_<channel>.json the ROI itself (video samples only)
    beats.csv          as in a single video (one row per beat and channel, cycle, landmarks, every metric with
                       its status and reason), plus included_in_statistics (the beat's primary metric enters the
                       study statistics); a reviewed window appears as channel <channel>_<window>
    summary.csv        one row per channel: the single-video columns (counts, medians, rhythm, signal quality),
                       the design (series, group, condition, dose, frequency_hz, pacing_frequency_hz,
                       preparation, session, date, protocol), source (video or trace file), file,
                       in_statistics, study_status, status_reasons, channel_status; a channel of the design
                       without a trace gets a row saying why
    summary.json       the series: design, files, cycle rule, missing channels and per channel its source,
                       trace (ROI mean and background, or trace supplied by the user), ROI, window, pulses,
                       units, status and reasons
  statistics/
    statistics.html    locked traces, primary contrasts, every contrast with q below the threshold, figures,
                       group summaries, rhythm prevalence, design audit, leave-one-out, design
    statistics.csv     every contrast (all metrics, dose schemes and roles), the columns of the statistics stage:
                       cohort, dose_scheme, contrast_type and comparison (in words), outcome (the metric),
                       confirmed_frequency_hz, condition (or paired / paired_delta), paired_group, n_recordings,
                       n_preparations, n_reference, n_test, n (as shown: "4 / 4", or "4 pairs" for a paired
                       contrast), estimate with confidence_interval_low/high (95 %; ms for durations, the unit of
                       the metric otherwise), p_value, q_family (BH within family), family, n_family, method,
                       analysis_status, metric_role (primary, sensitivity, secondary)
    values.csv         the value of each preparation entering the statistics: group, condition, dose,
                       confirmed_frequency_hz, preparation_id, acquisition_date, metric_name, metric_value (median
                       of its recordings), n_recordings, recording_ids, cohort
    group_summary.csv  per group, condition, dose, frequency and metric: n_preparations, n_recordings, n_dates,
                       median, q25, q75, min, max, mean, sd
    figures/           the preparation values of the primary metrics per cohort (paper style, PNG 300 dpi)
  audit.json         what the analysis holds that the folders above do not (see below)
```

With a `regions` section in `experiment.yaml` (or `analyze_study(regions=...)`), every series folder read from a
video also has `layers/` and/or `hotspots/` exactly as for one video, its page has the Layers and Hotspots tabs, and
the index links to them under the series name. The region tables of a series use the frame clock of its video
(frame 0 at 0 ms); their whole-ROI rows are measured with the study's settings of that trace (pulses, analysed
frames, beat exclusions, rhythm override, frequency). Each `hotspots/regions.json` has `reference_choice`
(`source`: `default` or `samples.csv`), and `audit.json` has `regions` (below). No statistics are computed on the
regions.

**audit.json** is one JSON file (numbers, text, true/false, null; never NaN), organised by series and channel:

- `study`: `experiment` (experiment.yaml as read), `parameters` and `config_hash` per kind, `versions` (transientkit,
  Python, numpy, pandas, scipy, matplotlib), `decisions_sha256` (every file of decisions/), `samples_sha256`,
  `warnings`, `stage_counts`, `stage_summaries` and `03_qc_trace_windows`.
- `series.<series>.<channel>` (a reviewed window: `<channel>_<window>`): per stage table of one row per trace,
  the columns not already in that channel's `summary.csv` row with the same value: `01_traces/traces` (frames,
  anchor, window, repaired frames), `02_measurements/trace_metric_quality`, `transient_detectability`,
  `paced_event_recovery`, `qc_assertions` (a list), `03_qc/capture_phenotypes`, `trace_eligibility` (QC eligible,
  blocking and warning reason codes, review), `03_qc/traces`, `04_cohorts/traces` (cohort, rhythm group, approval,
  exclusion reasons, locked), `04_cohorts/recording_channels` (status, review status, condition correction),
  `05_statistics/rhythm_traces` (rhythm category used by the prevalence); and `beats`: the beats included in the
  statistics and active for rhythm (`primary` list, then per other metric only where the list differs), the QC
  reason of a beat x metric where it differs from the measured one, and the per-beat values computed by the
  statistics stage only (`statistics_only_beat_values`: F0, dF, dF/F0).
- `series.<series>._recording`: the design rows of the series (`03_qc/recordings`, condition corrections applied).
- `statistics_detail`: every other statistics table as `{"columns": [...], "rows": [[...], ...]}`: recording
  values and metrics, preparation metrics, condition pairs and their summary, leave-one-out and its summary,
  rhythm cells, prevalence, condition pairs and tests, alternans cells and traces, coverage, date offsets, design
  issues, report values.
- `failures`: traces whose measurement failed (`{"columns", "rows"}`).
- `regions` (only with region analyses): `options` (the region options), `references` (per preparation its
  reference recording and `source`) and `series` (per recording: its region `folders`, `channels`, the `hotspots`
  choice, role, areas found, shift and reason, `notes`, and `error` when its regions could not be written).

Nothing is written twice: beat-level metrics, landmarks and events are in `series/*/beats.csv`; contrasts,
preparation values and group summaries in `statistics/`. The analysis itself runs in five stages (traces,
measurements, QC, cohorts, statistics) whose tables are working files: `analyze_study(..., stage_folders=True)`
(for validation; not offered by `Run.bat`) keeps them as `01_traces/` ... `05_statistics/` with `summary.json`,
and `dev/validation/study_audit_check.py` then proves that every value of them is in the layout above.

The statistical unit is the preparation: recording value = median of its included beats; preparation value = median
of its recordings. In the report a contrast without q below 0.05 is *not detected*, which is not *no difference*.
