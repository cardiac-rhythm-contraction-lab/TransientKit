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

Nothing is written twice: beat-level metrics, landmarks and events are in `series/*/beats.csv`; contrasts,
preparation values and group summaries in `statistics/`. The analysis itself runs in five stages (traces,
measurements, QC, cohorts, statistics) whose tables are working files: `analyze_study(..., stage_folders=True)`
(for validation; not offered by `Run.bat`) keeps them as `01_traces/` ... `05_statistics/` with `summary.json`,
and `dev/validation/study_audit_check.py` then proves that every value of them is in the layout above.

The statistical unit is the preparation: recording value = median of its included beats; preparation value = median
of its recordings. In the report a contrast without q below 0.05 is *not detected*, which is not *no difference*.
