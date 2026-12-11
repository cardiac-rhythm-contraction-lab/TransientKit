# Region analyses: plan and data contract (v0.2 work)

Status: agreed with the owner on 2026-12-10. This file is the shared contract between the sessions that build the
two region analyses. A session may not change it; a needed change goes back to the orchestrator.

## What is being built

Two **independent** optional analyses of one recording, both run on the beats of the whole ROI:

1. **Layers**: the ROI split into N layers (N from 2 to 10, default 5), either
   - **concentric**: equal relative depth from the ROI edge after excluding the outer `edge_exclusion_um`
     (default 10 µm), L1 = outermost, LN = centre. This is the organoid method
     (`Desktop/Tareas/Organoids/scripts/05_regions_rings.py`, function `rings`); or
   - **parallel**: N equal-width bands across the ROI, perpendicular to a direction. The direction is by default
     the **long axis of the mask** (principal axis of the mask pixel coordinates); optionally a **manual angle** in
     degrees (0° = bands vertical, ordered left to right; 90° = bands horizontal, ordered top to bottom), the same
     for every recording. L1 is the band at the negative end of the direction. A direction from the propagation of
     the beat is **not** part of this work (later, and only when the activation delay across the ROI exceeds
     about two frames).
2. **Hotspots**: the two areas of highest activity, H1 and H2, chosen as for the organoid
   (`Desktop/Tareas/Organoids/scripts/hotspots.py`): voltage activity map (ΔF/F0 of the mean beat per pixel,
   smoothed ~10 µm) inside the mask; Otsu threshold of the map values inside the mask; morphological opening
   (15 µm), holes filled; connected components ≥ 0.01 mm², ranked by mean ΔF/F0, the top two are H1 and H2.
   Naming (D-058): H1 is the more active; if the two mean ΔF/F0 differ by less than 5 % (relative,
   |a1−a2| / max(a1,a2) < 0.05; setting `near_equal_activity`) H1 is the larger by area (equal areas keep the
   activity order). Each hotspot in `regions.json` carries `ranking` (`"activity"` or `"area (activity within 5 %)"`)
   and `ranking_mean_map_values` (both values, H1 then H2); the top-level `ranking` has the rule, both values, the
   relative difference and the threshold. The Hotspots tab says so when the area rule was used. Moved series
   (batch/study) inherit the names of the reference unchanged;
   outline smoothed (Gaussian 20 µm, re-thresholded at 0.5). In batch and study modes the hotspots are defined
   once on a **reference series per preparation** and moved onto the other series of that preparation by the
   translation that best aligns the organoid outlines (cross-correlation of the outlines, whole pixels; D-055).

Neither analysis changes anything in the main analysis: with both options off, every existing output is
byte-identical to version 0.1.0 (apart from the version string).

## How regions are measured

- The region trace is the mean of the region pixels on the same frames (same binning) as the ROI trace, minus the
  same background as the ROI trace when background subtraction is on.
- Every region is measured with `measure_trace` on the **beats of the whole ROI** (its event frames passed as
  reference events), so all regions share beat numbers and cycles with the main table.
- Added per beat: `F0` = mean of the measured region trace over the 3 frames centred on the beat's trough, and
  `dF_F0_pct` = `raw_amplitude / F0 × 100` (blank when F0 ≤ 0 or not finite).

## Output layout (inside the recording's results folder)

```
<recording>_results_<date-time>/
  report.html, trace.csv, beats.csv, summary.csv, …     unchanged
  layers/                                                only when the layers option is on
    layers.png        the ROI with the layers coloured (viridis, L1 dark) on the reference image, labels on the map
    traces.png        the trace of every layer stacked on one time axis, same colours
    labels.npy        int16 image, the frame shape of the ROI: 0 = no region, k = layer Lk
    trace.csv         frame, time_ms, then <channel>__<region> (the measured region trace), e.g. C35__L1
    beats.csv         the columns of the main beats.csv, preceded by `region`, plus `F0`, `dF_F0_pct`;
                      region = whole (copy of the main rows) then L1 … LN
    summary.csv       the columns of the main summary.csv, preceded by `region`, `area_um2`, `n_px`, plus
                      `dF_F0_pct_median`, `dF_F0_pct_n`; one row per region and channel, whole first
    regions.json      analysis ("layers"), geometry ("concentric" | "parallel"), n_layers, edge_exclusion_um,
                      direction ("long_axis" | "manual" | null), angle_deg (the angle actually used), regions:
                      [{label, n_px, area_um2, depth_from, depth_to}], pixel size, binning, version
  hotspots/                                              only when the hotspots option is on
    hotspots.png      the activity map with H1, H2 outlined
    traces.png, labels.npy (1 = H1, 2 = H2), trace.csv, beats.csv, summary.csv    as for layers, regions H1, H2
    regions.json      analysis ("hotspots"), map ("dF_F0"), threshold, parameters, regions: [{label, n_px,
                      area_um2, mean_map_value}], reason (why fewer than two hotspots, else null), reference:
                      {series, shift_px: [dy, dx], score} or null, version
```

Region labels are exactly `whole`, `L1` … `L10`, `H1`, `H2`. A hotspot that does not exist (fewer than two
components) is absent from every table, and `regions.json` says why under the key `reason` (null when both exist). A region analysis that raises never fails the recording: its folder keeps only `regions.json` with `status: "failed"` and the error under `reason`, there is no tab for it, and the reason is in the recording's notes (batch: `attention`; study: `audit.json`).

## The report

Two extra tabs after Recording and Analysis, **Layers** and **Hotspots**, present only when their folder exists.
Each tab: the region picture; the region traces on one time axis; a **region selector** above the beat table
(Ch0 | Ch1 halves, same columns, colours, frozen columns and row/beat linking as the main table) that switches the
table and the beat-by-beat chart to the selected region; a summary table (one row per region and channel). A click
on a region in the picture selects it. The page stays one self-contained file.

## Phases and gates

| Phase | Work (session) | Files | Gate |
|---|---|---|---|
| R1a | Region core, layers (concentric + parallel), measurement, writer (`regions-core`) | `src/transientkit/regions/` (new), `tests/test_regions*.py` | Concentric layers on the organoid masks reproduce `region_metrics.csv` (declared criteria); parallel bands tested on synthetic masks |
| R1b | Report tabs from the contract (`regions-report`) | `video_page.py`, `recording_page.py`, `page_style.py`, `tests/test_pages*.py`, fixture under `tests/data/regions_fixture/` | Tabs render from the fixture; with no region folders the page is byte-identical except the version |
| R2a | Hotspots and the reference shift (`regions-hotspots`) | `src/transientkit/regions/hotspots.py`, its tests | H1/H2 on the organoid reference series match the saved areas (declared criteria) and `area_metrics.csv` |
| R2b | Options in the single-video path and the launcher (`regions-launcher`) | `video.py`, `launcher.py`, `api.py`, `defaults/`, tests | One video with each option writes the contract folders; options off = 0.1.0 outputs |
| R3 | Batch and study modes, reference series per preparation, docs, examples, clean install (`regions-modes`) | `batch.py`, `study/`, `docs/`, `examples/`, README | P1 and P3 gates unchanged; clean install; owner check on the organoid folder |

R1a and R1b run in parallel; R2a and R2b in parallel after R1 is integrated; R3 last. The release (0.2.0 or
later) needs the owner's permission.

## Reference series of a preparation (decided 2026-12-10, D-053)

Owner's words (translated): "by default the first series of each one, but it must be possible to choose one as
reference".

- **Batch mode.** A preparation is one `.lif` file (its video series, in file order); its reference is by default its
  first video series in the batch. Any other recording (acquisition folder, flat export, `.tif`, `.npy`) is its own
  preparation and its own reference. Another series is chosen with an optional `references.csv` in the batch folder
  (columns `file`, `reference_series`) or, in the settings window, with the reference selector of each `.lif`
  (shown when hotspots are on; the window's choice wins and is passed to `analyze_batch`, nothing is written into
  the input folder). A file or series that is not in the batch, or a series that is not a video, is an error before
  anything is analysed.
- **Study mode.** A preparation is the `preparation` column of `samples.csv`; its reference is by default its first
  recording in `samples.csv` order; an optional `reference` column (yes/true on one recording of the preparation)
  chooses another.
- The reference is analysed first; the other series get its H1/H2 moved (`HotspotReference`). A reference that
  fails (no hotspot, or it could not be analysed) gives no hotspots to the others: their `regions.json` says why
  under `reason` and nothing is searched on them.
- The choice is written in each `hotspots/regions.json` as `reference_choice`: `{preparation, reference_series,
  source ("default" | "file" | "window" | "samples.csv"), role ("reference" | "moved")}`, and in `batch.csv`
  (batch) or `audit.json` (study).

## Default reference and alignment (decided 2026-12-10, D-055; amends D-053, replaces D-054)

Owner (translated): "Yes, go ahead". The grouping of the series of a `.lif` by field of view (D-054) is dropped: the scores of the
image (texture) alignment did not separate places (`dev/sessions/2026-12-10_regions_modes.md`), and the mean images
show that every full-view series of an organoid `.lif` is the same organoid.

- **Batch default reference.** One `.lif` is one preparation (D-053). Its default reference is the first video
  series, in file order, with the largest pixel size of the file (the widest view; sizes within 1 % are equal)
  and, among those, the most common frame shape. `references.csv` and the window choose another as before.
  Study mode keeps its default (the first recording read from a video, or the `reference` column).
- **Shift.** The translation that best overlaps the organoid outlines, whole pixels: the cross-correlation of the
  reference's outline with the series' outline (zero-padded). The outline is the series' ROI mask (the object mask
  TransientKit computes); when the ROI covers the whole frame (no object mask) it is the silhouette of the temporal
  mean image of the map channel (Gaussian σ = 4 px, above the image median, holes filled). `reference` in
  `regions.json` gets `alignment: "outline"`, `outline` (how it was made), `shift_px` and `outline_dice` (= `score`,
  the Dice overlap of the moved reference outline with the series' outline). Single-video mode with a reference
  folder (`load_reference`) still aligns images.
- **Zoom or frame.** A series whose pixel size differs from the reference's by more than 1 %, or whose frame shape
  differs, gets no hotspots: `reason` = "different zoom or frame from the reference <series>" (batch and study).
